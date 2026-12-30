#!/usr/bin/env python3
"""
Step 6 (Local): Genetic PRS, Exposome/Lifestyle & Gene-vs-Environment Variance Partitioning (N = 36,521)
  1. 36 Official UKB Standard PRS (Category 301, N = 36,504) x 6 Core GEC Metrics:
     Controls Base + Age + Genetic PC1-PC10 + Genotyping Batch.
  2. Curated Exposome & Modifiable Lifestyle scan (Air pollution, Greenspace, Noise, TDI, Education,
     Smoking, Alcohol, Physical activity, Sleep, Diet, Social isolation) controlling Base + Age [+ dAge].
  3. 5-Fold CV Out-of-Sample Incremental Variance Partitioning (Delta R^2) beyond imaging confounds:
     Comparing Chronological Age, Genetics (36 Standard PRS), Modifiable Lifestyle,
     Socioeconomic & Environment, and Cardiometabolic/Vascular Risk.
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/fig6_outputs'
os.makedirs(OUT, exist_ok=True)

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

def bh_fdr(pvals):
    p = np.asarray(pvals, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0.0, 1.0); return out

def partial_r(y, x, C):
    m = np.isfinite(y) & np.isfinite(x)
    n = int(m.sum())
    if n < 500: return np.nan, np.nan, n
    yy, xx, CC = y[m], x[m], C[m]
    std_c = np.std(CC, axis=0)
    keep_c = np.arange(CC.shape[1])[(std_c > 1e-10) | (np.arange(CC.shape[1]) == 0)]
    CC = CC[:, keep_c]
    Q, _ = np.linalg.qr(CC, mode='reduced')
    ry = yy - Q @ (Q.T @ yy); rx = xx - Q @ (Q.T @ xx)
    r = float(np.corrcoef(rx, ry)[0, 1])
    dof = n - CC.shape[1] - 1
    p = float(2.0 * t_dist.sf(abs(r * np.sqrt(dof / max(1.0 - r*r, 1e-12))), dof))
    return r, p, n

# Official UK Biobank Category 301 Standard PRS field mapping
PRS_MAP = {
    'p26202': ('Age at menopause',         'Reproductive/Bone'),
    'p26204': ('Age-related macular deg.', 'Sensory/Immune'),
    'p26206': ("Alzheimer's disease",      'Neuro/Psych'),
    'p26210': ('Asthma',                   'Sensory/Immune'),
    'p26212': ('Atrial fibrillation',      'Cardiometabolic'),
    'p26214': ('Bipolar disorder',         'Neuro/Psych'),
    'p26216': ('Body mass index (BMI)',    'Anthropometric'),
    'p26218': ('Bowel cancer',             'Oncology'),
    'p26220': ('Breast cancer',            'Oncology'),
    'p26223': ('Cardiovascular disease',   'Cardiometabolic'),
    'p26225': ('Coeliac disease',          'Sensory/Immune'),
    'p26227': ('Coronary artery disease',  'Cardiometabolic'),
    'p26229': ("Crohn's disease",          'Sensory/Immune'),
    'p26232': ('Epithelial ovarian cancer','Oncology'),
    'p26234': ('Bone mineral density',     'Reproductive/Bone'),
    'p26238': ('HbA1c',                    'Cardiometabolic'),
    'p26240': ('Height',                   'Anthropometric'),
    'p26242': ('HDL cholesterol',          'Cardiometabolic'),
    'p26244': ('Hypertension',             'Cardiometabolic'),
    'p26246': ('Intraocular pressure',     'Sensory/Immune'),
    'p26248': ('Ischaemic stroke',         'Cardiometabolic'),
    'p26250': ('LDL cholesterol',          'Cardiometabolic'),
    'p26252': ('Melanoma',                 'Oncology'),
    'p26254': ('Multiple sclerosis',       'Neuro/Psych'),
    'p26258': ('Osteoporosis',             'Reproductive/Bone'),
    'p26260': ("Parkinson's disease",      'Neuro/Psych'),
    'p26265': ('Primary open-angle glauc.','Sensory/Immune'),
    'p26267': ('Prostate cancer',          'Oncology'),
    'p26269': ('Psoriasis',                'Sensory/Immune'),
    'p26273': ('Rheumatoid arthritis',     'Sensory/Immune'),
    'p26275': ('Schizophrenia',            'Neuro/Psych'),
    'p26278': ('Systemic lupus (SLE)',     'Sensory/Immune'),
    'p26283': ('Type 1 diabetes',          'Cardiometabolic'),
    'p26285': ('Type 2 diabetes',          'Cardiometabolic'),
    'p26287': ('Ulcerative colitis',       'Sensory/Immune'),
    'p26289': ('Venous thromboembolism',   'Cardiometabolic'),
}

CORE_TRAITS = [
    ('Cortex_Comp_W',       'Cortex Comp |W-|'),
    ('blk_FPN_DMN_comp_w',  'FPN–DMN |W-|'),
    ('Inter_vs_Intra_Comp', 'Inter/Intra'),
    ('Comp_Coop_Balance',   'Comp/Coop'),
    ('Comp_Asymmetry',      'Comp Asym.'),
    ('Coop_Control_W',      'Cortex W+'),
]

# ------------------------------------------------------------------------------
# 1. Load Master GEC + Covariates + GenePC + Genotyping Batch + PRS
# ------------------------------------------------------------------------------
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv',
                  usecols=['eid'] + [c[0] for c in CORE_TRAITS] + ['sc_max', 'r_comp'])
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
a0  = pd.read_csv(f'{TBL}/UKB_Basic.csv', sep=';', usecols=['eid', 'AgeAttend_0_0'])
gpc = pd.read_csv(f'{TBL}/UKB_GenePC.csv',
                  usecols=['userId', 'TDI_0_0', 'Edu_0_0'] + [f'PC{i}_0_{i}' for i in range(1, 11)]).rename(columns={'userId': 'eid'})
gbt = pd.read_csv(f'{TBL}/UKB_Genotyping_Batch.csv')
prs = pd.read_csv(f'{TBL}/UKB_PRS.tsv', sep='\t', usecols=['eid'] + list(PRS_MAP.keys()))
bp  = pd.read_csv(f'{TBL}/UKB_BP_2_0.csv', sep='\t')

df = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                    'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']], on='eid')
df = df.merge(a0, on='eid', how='left').merge(gpc, on='eid', how='left').merge(gbt, on='eid', how='left').merge(prs, on='eid', how='left').merge(bp, on='eid', how='left')
for c in ['BMI', 't1_vol_eTIV_2_0', 'Systolic_BP_corrected', 'Diastolic_BP_corrected']:
    df[c] = df[c].fillna(df[c].median())
df['dAge_2_0'] = (df['AgeAttend_2_0'] - df['AgeAttend_0_0']).fillna((df['AgeAttend_2_0'] - df['AgeAttend_0_0']).median())

site_mat = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)
base_cols = ['AgeAttend_2_0', 'Sex_0_0', 'BMI', 't1_vol_eTIV_2_0',
             'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']
pc_cols = [f'PC{i}_0_{i}' for i in range(1, 11)]
for c in pc_cols: df[c] = df[c].fillna(df[c].median())
# Genotyping array indicator: UKBL (<0) vs UKBB (>0); preserve NaN instead of mapping missing to Axiom
gb_num = pd.to_numeric(df['gene_batch'], errors='coerce')
df['gene_array'] = np.where(np.isfinite(gb_num), (gb_num > 0).astype(float), np.nan)

C_prs = np.column_stack([np.ones(len(df))] + [zcol(df[c]) for c in base_cols + pc_cols + ['gene_array']] + [site_mat])
C_inst2 = np.column_stack([np.ones(len(df))] + [zcol(df[c]) for c in base_cols] + [site_mat])
C_inst0 = np.column_stack([C_inst2, zcol(df['dAge_2_0'])])

# ------------------------------------------------------------------------------
# 2. Scan 36 Official UKB Standard PRS (N ~ 36,500)
# ------------------------------------------------------------------------------
print('=== [1] Scanning 36 UKB Standard PRS (Base + Age + PC1-10 + Array, N ~ 36,500) ===')
prs_rows = []
for pcol, (pname, pdom) in PRS_MAP.items():
    yv = pd.to_numeric(df[pcol], errors='coerce').to_numpy(float)
    for tcol, tlbl in CORE_TRAITS:
        xv = df[tcol].to_numpy(float)
        r, p, n = partial_r(yv, xv, C_prs)
        prs_rows.append({'prs_col': pcol, 'prs_name': pname, 'domain': pdom,
                         'gec_trait': tlbl, 'r': r, 'p': p, 'N': n})
prs_df = pd.DataFrame(prs_rows)
for tlbl in [c[1] for c in CORE_TRAITS]:
    m = prs_df['gec_trait'] == tlbl
    prs_df.loc[m, 'q_fdr'] = bh_fdr(prs_df.loc[m, 'p'].to_numpy())
prs_df.to_csv(f'{OUT}/TableS10a_UKB_36PRS_Assoc.csv', index=False)

for tlbl in [c[1] for c in CORE_TRAITS]:
    sub = prs_df[(prs_df['gec_trait'] == tlbl) & (prs_df['q_fdr'] < 0.05)].sort_values('p')
    hits = ', '.join(f"{r['prs_name']}({r['r']:+.3f},p={r['p']:.1e},q={r['q_fdr']:.3f})" for _, r in sub.head(6).iterrows())
    print(f"  {tlbl:18s}: FDR<0.05={len(sub):2d}/36 | {hits if hits else 'none'}")

# ------------------------------------------------------------------------------
# 3. Exposome & Modifiable Lifestyle Scan (from UKB_Variables2023NM + GenePC)
# ------------------------------------------------------------------------------
print('\n=== [2] Scanning Exposome & Modifiable Lifestyle Determinants ===')
vlist = pd.read_excel(f'{TBL}/UKB_VariablesList_TianYe2023NM.xlsx')
with open(f'{TBL}/UKB_Variables2023NM.csv') as f:
    nm_hdr = [c.strip().strip('"') for c in f.readline().strip().split(',')]
nm_set = set(nm_hdr)

KEEP_CATS = ('Alcohol', 'Smoking', 'Diet', 'Exercise', 'Sleep', 'E-device', 'Local environment', 'Socioeconomic', 'Early Life', 'Psychosocial')
chosen = []
for _, r in vlist.iterrows():
    cat = str(r['Category'])
    if not any(k.lower() in cat.lower() for k in KEEP_CATS): continue
    fid = str(int(r['FieldID']))
    c2, c0 = f'{fid}-2.0', f'{fid}-0.0'
    if c2 in nm_set: chosen.append((c2, c0 if c0 in nm_set else None, r['Description'], cat))
    elif c0 in nm_set: chosen.append((None, c0, r['Description'], cat))

need_c = ['eid'] + sorted(set([x[0] for x in chosen if x[0]] + [x[1] for x in chosen if x[1]]))
nm_df = pd.read_csv(f'{TBL}/UKB_Variables2023NM.csv', usecols=need_c)
nm_m  = df[['eid']].merge(nm_df, on='eid', how='left')

def exp_group(cat, desc):
    cl, dl = cat.lower(), desc.lower()
    if 'alcohol' in cl or 'smoking' in cl: return 'Substance Use'
    if 'exercise' in cl or 'sleep' in cl: return 'Physical & Sleep'
    if 'diet' in cl: return 'Diet'
    if 'environment' in cl or 'pollution' in dl or 'noise' in dl or 'greenspace' in dl: return 'Physical Environment'
    if 'socio' in cl or 'early' in cl: return 'Socioeconomic & Early Life'
    return 'Psychosocial & Lifestyle'

exp_vars = []
for c2, c0, desc, cat in chosen:
    use_c, inst_u, vals = None, None, None
    if c2 is not None:
        v2 = pd.to_numeric(nm_m[c2], errors='coerce').to_numpy(float); v2[v2 < 0] = np.nan
        if np.isfinite(v2).sum() >= 5000 and np.nanstd(v2) > 1e-8: use_c, inst_u, vals = c2, 2, v2
    if use_c is None and c0 is not None:
        v0 = pd.to_numeric(nm_m[c0], errors='coerce').to_numpy(float); v0[v0 < 0] = np.nan
        if np.isfinite(v0).sum() >= 5000 and np.nanstd(v0) > 1e-8: use_c, inst_u, vals = c0, 0, v0
    if use_c is not None:
        exp_vars.append((desc, exp_group(cat, desc), inst_u, vals))

# Add Education & Townsend Deprivation Index explicitly
exp_vars.append(('Townsend deprivation index', 'Socioeconomic & Early Life', 0, pd.to_numeric(df['TDI_0_0'], errors='coerce').to_numpy(float)))
exp_vars.append(('Educational attainment',     'Socioeconomic & Early Life', 0, pd.to_numeric(df['Edu_0_0'], errors='coerce').to_numpy(float)))

exp_rows = []
for desc, grp, inst_u, yv in exp_vars:
    C_u = C_inst2 if inst_u == 2 else C_inst0
    for tcol, tlbl in CORE_TRAITS:
        r, p, n = partial_r(yv, df[tcol].to_numpy(float), C_u)
        if np.isfinite(p):
            exp_rows.append({'factor': desc, 'group': grp, 'instance': inst_u,
                             'gec_trait': tlbl, 'r': r, 'p': p, 'N': n})
exp_df = pd.DataFrame(exp_rows)
for tlbl in [c[1] for c in CORE_TRAITS]:
    m = exp_df['gec_trait'] == tlbl
    exp_df.loc[m, 'q_fdr'] = bh_fdr(exp_df.loc[m, 'p'].to_numpy())
exp_df.to_csv(f'{OUT}/TableS10b_Exposome_Lifestyle_Assoc.csv', index=False)

for tlbl in ['Cortex Comp |W-|', 'FPN–DMN |W-|', 'Inter/Intra']:
    sub = exp_df[(exp_df['gec_trait'] == tlbl) & (exp_df['q_fdr'] < 0.05)].sort_values('p')
    hits = ', '.join(f"{r['factor'][:22]}({r['r']:+.3f},p={r['p']:.1e})" for _, r in sub.head(5).iterrows())
    print(f"  {tlbl:18s}: FDR<0.05={len(sub):2d}/{len(exp_vars)} | {hits}")

# ------------------------------------------------------------------------------
# 4. 5-Fold CV Out-of-Sample Variance Partitioning (Delta R^2 beyond Imaging Confounds)
# ------------------------------------------------------------------------------
print('\n=== [3] 5-Fold CV Variance Partitioning (Delta R^2 beyond Imaging Confounds) ===')
# Confounds-only baseline (Sex, Centre, TIV, motion, tSNR, dMRI outlier, sc_max, r_comp)
C_img = np.column_stack([np.ones(len(df))] +
                        [zcol(df[c]) for c in ['Sex_0_0', 't1_vol_eTIV_2_0', 'fmri_all_mean_2_0',
                                               'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']] +
                        [site_mat])
Q_img, _ = np.linalg.qr(C_img, mode='reduced')

def build_mat(arr_list):
    cols = []
    for a in arr_list:
        col = np.asarray(a, float)
        if np.isfinite(col).sum() < 100: continue
        med = np.nanmedian(col)
        col = np.where(np.isfinite(col), col, med)
        sd = np.std(col)
        if sd < 1e-12: continue
        cols.append((col - np.mean(col)) / sd)
    return np.column_stack(cols)

X_age   = build_mat([df['AgeAttend_2_0'].to_numpy(float), df['AgeAttend_2_0'].to_numpy(float)**2])
X_prs   = build_mat([pd.to_numeric(df[c], errors='coerce').to_numpy(float) for c in PRS_MAP.keys()] +
                    [df[c].to_numpy(float) for c in pc_cols])
X_life  = build_mat([v for _, g, _, v in exp_vars if g in ('Substance Use', 'Physical & Sleep', 'Diet')])
X_env   = build_mat([v for _, g, _, v in exp_vars if g in ('Physical Environment', 'Socioeconomic & Early Life', 'Psychosocial & Lifestyle')])
X_vasc  = build_mat([df['BMI'].to_numpy(float), df['Systolic_BP_corrected'].to_numpy(float), df['Diastolic_BP_corrected'].to_numpy(float)])

# Also load HbA1c & Haemoglobin from UKB_Biomaker for cardiometabolic/physiological block
bio_sub = pd.read_csv(f'{TBL}/UKB_Biomaker.csv', usecols=['eid', 'Glycated_haemoglobin_HbA1c_0_0', 'Haemoglobin_concentration_0_0'])
df_b = df[['eid']].merge(bio_sub, on='eid', how='left')
X_vasc = build_mat([df['BMI'].to_numpy(float), df['Systolic_BP_corrected'].to_numpy(float),
                    df['Diastolic_BP_corrected'].to_numpy(float),
                    pd.to_numeric(df_b['Glycated_haemoglobin_HbA1c_0_0'], errors='coerce').to_numpy(float),
                    pd.to_numeric(df_b['Haemoglobin_concentration_0_0'], errors='coerce').to_numpy(float)])

# Residualize predictors & outcomes on imaging confounds (+ Age for non-Age blocks so we measure unique variance beyond Age!)
C_img_age = np.column_stack([C_img, X_age])
Q_ia, _ = np.linalg.qr(C_img_age, mode='reduced')

kf = KFold(n_splits=5, shuffle=True, random_state=42)
alphas = np.logspace(1, 5, 10)

def cv_r2(X, y):
    pred = np.empty(len(y))
    for tr, te in kf.split(X):
        reg = RidgeCV(alphas=alphas).fit(X[tr], y[tr])
        pred[te] = reg.predict(X[te])
    return float(1.0 - np.sum((y - pred)**2) / np.sum((y - y.mean())**2))

vp_rows = []
for tcol, tlbl in CORE_TRAITS:
    y_raw = zcol(df[tcol])
    y_noimg = y_raw - Q_img @ (Q_img.T @ y_raw)
    y_noage = y_raw - Q_ia @ (Q_ia.T @ y_raw)
    r2_age  = max(0.0, cv_r2(X_age - Q_img @ (Q_img.T @ X_age), y_noimg)) * 100.0
    r2_prs  = max(0.0, cv_r2(X_prs - Q_ia @ (Q_ia.T @ X_prs), y_noage)) * 100.0
    r2_life = max(0.0, cv_r2(X_life - Q_ia @ (Q_ia.T @ X_life), y_noage)) * 100.0
    r2_env  = max(0.0, cv_r2(X_env - Q_ia @ (Q_ia.T @ X_env), y_noage)) * 100.0
    r2_vasc = max(0.0, cv_r2(X_vasc - Q_ia @ (Q_ia.T @ X_vasc), y_noage)) * 100.0
    vp_rows.append({'gec_trait': tlbl, 'Age_R2_pct': r2_age, 'PRS_36_R2_pct': r2_prs,
                    'Lifestyle_R2_pct': r2_life, 'Env_Socio_R2_pct': r2_env, 'Vasc_Metab_R2_pct': r2_vasc})
    print(f"  {tlbl:18s}: Age={r2_age:.2f}% | PRS(36)={r2_prs:.3f}% | Lifestyle={r2_life:.3f}% | Env/Socio={r2_env:.3f}% | Vasc/Metab={r2_vasc:.3f}%")

pd.DataFrame(vp_rows).to_csv(f'{OUT}/TableS10c_Variance_Partitioning.csv', index=False)
print('\nSTEP 6 LOCAL STATS COMPLETE!')
