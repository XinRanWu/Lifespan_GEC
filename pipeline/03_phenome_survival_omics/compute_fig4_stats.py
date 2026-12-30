#!/usr/bin/env python3
"""
Step 4a: Full-cohort (N = 36,521) Clinical, Cognitive, Survival (Cox PH), and GEC Brain Age analysis.
  1. Phenome-wide scan across UKB_Variables2023NM.csv (180 Tian Ye NM2023 variables) + Cognition + BP + PHQ9,
     automatically controlling dAge = AgeAttend_2_0 - AgeAttend_0_0 for Instance-0 traits!
  2. Multi-domain Instance-2 Cognition (9 tests + Global g) comparing Comp GEC vs Coop Control vs Static FC.
  3. Prospective Cox PH survival (lifelines) for All-Cause Mortality & 7 major incident ICD-10 endpoints
     (plus 2-yr lag sensitivity to rule out reverse causation).
  4. 5-fold CV Brain Age (Comp GEC vs Coop GEC vs Static FC vs FBC vs Combined) + age-bias-corrected GEC_BAG.
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from lifelines import CoxPHFitter

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/fig4_outputs'
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------------------
# 1. Load Inst2 GEC + Master Covariates + Age_0_0 & AttendDate_2_0
# ------------------------------------------------------------------------------
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv')
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
basic_a0 = pd.read_csv(f'{TBL}/UKB_Basic.csv', sep=';', usecols=['eid', 'AgeAttend_0_0'])
att_dt   = pd.read_csv(f'{TBL}/UKB_AttendDate.csv', usecols=['eid', 'AttendDate_0_0', 'AttendDate_2_0'])

df = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                    'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']],
               on='eid', how='inner')
df = df.merge(basic_a0, on='eid', how='left').merge(att_dt, on='eid', how='left')
for c in ['BMI', 't1_vol_eTIV_2_0']:
    df[c] = df[c].fillna(df[c].median())
df['dAge_2_0'] = (df['AgeAttend_2_0'] - df['AgeAttend_0_0']).fillna(
    (df['AgeAttend_2_0'] - df['AgeAttend_0_0']).median()
)

site_d = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
site_mat = site_d.to_numpy(float)
def zcol(arr):
    a = np.asarray(arr, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

base_names = ['AgeAttend_2_0', 'Sex_0_0', 'BMI', 't1_vol_eTIV_2_0',
              'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']
C_inst2 = np.column_stack([np.ones(len(df))] + [zcol(df[c]) for c in base_names] + [site_mat])
C_inst0 = np.column_stack([C_inst2, zcol(df['dAge_2_0'])])

def partial_r(y, x, C):
    m = np.isfinite(y) & np.isfinite(x)
    n = int(m.sum())
    if n < 500:
        return np.nan, np.nan, n
    yy, xx, CC = y[m], x[m], C[m]
    if np.std(yy) < 1e-12 or np.std(xx) < 1e-12:
        return np.nan, np.nan, n
    ry = yy - CC @ np.linalg.lstsq(CC, yy, rcond=None)[0]
    rx = xx - CC @ np.linalg.lstsq(CC, xx, rcond=None)[0]
    r  = float(np.corrcoef(rx, ry)[0, 1])
    dof = n - CC.shape[1] - 1
    tv = r * np.sqrt(dof / max(1.0 - r*r, 1e-12))
    p  = float(2.0 * t_dist.sf(abs(tv), dof))
    return r, p, n

def bh_fdr(pvals):
    p = np.asarray(pvals, float); n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0.0, 1.0)
    return out

# ------------------------------------------------------------------------------
# 2. 5-Fold CV Brain Age (Comp GEC vs Coop GEC vs Static FC vs FBC vs Combined)
# ------------------------------------------------------------------------------
print('=== [1] 5-Fold CV Brain Age (N = 36,521) ===')
ns = np.load(f'{STEP1}/ukb_gec_node_strength_float32.npz')
e2r = {int(e): i for i, e in enumerate(ns['eids_inst2'])}
idx_n = np.array([e2r[int(e)] for e in df['eid']])
node_comp = ns['node_comp_inst2'][idx_n].astype(np.float64)  # N x 376
node_coop = ns['node_coop_inst2'][idx_n].astype(np.float64)  # N x 376

comp_cols = [c for c in df2.columns if c.endswith('_comp_w') or c.endswith('_comp_node') or
             c in ('Cortex_Comp_W', 'Comp_Asymmetry', 'Comp_Coop_Balance', 'Inter_Comp_W', 'Intra_Comp_W', 'Inter_vs_Intra_Comp')]
coop_cols = [c for c in df2.columns if c.endswith('_coop_w') or c.endswith('_coop_node') or c in ('Coop_Control_W', 'CoopModel_W')]
fc_cols   = [c for c in df2.columns if c.endswith('_fc') or c in ('global_fc_emp', 'Emp_Seg_All', 'Emp_Seg_Assoc', 'Emp_FC_Pos_Mean', 'Emp_FC_Neg_Mean')]
fbc_cols  = [c for c in df2.columns if c.endswith('_fbc') or c in ('sc_nnz', 'sc_mean', 'sc_max', 'sc_sum', 'Emp_FBC_Cortex_Mean')]

X_comp = np.hstack([node_comp, df[comp_cols].fillna(0).to_numpy(float)])
X_coop = np.hstack([node_coop, df[coop_cols].fillna(0).to_numpy(float)])
X_fc   = df[fc_cols].fillna(0).to_numpy(float)
X_fbc  = df[fbc_cols].fillna(0).to_numpy(float)
X_fc_fbc = np.hstack([X_fc, X_fbc])
X_all  = np.hstack([X_comp, X_fc, X_fbc])

y_age = df['AgeAttend_2_0'].to_numpy(float)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
alphas = np.logspace(0, 5, 16)

ba_summary = []
ba_preds = {}
for mname, Xm in [
    ('GEC_comp',       X_comp),
    ('GEC_coop',       X_coop),
    ('Static_FC',      X_fc),
    ('Structural_FBC', X_fbc),
    ('FC_plus_FBC',    X_fc_fbc),
    ('GEC_FC_FBC',     X_all),
]:
    pred = np.empty(len(y_age), dtype=float)
    for tr, te in kf.split(Xm):
        sc = StandardScaler().fit(Xm[tr])
        reg = RidgeCV(alphas=alphas).fit(sc.transform(Xm[tr]), y_age[tr])
        pred[te] = reg.predict(sc.transform(Xm[te]))
    r_ba = float(np.corrcoef(y_age, pred)[0, 1])
    mae  = float(np.mean(np.abs(pred - y_age)))
    r2   = float(1.0 - np.sum((y_age - pred)**2) / np.sum((y_age - y_age.mean())**2))
    # Age-bias-corrected BAG (out-of-fold linear bias correction: fit bag ~ age on train folds!)
    bag_corr = np.empty(len(y_age), dtype=float)
    raw_bag = pred - y_age
    for tr, te in kf.split(Xm):
        slope, intercept = np.polyfit(y_age[tr], raw_bag[tr], 1)
        bag_corr[te] = raw_bag[te] - (slope * y_age[te] + intercept)
    ba_preds[mname] = (pred, bag_corr)
    ba_summary.append({'model': mname, 'n_features': Xm.shape[1], 'r': r_ba, 'R2': r2, 'MAE_yr': mae})
    print(f"  {mname:16s} (p={Xm.shape[1]:3d}): r = {r_ba:.4f}, R2 = {r2*100:.2f}%, MAE = {mae:.3f} yr")

pd.DataFrame(ba_summary).to_csv(f'{OUT}/fig4_brain_age_summary.csv', index=False)
df['GEC_BrainAge'] = ba_preds['GEC_comp'][0]
df['GEC_BAG']      = ba_preds['GEC_comp'][1]
df['FC_BAG']       = ba_preds['Static_FC'][1]
df['FBC_BAG']      = ba_preds['Structural_FBC'][1]
df['Comb_BAG']     = ba_preds['GEC_FC_FBC'][1]
df[['eid', 'AgeAttend_2_0', 'GEC_BrainAge', 'GEC_BAG', 'FC_BAG', 'FBC_BAG', 'Comb_BAG']].to_csv(
    f'{DATA}/ukb_gec_brain_age_inst2.csv', index=False
)

# ------------------------------------------------------------------------------
# 3. Instance-2 Cognitive Domains (9 tests + Global g)
# ------------------------------------------------------------------------------
print('\n=== [2] Instance-2 Multi-Domain Cognition (Base + Age) ===')
cog = pd.read_csv(f'{TBL}/UKB_CognitiveScores.txt')
cog = cog.rename(columns={'xeid': 'eid'})
cog_defs = [
    ('x20016_2_0', 'Fluid Intelligence',      +1.0, False),
    ('x23324_2_0', 'Symbol Digit',            +1.0, False),
    ('x20023_2_0', 'Reaction Time (inv)',     -1.0, True),   # log-transform & reverse
    ('x6348_2_0',  'Trail Making A (inv)',    -1.0, True),
    ('x6373_2_0',  'Matrix Pattern',          +1.0, False),
    ('x21004_2_0', 'Tower Rearranging',       +1.0, False),
    ('x20197_2_0', 'Paired Assoc. Memory',    +1.0, False),
    ('x4282_2_0',  'Numeric Memory',          +1.0, False),
    ('x20018_2_0', 'Prospective Memory',      +1.0, False),
]
cog_m = df[['eid']].merge(cog[['eid'] + [c[0] for c in cog_defs]], on='eid', how='left')
cog_z_cols = []
for col, lbl, sgn, do_log in cog_defs:
    v = pd.to_numeric(cog_m[col], errors='coerce').to_numpy(float)
    v[v < 0] = np.nan
    if col == 'x20018_2_0':
        # 1 = correct on 1st attempt -> 1, else 0
        v = np.where(np.isfinite(v), (v == 1).astype(float), np.nan)
    elif do_log:
        v = np.where(v > 0, np.log(v), np.nan)
    v = sgn * v
    cog_m[lbl] = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-12)
    cog_z_cols.append(lbl)

# Global cognition g: mean of available Z-scores for subjects with >= 4 valid tests
valid_cnt = cog_m[cog_z_cols].notna().sum(axis=1)
cog_m['Global Cognition (g)'] = np.where(valid_cnt >= 4, cog_m[cog_z_cols].mean(axis=1), np.nan)
all_cog_lbls = ['Global Cognition (g)'] + cog_z_cols

cog_predictors = [
    ('Cortex_Comp_W',      'Cortex Comp |W-|'),
    ('blk_FPN_DMN_comp_w', 'FPN–DMN Comp'),
    ('GEC_BAG',            'GEC Brain Age Gap'),
    ('Emp_Seg_All',        'Static FC Seg.'),
    ('Coop_Control_W',     'Coop Control W+'),
]
cog_rows = []
for pcol, plbl in cog_predictors:
    xv = df[pcol].to_numpy(float)
    for clbl in all_cog_lbls:
        yv = cog_m[clbl].to_numpy(float)
        r, p, n = partial_r(yv, xv, C_inst2)
        cog_rows.append({'predictor': plbl, 'cog_domain': clbl, 'r': r, 'p': p, 'N': n})
cog_res = pd.DataFrame(cog_rows)
cog_res['q_fdr'] = bh_fdr(cog_res['p'])
cog_res.to_csv(f'{OUT}/fig4_cognition_assoc.csv', index=False)
print('  Global Cognition (g) associations:')
for _, r in cog_res[cog_res['cog_domain'] == 'Global Cognition (g)'].iterrows():
    print(f"    {r['predictor']:20s}: r = {r['r']:+.4f}, p = {r['p']:.2e}, q = {r['q_fdr']:.2e} (N={int(r['N'])})")

# ------------------------------------------------------------------------------
# 4. Phenome-Wide Scan (Tian Ye NM 2023 ~180 variables + BP + PHQ9 + Cog_g)
#    Automatically controls dAge for Instance-0 traits!
# ------------------------------------------------------------------------------
print('\n=== [3] Phenome-Wide Association Scan (Instance-2 & Instance-0+dAge) ===')
vlist = pd.read_excel(f'{TBL}/UKB_VariablesList_TianYe2023NM.xlsx')
# Collapse categories cleanly into 7 readable domains for Manhattan plot
def map_domain(cat):
    c = str(cat)
    if 'Cognition' in c: return 'Cognition'
    if 'Psychosocial' in c or 'Mental' in c: return 'Mood & Psychosocial'
    if 'General Health' in c or 'BP' in c: return 'General Health'
    if 'Sleep' in c or 'Exercise' in c: return 'Sleep & Physical'
    if 'Diet' in c or 'Smoking' in c or 'Alcohol' in c or 'E-device' in c: return 'Lifestyle & Substance'
    if 'Socio' in c or 'Early Life' in c: return 'Sociodem. & Early Life'
    return 'Environment'

with open(f'{TBL}/UKB_Variables2023NM.csv') as f:
    nm_hdr = [c.strip().strip('"') for c in f.readline().strip().split(',')]
nm_set = set(nm_hdr)

# Pick best column per FieldID: prefer -2.0 (Inst2) if present, else -0.0 (Inst0)
chosen_cols = []
for _, r in vlist.iterrows():
    fid = str(int(r['FieldID']))
    c2 = f'{fid}-2.0'
    c0 = f'{fid}-0.0'
    if c2 in nm_set:
        chosen_cols.append((c2, c0 if c0 in nm_set else None, r['Description'], map_domain(r['Category'])))
    elif c0 in nm_set:
        chosen_cols.append((None, c0, r['Description'], map_domain(r['Category'])))

need_cols = ['eid'] + sorted(set([x[0] for x in chosen_cols if x[0]] + [x[1] for x in chosen_cols if x[1]]))
nm_df = pd.read_csv(f'{TBL}/UKB_Variables2023NM.csv', usecols=need_cols)
nm_m  = df[['eid']].merge(nm_df, on='eid', how='left')

# Add BP_2_0 and PHQ9
bp = pd.read_csv(f'{TBL}/UKB_BP_2_0.csv', sep='\t')
phq = pd.read_csv(f'{TBL}/PHQ9.csv')
phq_eid = 'eid' if 'eid' in phq.columns else phq.columns[0]
bp_m  = df[['eid']].merge(bp, on='eid', how='left')
phq_m = df[['eid']].merge(phq.rename(columns={phq_eid: 'eid'}), on='eid', how='left')

phe_traits = []
for c2, c0, desc, dom in chosen_cols:
    use_col, inst_used = None, None
    if c2 is not None:
        v2 = pd.to_numeric(nm_m[c2], errors='coerce').to_numpy(float)
        v2[v2 < 0] = np.nan
        if np.isfinite(v2).sum() >= 5000 and np.nanstd(v2) > 1e-8:
            use_col, inst_used, vals = c2, 2, v2
    if use_col is None and c0 is not None:
        v0 = pd.to_numeric(nm_m[c0], errors='coerce').to_numpy(float)
        v0[v0 < 0] = np.nan
        if np.isfinite(v0).sum() >= 5000 and np.nanstd(v0) > 1e-8:
            use_col, inst_used, vals = c0, 0, v0
    if use_col is not None:
        phe_traits.append((desc, dom, inst_used, vals))

# Add BP_2_0 & Cog_g & 9 Inst2 cognitive tests
for bcol, bdesc in [('Systolic_BP_corrected', 'Systolic Blood Pressure'), ('Diastolic_BP_corrected', 'Diastolic Blood Pressure')]:
    phe_traits.append((bdesc, 'General Health', 2, pd.to_numeric(bp_m[bcol], errors='coerce').to_numpy(float)))
for clbl in all_cog_lbls:
    phe_traits.append((clbl, 'Cognition', 2, cog_m[clbl].to_numpy(float)))
# Add PHQ9 sum if available
phq_num_cols = [c for c in phq_m.columns if c != 'eid']
if phq_num_cols:
    pv_mat = phq_m[phq_num_cols].apply(pd.to_numeric, errors='coerce')
    pv_mat[pv_mat < 0] = np.nan
    phe_traits.append(('PHQ-9 Depression Score', 'Mood & Psychosocial', 2, pv_mat.mean(axis=1).to_numpy(float)))

print(f'  Scanning {len(phe_traits)} curated phenotypes (Inst2={sum(1 for x in phe_traits if x[2]==2)}, Inst0+dAge={sum(1 for x in phe_traits if x[2]==0)})...')
scan_targets = [
    ('Cortex_Comp_W',      'Cortex Comp |W-|'),
    ('blk_FPN_DMN_comp_w', 'FPN–DMN Comp'),
    ('GEC_BAG',            'GEC Brain Age Gap'),
    ('Coop_Control_W',     'Coop Control W+'),
]
phe_rows = []
for tcol, tlbl in scan_targets:
    xv = df[tcol].to_numpy(float)
    for desc, dom, inst_u, yv in phe_traits:
        C_use = C_inst2 if inst_u == 2 else C_inst0
        r, p, n = partial_r(yv, xv, C_use)
        if np.isfinite(p):
            phe_rows.append({'gec_trait': tlbl, 'phenotype': desc, 'domain': dom,
                             'instance': inst_u, 'r': r, 'p': p, 'neglog10p': -np.log10(max(p, 1e-300)), 'N': n})

phe_df = pd.DataFrame(phe_rows)
for tlbl in phe_df['gec_trait'].unique():
    m = phe_df['gec_trait'] == tlbl
    phe_df.loc[m, 'q_fdr'] = bh_fdr(phe_df.loc[m, 'p'].to_numpy())
phe_df.to_csv(f'{OUT}/TableS6_PhenomeWide_Assoc.csv', index=False)

for tlbl in [x[1] for x in scan_targets]:
    sub = phe_df[phe_df['gec_trait'] == tlbl].sort_values('p')
    n_fdr = int((sub['q_fdr'] < 0.05).sum())
    n_bonf = int((sub['p'] < 0.05 / len(sub)).sum())
    top3 = ', '.join(f"{r['phenotype'][:22]}({r['r']:+.3f},p={r['p']:.1e})" for _, r in sub.head(3).iterrows())
    print(f"  {tlbl:20s}: FDR<0.05={n_fdr:3d}, Bonf={n_bonf:2d} | Top3: {top3}")

# ------------------------------------------------------------------------------
# 5. Prospective Cox PH Survival Analysis (All-Cause Mortality & 7 Incident ICD-10 Endpoints)
# ------------------------------------------------------------------------------
print('\n=== [4] Prospective Cox PH Survival (lifelines, Inst2 -> Follow-up) ===')
icd_code = pd.read_excel(f'{TBL}/UKB_ICD10_Coding.xlsx')
icd_code = icd_code[icd_code['DataType'].astype(str).str.strip() == 'Date']
# Map ICD-10 3-char code (e.g. 'G30') -> Date Field ID 'p13XXXX'
code_to_col = {}
for _, r in icd_code.iterrows():
    cd = str(r['Code']).strip().upper()
    fid = f"p{int(r['Field ID'])}"
    code_to_col[cd] = fid

ENDPOINTS = [
    ('All-Cause Mortality',   None),
    ('All-Cause Dementia',    ['F00', 'F01', 'F02', 'F03', 'G30']),
    ('Stroke',                ['I60', 'I61', 'I63', 'I64']),
    ("Parkinson's Disease",   ['G20']),
    ('Major Depression',      ['F32', 'F33']),
    ('Ischemic Heart Dis.',   ['I20', 'I21', 'I22', 'I23', 'I24', 'I25']),
    ('Type 2 Diabetes',       ['E11']),
    ('Hypertension',          ['I10']),
]

# Read only the needed columns from 957 MB UKB_ICD10_Date.csv (fast ~5s!)
with open(f'{TBL}/UKB_ICD10_Date.csv') as f:
    icd_hdr = set(f.readline().strip().split(','))
need_icd_cols = ['eid']
ep_cols = {}
for ep_name, codes in ENDPOINTS:
    if codes is not None:
        cols = [code_to_col[c] for c in codes if c in code_to_col and code_to_col[c] in icd_hdr]
        ep_cols[ep_name] = cols
        need_icd_cols.extend(cols)
need_icd_cols = sorted(set(need_icd_cols))
icd_df = pd.read_csv(f'{TBL}/UKB_ICD10_Date.csv', usecols=need_icd_cols, low_memory=False)
dod_df = pd.read_csv(f'{TBL}/UKB_date_of_death.csv').rename(columns={'userId': 'eid'})

surv_m = df[['eid', 'AttendDate_2_0', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
             't1_vol_eTIV_2_0', 'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0',
             'sc_max', 'r_comp', 'Cortex_Comp_W', 'blk_FPN_DMN_comp_w', 'GEC_BAG', 'Coop_Control_W']].copy()
surv_m = surv_m.merge(dod_df[['eid', '40000_0_0']], on='eid', how='left').merge(icd_df, on='eid', how='left')

t_scan  = pd.to_datetime(surv_m['AttendDate_2_0'], errors='coerce')
t_death = pd.to_datetime(surv_m['40000_0_0'], errors='coerce')
# Administrative censoring date = max observed death date
censor_dt = t_death.max()
print(f"  Scan date range: {t_scan.min().date()} to {t_scan.max().date()} | Censor date: {censor_dt.date()}")

# Precompute earliest date per ICD-10 endpoint
ep_dates = {'All-Cause Mortality': t_death}
for ep_name, cols in ep_cols.items():
    if not cols: continue
    dt_mat = pd.DataFrame({c: pd.to_datetime(surv_m[c], errors='coerce') for c in cols})
    ep_dates[ep_name] = dt_mat.min(axis=1)

# Base Cox covariates: Age + Age^2 + Sex + Site + BMI + TIV + Motion + tSNR + dMRI + sc_max + r_comp
cox_covs = pd.DataFrame({
    'age': zcol(surv_m['AgeAttend_2_0']),
    'age2': zcol(surv_m['AgeAttend_2_0'])**2,
    'sex': zcol(surv_m['Sex_0_0']),
    'bmi': zcol(surv_m['BMI']),
    'tiv': zcol(surv_m['t1_vol_eTIV_2_0']),
    'mot': zcol(surv_m['fmri_all_mean_2_0']),
    'tsnr': zcol(surv_m['fmri_tSNR_clean_2_0']),
    'dmri': zcol(surv_m['dmri_outlier_corr_2_0']),
    'sc_max': zcol(surv_m['sc_max']),
    'r_comp': zcol(surv_m['r_comp']),
})
for c in site_d.columns:
    if c != 'site_11028':  # site 11028 has only n=51 -> merge into reference to prevent zero-event separation
        cox_covs[c] = site_d[c].to_numpy(float)

cox_predictors = [
    ('Cortex_Comp_W',      'Lower Cortex Comp |W-| (per SD)', -1.0),
    ('blk_FPN_DMN_comp_w', 'Lower FPN–DMN Comp (per SD)',     -1.0),
    ('GEC_BAG',            'Higher GEC Brain Age Gap (per SD)',+1.0),
    ('Coop_Control_W',     'Lower Coop Control W+ (per SD)',  -1.0),
]

cox_rows = []
for lag_yr in [0.0, 2.0]:
    for ep_name, _ in ENDPOINTS:
        if ep_name not in ep_dates: continue
        t_ev = ep_dates[ep_name]
        # Exclude prevalent cases (event <= scan_date + lag_yr)
        valid_base = t_scan.notna() & (t_death.isna() | (t_death > t_scan + pd.Timedelta(days=int(lag_yr*365.25))))
        no_prev = t_ev.isna() | (t_ev > t_scan + pd.Timedelta(days=int(lag_yr*365.25)))
        keep = valid_base & no_prev

        t_end = t_ev.fillna(censor_dt)
        if ep_name != 'All-Cause Mortality':
            # Competing censoring at death if died before disease
            t_end = pd.concat([t_end, t_death.fillna(censor_dt)], axis=1).min(axis=1)
        dur_yr = (t_end - t_scan).dt.days / 365.25
        event  = (t_ev.notna() & (t_ev <= t_end) & (t_ev <= censor_dt)).astype(int)
        keep = keep & (dur_yr > lag_yr)
        n_at_risk = int(keep.sum()); n_ev = int(event[keep].sum())
        if n_ev < 30: continue

        for pcol, plbl, sgn in cox_predictors:
            x_std = sgn * zcol(surv_m[pcol].to_numpy(float))
            cdf = cox_covs[keep].copy()
            cdf['pred'] = x_std[keep]
            cdf['dur']  = dur_yr[keep].to_numpy(float)
            cdf['ev']   = event[keep].to_numpy(int)
            cdf = cdf.dropna()
            # Drop any site dummy with <3 events to prevent separation without distorting HR via L2 penalty
            for sc_col in [c for c in cdf.columns if c.startswith('site_')]:
                if cdf.loc[cdf['ev'] == 1, sc_col].sum() < 3:
                    cdf = cdf.drop(columns=[sc_col])
            cph = CoxPHFitter(penalizer=0.0)
            cph.fit(cdf, duration_col='dur', event_col='ev')
            hr = float(np.exp(cph.params_['pred']))
            ci_lo = float(np.exp(cph.confidence_intervals_.loc['pred', '95% lower-bound']))
            ci_hi = float(np.exp(cph.confidence_intervals_.loc['pred', '95% upper-bound']))
            pv = float(cph.summary.loc['pred', 'p'])
            cox_rows.append({
                'lag_yr': lag_yr, 'endpoint': ep_name, 'predictor': plbl, 'pred_col': pcol,
                'N_at_risk': n_at_risk, 'N_events': n_ev, 'HR': hr, 'CI_lo': ci_lo, 'CI_hi': ci_hi, 'p': pv,
                'c_index': float(cph.concordance_index_),
            })

cox_df = pd.DataFrame(cox_rows)
for lag_yr in [0.0, 2.0]:
    for pcol in [x[0] for x in cox_predictors]:
        m = (cox_df['lag_yr'] == lag_yr) & (cox_df['pred_col'] == pcol)
        if m.sum():
            cox_df.loc[m, 'q_fdr'] = bh_fdr(cox_df.loc[m, 'p'].to_numpy())
cox_df.to_csv(f'{OUT}/TableS7_Cox_Survival_Results.csv', index=False)

print('  Primary Prospective Cox PH (lag = 0 yr, GEC_BAG & Lower Cortex Comp |W-|):')
for pcol in ['GEC_BAG', 'Cortex_Comp_W', 'Coop_Control_W']:
    sub = cox_df[(cox_df['lag_yr'] == 0.0) & (cox_df['pred_col'] == pcol)]
    print(f'  --- {pcol} ---')
    for _, r in sub.iterrows():
        st = '*' if r['q_fdr'] < 0.05 else ''
        print(f"    {r['endpoint']:22s} (ev={int(r['N_events']):4d}): HR={r['HR']:.3f} [{r['CI_lo']:.3f}, {r['CI_hi']:.3f}], p={r['p']:.2e}, q={r['q_fdr']:.3f} {st}")

print(f'\nALL STEP 4a STATS COMPLETE! Saved to {OUT}')
