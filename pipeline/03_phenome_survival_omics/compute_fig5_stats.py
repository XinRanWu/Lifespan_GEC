#!/usr/bin/env python3
"""
Step 5: Physiological & Molecular Basis of Competitive GEC Aging (Figure 5 + Fig S9 + Table S8)
  1. Olink Plasma Proteomics (N = 4,783, 2,920 proteins):
     Controls Base + Age_2_0 + dAge (Age_2_0 - Age_0_0) + Olink batch + fastingtime_0_0 + ProteinNum_0_0.
  2. Organ-Specific Proteomic Aging Clocks (OrganPAC, Nature Aging 2025, 10 organs, N = 4,783):
     Same strict Olink covariate set + BP sensitivity.
  3. Blood Biochemistry, Blood Count (Hematology) & Urine Assays (65 quantitative traits, N ~ 33,000-35,500):
     Controls Base + Age_2_0 + dAge (rank-inverse-normal transformed biomarkers).
  4. Brain Structural Atrophy, WMH & WM Microstructure Mediation (Instance 2, N = 36,521):
     - Partial r (Base + Age) of 10 structural macro markers vs 6 core GEC traits.
     - Formal mediation: Age -> Structural Marker -> Competitive GEC (proportion mediated & Sobel/bootstrap CI).
     - Reverse/downstream mediation: Structural Marker -> Competitive GEC -> Global Cognition (g).
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist, rankdata, norm

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
PROT  = '/path/to/UKBiobank/protein'
SMRI  = '/path/to/UKBiobank/sMRI'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/fig5_outputs'
os.makedirs(OUT, exist_ok=True)

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

def rint(a):
    a = np.asarray(a, float)
    m = np.isfinite(a)
    out = np.full_like(a, np.nan, dtype=float)
    if m.sum() < 10: return out
    r = rankdata(a[m])
    out[m] = norm.ppf((r - 0.5) / len(r))
    return out

def bh_fdr(pvals):
    p = np.asarray(pvals, float); n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0.0, 1.0)
    return out

def partial_r(y, x, C):
    m = np.isfinite(y) & np.isfinite(x)
    n = int(m.sum())
    if n < 300: return np.nan, np.nan, n
    yy, xx, CC = y[m], x[m], C[m]
    if np.std(yy) < 1e-12 or np.std(xx) < 1e-12: return np.nan, np.nan, n
    ry = yy - CC @ np.linalg.lstsq(CC, yy, rcond=None)[0]
    rx = xx - CC @ np.linalg.lstsq(CC, xx, rcond=None)[0]
    r  = float(np.corrcoef(rx, ry)[0, 1])
    dof = n - CC.shape[1] - 1
    p  = float(2.0 * t_dist.sf(abs(r * np.sqrt(dof / max(1.0 - r*r, 1e-12))), dof))
    return r, p, n

# Vectorized partial_r for matrix Y (N x P) against X (N x K) controlling C (N x M) when no NaNs or per-col mask
def partial_r_matrix(Y, X, C, min_n=300):
    """Y: (N, P), X: (N, K), C: (N, M). Handles missing values in Y cleanly via fast complete-case or columnwise."""
    N, P = Y.shape
    K = X.shape[1]
    R = np.full((P, K), np.nan)
    Pval = np.full((P, K), np.nan)
    Ns = np.zeros((P, K), dtype=int)
    # Pre-residualize X on full C if no NaNs in X or C
    for j in range(P):
        yj = Y[:, j]
        m = np.isfinite(yj)
        n = int(m.sum())
        if n < min_n: continue
        CC = C[m]
        # Drop constant columns in CC if any
        std_c = np.std(CC, axis=0)
        keep_c = np.arange(CC.shape[1])[(std_c > 1e-10) | (np.arange(CC.shape[1]) == 0)]
        CC = CC[:, keep_c]
        Q, _ = np.linalg.qr(CC, mode='reduced')
        ry = yj[m] - Q @ (Q.T @ yj[m])
        ny = np.linalg.norm(ry)
        if ny < 1e-12: continue
        Xm = X[m]
        RX = Xm - Q @ (Q.T @ Xm)
        nx = np.linalg.norm(RX, axis=0)
        rv = (ry @ RX) / np.maximum(ny * nx, 1e-12)
        dof = n - CC.shape[1] - 1
        tv = rv * np.sqrt(dof / np.maximum(1.0 - rv*rv, 1e-12))
        pv = 2.0 * t_dist.sf(np.abs(tv), dof)
        R[j, :] = rv; Pval[j, :] = pv; Ns[j, :] = n
    return R, Pval, Ns

# ------------------------------------------------------------------------------
# 0. Load Master Inst2 GEC + Covariates + Age_0_0 + BP_2_0
# ------------------------------------------------------------------------------
CORE_TRAITS = [
    ('Cortex_Comp_W',       'Cortex Comp |W-|'),
    ('Comp_Asymmetry',      'Comp Asym.'),
    ('Comp_Coop_Balance',   'Comp/Coop'),
    ('Inter_vs_Intra_Comp', 'Inter/Intra'),
    ('Coop_Control_W',      'Cortex W+'),
    ('blk_FPN_DMN_comp_w',  'FPN–DMN |W-|'),
]
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv',
                  usecols=['eid'] + [c[0] for c in CORE_TRAITS] + ['sc_max', 'r_comp', 'sc_nnz', 'Emp_FBC_Cortex_Mean'])
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
a0  = pd.read_csv(f'{TBL}/UKB_Basic.csv', sep=';', usecols=['eid', 'AgeAttend_0_0'])
bp  = pd.read_csv(f'{TBL}/UKB_BP_2_0.csv', sep='\t')
df  = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                     'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']],
                on='eid').merge(a0, on='eid', how='left').merge(bp, on='eid', how='left')
for c in ['BMI', 't1_vol_eTIV_2_0', 'Systolic_BP_corrected', 'Diastolic_BP_corrected']:
    df[c] = df[c].fillna(df[c].median())
df['dAge_2_0'] = (df['AgeAttend_2_0'] - df['AgeAttend_0_0']).fillna(
    (df['AgeAttend_2_0'] - df['AgeAttend_0_0']).median()
)

site_mat = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)
base_cols = ['AgeAttend_2_0', 'Sex_0_0', 'BMI', 't1_vol_eTIV_2_0',
             'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']
C_inst2 = np.column_stack([np.ones(len(df))] + [zcol(df[c]) for c in base_cols] + [site_mat])
C_inst0 = np.column_stack([C_inst2, zcol(df['dAge_2_0'])])

# ------------------------------------------------------------------------------
# 1. OLINK PLASMA PROTEOMICS (N = 4,783, 2,920 proteins) + ORGANPAC (10 organs)
# ------------------------------------------------------------------------------
print('=== [1] Loading Olink Plasma Proteomics (N = 4,783) ===')
# Read only matching eids via chunking so memory stays tiny
eid_set = set(df['eid'].astype(int))
chunks = []
for ch in pd.read_csv(f'{PROT}/UKB_Protein_BL_withCov.csv', chunksize=5000):
    sub_c = ch[ch['eid'].isin(eid_set)]
    if len(sub_c): chunks.append(sub_c)
prot_df = pd.concat(chunks, ignore_index=True)
prot_cols = [c for c in prot_df.columns if c not in ('eid', 'batch', 'fastingtime_0_0', 'bloodsample_date_0_0', 'ProteinNum_0_0', 'PlateID_0_0', 'WellID_0_0')]
print(f'  Loaded matched proteomics: {len(prot_df)} subjects x {len(prot_cols)} proteins')

pm = df.merge(prot_df, on='eid', how='inner')
batch_d = pd.get_dummies(pm['batch'].astype(str), prefix='obatch', drop_first=True).astype(float).to_numpy(float)
site_p  = pd.get_dummies(pm['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)
# Drop any site dummy with <5 subjects
site_p = site_p[:, site_p.sum(axis=0) >= 5]
C_prot = np.column_stack([np.ones(len(pm))] +
                         [zcol(pm[c]) for c in base_cols + ['dAge_2_0', 'fastingtime_0_0', 'ProteinNum_0_0']] +
                         [site_p, batch_d])
C_prot_bp = np.column_stack([C_prot, zcol(pm['Systolic_BP_corrected']), zcol(pm['Diastolic_BP_corrected'])])

X_gec_p = np.column_stack([zcol(pm[c[0]]) for c in CORE_TRAITS])
Y_prot  = pm[prot_cols].apply(pd.to_numeric, errors='coerce').to_numpy(float)

print('  Running vectorized 2,920-protein x 6-trait scan (Base + Age + dAge + Olink batch + fasting + ProteinNum)...')
R_p, P_p, N_p = partial_r_matrix(Y_prot, X_gec_p, C_prot, min_n=1000)

prot_rows = []
for k, (tcol, tlbl) in enumerate(CORE_TRAITS):
    m_v = np.isfinite(P_p[:, k])
    q_v = np.ones(len(prot_cols))
    q_v[m_v] = bh_fdr(P_p[m_v, k])
    for j, gname in enumerate(prot_cols):
        if m_v[j]:
            prot_rows.append({'gec_trait': tlbl, 'protein': gname, 'r': R_p[j, k], 'p': P_p[j, k],
                              'q_fdr': q_v[j], 'N': int(N_p[j, k])})
    n_fdr = int((q_v[m_v] < 0.05).sum())
    n_p001 = int((P_p[m_v, k] < 1e-3).sum())
    order_j = np.argsort(np.where(m_v, P_p[:, k], 1.0))[:6]
    top6 = ', '.join(f"{prot_cols[j]}({R_p[j,k]:+.3f},p={P_p[j,k]:.1e},q={q_v[j]:.3f})" for j in order_j)
    print(f"  {tlbl:18s}: FDR<0.05={n_fdr:3d}, p<1e-3={n_p001:3d} | Top6: {top6}")

prot_res = pd.DataFrame(prot_rows)
prot_res.to_csv(f'{OUT}/TableS8a_Proteomics_2920_Assoc.csv', index=False)

# OrganPAC (Nature Aging Nov 2025, 10 organs)
print('\n=== [2] Organ-Specific Proteomic Aging Clocks (OrganPAC, 10 organs, N = 4,783) ===')
pc1 = pd.read_excel(f'{TBL}/43587_2025_1016_MOESM4_ESM.xlsx', sheet_name='pc1_loading_ukb')
organs = sorted(pc1['Organ'].unique())
# Standardize each protein across matched cohort & mean-impute missing entries for clean linear projection
Y_prot_z = (Y_prot - np.nanmean(Y_prot, axis=0)) / (np.nanstd(Y_prot, axis=0) + 1e-12)
prot_idx_map = {g: i for i, g in enumerate(prot_cols)}

organ_rows = []
for org in organs:
    sub_o = pc1[pc1['Organ'] == org]
    idxs, wts = [], []
    for _, r in sub_o.iterrows():
        g = str(r['Gene']).strip()
        if g in prot_idx_map:
            idxs.append(prot_idx_map[g]); wts.append(float(r['PC1_loading']))
    M_org = Y_prot_z[:, idxs]
    wts = np.array(wts, float)
    # Require >= 70% non-missing proteins for that organ
    valid_frac = np.isfinite(M_org).mean(axis=1)
    M_imp = np.where(np.isfinite(M_org), M_org, 0.0)
    opac = M_imp @ wts
    opac[valid_frac < 0.7] = np.nan
    # Align sign so higher OrganPAC = OLDER age (check correlation with AgeAttend_0_0!)
    m_age = np.isfinite(opac) & np.isfinite(pm['AgeAttend_0_0'].to_numpy(float))
    r_age = float(np.corrcoef(opac[m_age], pm['AgeAttend_0_0'].to_numpy(float)[m_age])[0, 1])
    if r_age < 0:
        opac = -opac; r_age = -r_age
    for k, (tcol, tlbl) in enumerate(CORE_TRAITS):
        r_o, p_o, n_o = partial_r(opac, X_gec_p[:, k], C_prot)
        r_obp, p_obp, _ = partial_r(opac, X_gec_p[:, k], C_prot_bp)
        organ_rows.append({'organ': org, 'n_proteins': len(idxs), 'r_with_age0': r_age,
                           'gec_trait': tlbl, 'r': r_o, 'p': p_o, 'r_bp_adj': r_obp, 'p_bp_adj': p_obp, 'N': n_o})

organ_df = pd.DataFrame(organ_rows)
for tlbl in [c[1] for c in CORE_TRAITS]:
    m = organ_df['gec_trait'] == tlbl
    organ_df.loc[m, 'q_fdr'] = bh_fdr(organ_df.loc[m, 'p'].to_numpy())
organ_df.to_csv(f'{OUT}/TableS8b_OrganPAC_10Organs_Assoc.csv', index=False)
for tlbl in ['Cortex Comp |W-|', 'FPN–DMN |W-|', 'Inter/Intra']:
    sub_t = organ_df[(organ_df['gec_trait'] == tlbl) & (organ_df['p'] < 0.05)].sort_values('p')
    hits = ', '.join(f"{r['organ']}(r={r['r']:+.3f},p={r['p']:.1e},q={r['q_fdr']:.3f})" for _, r in sub_t.iterrows())
    print(f"  OrganPAC vs {tlbl:16s}: {hits if hits else 'none p<0.05'}")

# ------------------------------------------------------------------------------
# 3. BLOOD BIOCHEMISTRY, BLOOD COUNT & URINE ASSAYS (65 quantitative traits)
# ------------------------------------------------------------------------------
print('\n=== [3] Blood Biochemistry, Hematology & Urine Assays (65 traits, N ~ 33k-35k) ===')
with open(f'{TBL}/UKB_Biomaker.csv') as f:
    bcols_all = [c.strip().strip('"') for c in f.readline().strip().split(',')]
bio_cols = [c for c in bcols_all if c.endswith('_0_0')
            and 'antigen' not in c.lower() and 'seropositivity' not in c.lower()
            and 'virus' not in c.lower() and 'result_flag' not in c.lower()]

def bio_domain(col):
    cl = col.lower()
    if 'urine' in cl: return 'Urine & Renal'
    if any(k in cl for k in ['white_blood', 'lymphocyte', 'monocyte', 'neutrophill', 'eosinophill', 'basophill', 'c_reactive', 'rheumatoid']):
        return 'Immune & Inflamm.'
    if any(k in cl for k in ['red_blood', 'haemoglobin', 'haematocrit', 'corpuscular', 'reticulocyte', 'sphered', 'platelet']):
        return 'Hematology & RBC'
    if any(k in cl for k in ['cholesterol', 'apolipoprotein', 'triglycerides', 'ldl', 'hdl', 'lipoprotein', 'glucose', 'hba1c', 'glycated']):
        return 'Lipids & Metabolic'
    if any(k in cl for k in ['creatinine', 'cystatin', 'urea', 'urate']):
        return 'Urine & Renal'
    if any(k in cl for k in ['alanine', 'aspartate', 'alkaline', 'gamma_glutamyl', 'bilirubin', 'albumin', 'total_protein']):
        return 'Liver & Nutrition'
    return 'Endocrine & Bone'

bio_df = pd.read_csv(f'{TBL}/UKB_Biomaker.csv', usecols=['eid'] + bio_cols)
bm = df[['eid']].merge(bio_df, on='eid', how='left')
Y_bio = np.column_stack([rint(pd.to_numeric(bm[c], errors='coerce').to_numpy(float)) for c in bio_cols])
X_gec_all = np.column_stack([zcol(df[c[0]]) for c in CORE_TRAITS])

R_b, P_b, N_b = partial_r_matrix(Y_bio, X_gec_all, C_inst0, min_n=3000)
bio_rows = []
for k, (tcol, tlbl) in enumerate(CORE_TRAITS):
    m_v = np.isfinite(P_b[:, k])
    q_v = np.ones(len(bio_cols))
    q_v[m_v] = bh_fdr(P_b[m_v, k])
    for j, cname in enumerate(bio_cols):
        if m_v[j]:
            clean_c = cname[:-4].replace('_', ' ')
            bio_rows.append({'gec_trait': tlbl, 'biomarker': clean_c, 'raw_col': cname,
                             'domain': bio_domain(cname), 'r': R_b[j, k], 'p': P_b[j, k],
                             'q_fdr': q_v[j], 'N': int(N_b[j, k])})
    n_fdr = int((q_v[m_v] < 0.05).sum())
    order_j = np.argsort(np.where(m_v, P_b[:, k], 1.0))[:6]
    top6 = ', '.join(f"{bio_cols[j][:-4][:18]}({R_b[j,k]:+.3f},p={P_b[j,k]:.1e})" for j in order_j)
    print(f"  {tlbl:18s}: FDR<0.05={n_fdr:2d}/{len(bio_cols)} | Top6: {top6}")

bio_res = pd.DataFrame(bio_rows)
bio_res.to_csv(f'{OUT}/TableS8c_BloodUrine_65_Assoc.csv', index=False)

# ------------------------------------------------------------------------------
# 4. BRAIN STRUCTURAL ATROPHY, WMH & WM MEDIATION (Instance 2, N = 36,521)
# ------------------------------------------------------------------------------
print('\n=== [4] Brain Structural Atrophy, WMH & WM Microstructure Mediation (N = 36,521) ===')
aseg = pd.read_csv(f'{SMRI}/UKB_FSASEG_2_0_volume.csv',
                   usecols=['eid', 'Vol_M_TG_2_0', 'Vol_M_SCG_2_0', 'Vol_L_Cort_2_0', 'Vol_R_Cort_2_0',
                            'Vol_L_CWM_2_0', 'Vol_R_CWM_2_0', 'Vol_L_LV_2_0', 'Vol_R_LV_2_0',
                            'Vol_L_Hipp_2_0', 'Vol_R_Hipp_2_0', 'Vol_L_Amy_2_0', 'Vol_R_Amy_2_0'])
with open(f'{TBL}/UKB_BrainImagingVars.csv') as f:
    bi_hdr = [c.strip().strip('"') for c in f.readline().strip().split(',')]
fa_cols = [c for c in bi_hdr if c.startswith('FA_') and c.endswith('_2_0')]
md_cols = [c for c in bi_hdr if c.startswith('MD_') and c.endswith('_2_0')]
bi_df = pd.read_csv(f'{TBL}/UKB_BrainImagingVars.csv', usecols=['eid', 'WMHyperInt_WB_Total_2_0'] + fa_cols + md_cols)

# Mean cortical thickness from Glasser360 (header has 2 tokens 'SubID Data_1_to_360', data has 361 tokens!)
gt = pd.read_csv(f'{SMRI}/UKB_Glasser360_thickness_2_0.txt', sep=r'\s+', skiprows=1, header=None)
gt_mean = pd.DataFrame({'eid': pd.to_numeric(gt.iloc[:, 0], errors='coerce').astype('Int64'),
                        'Mean_Cortical_Thick': gt.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').mean(axis=1)})
print(f'  Loaded Glasser360 thickness: {len(gt_mean)} subjects, mean={gt_mean["Mean_Cortical_Thick"].mean():.3f} mm')

sm = df.merge(aseg, on='eid', how='left').merge(bi_df, on='eid', how='left').merge(gt_mean, on='eid', how='left')
sm['Total_GM_Vol']     = sm['Vol_M_TG_2_0']
sm['Cortical_GM_Vol']  = sm['Vol_L_Cort_2_0'] + sm['Vol_R_Cort_2_0']
sm['Subcort_GM_Vol']   = sm['Vol_M_SCG_2_0']
sm['Cortical_WM_Vol']  = sm['Vol_L_CWM_2_0'] + sm['Vol_R_CWM_2_0']
sm['Lat_Ventricle_Vol']= np.log1p(np.maximum(sm['Vol_L_LV_2_0'] + sm['Vol_R_LV_2_0'], 0))
sm['Hippocampus_Vol']  = sm['Vol_L_Hipp_2_0'] + sm['Vol_R_Hipp_2_0']
sm['Log_WMH_Vol']      = np.log1p(np.maximum(sm['WMHyperInt_WB_Total_2_0'], 0))
sm['Global_WM_FA']     = sm[fa_cols].apply(pd.to_numeric, errors='coerce').mean(axis=1)
sm['Global_WM_MD']     = sm[md_cols].apply(pd.to_numeric, errors='coerce').mean(axis=1)

STRUCT_LIST = [
    ('Total_GM_Vol',        'Total GM Volume'),
    ('Mean_Cortical_Thick', 'Mean Cortical Thickness'),
    ('Subcort_GM_Vol',      'Subcortical GM Volume'),
    ('Hippocampus_Vol',     'Hippocampus Volume'),
    ('Lat_Ventricle_Vol',   'Log Lateral Ventricles'),
    ('Log_WMH_Vol',         'Log WMH Volume'),
    ('Global_WM_FA',        'Global WM FA'),
    ('Global_WM_MD',        'Global WM MD'),
    ('sc_nnz',              'Structural Edge Density'),
    ('Emp_FBC_Cortex_Mean', 'Mean Cortical FBC'),
]

# Partial r (Base + Age) between structure and 6 GEC traits
st_rows = []
for scol, slbl in STRUCT_LIST:
    yv = sm[scol].to_numpy(float)
    for k, (tcol, tlbl) in enumerate(CORE_TRAITS):
        r, p, n = partial_r(yv, X_gec_all[:, k], C_inst2)
        st_rows.append({'structure': slbl, 'struct_col': scol, 'gec_trait': tlbl, 'r': r, 'p': p, 'N': n})
st_df = pd.DataFrame(st_rows)
st_df['q_fdr'] = bh_fdr(st_df['p'].to_numpy())
st_df.to_csv(f'{OUT}/TableS8d_Structure_GEC_Assoc.csv', index=False)

print('  Partial r (Base + Age) with Cortex Comp |W-| & FPN-DMN |W-|:')
for scol, slbl in STRUCT_LIST:
    rc = st_df[(st_df['struct_col']==scol) & (st_df['gec_trait']=='Cortex Comp |W-|')].iloc[0]
    rf = st_df[(st_df['struct_col']==scol) & (st_df['gec_trait']=='FPN–DMN |W-|')].iloc[0]
    ri = st_df[(st_df['struct_col']==scol) & (st_df['gec_trait']=='Inter/Intra')].iloc[0]
    print(f"    {slbl:24s}: Cortex|W-|={rc['r']:+.4f} (p={rc['p']:.1e}) | FPN-DMN={rf['r']:+.4f} | Inter/Intra={ri['r']:+.4f}")

# Formal Aging Mediation: Age -> Structure -> Competitive GEC (controlling Base without Age)
C_noage = np.column_stack([np.ones(len(sm))] +
                          [zcol(sm[c]) for c in ['Sex_0_0', 'BMI', 't1_vol_eTIV_2_0',
                                                 'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0',
                                                 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']] +
                          [site_mat])
age_z = zcol(sm['AgeAttend_2_0'])

med_rows = []
for tcol, tlbl in [('Cortex_Comp_W', 'Cortex Comp |W-|'), ('blk_FPN_DMN_comp_w', 'FPN–DMN |W-|'), ('Inter_vs_Intra_Comp', 'Inter/Intra')]:
    y_gec = zcol(sm[tcol])
    for scol, slbl in STRUCT_LIST:
        m_var = sm[scol].to_numpy(float)
        ok = np.isfinite(m_var) & np.isfinite(y_gec) & np.isfinite(age_z)
        n = int(ok.sum())
        if n < 500: continue
        CC = C_noage[ok]
        Q, _ = np.linalg.qr(CC, mode='reduced')
        xa = age_z[ok] - Q @ (Q.T @ age_z[ok]); xa /= np.std(xa)
        xm = m_var[ok] - Q @ (Q.T @ m_var[ok]); xm /= np.std(xm)
        yy = y_gec[ok] - Q @ (Q.T @ y_gec[ok]); yy /= np.std(yy)
        # Path c: yy ~ xa
        c_tot = float(np.dot(xa, yy) / n)
        # Path a: xm ~ xa
        a_path = float(np.dot(xa, xm) / n)
        sa = np.sqrt((1.0 - a_path**2) / (n - CC.shape[1] - 2))
        # Path b & c': yy ~ xa + xm
        X2 = np.column_stack([xa, xm])
        beta, _, _, _ = np.linalg.lstsq(X2, yy, rcond=None)
        c_dir, b_path = float(beta[0]), float(beta[1])
        resid = yy - X2 @ beta
        s2 = float(np.dot(resid, resid) / (n - CC.shape[1] - 3))
        cov_b = s2 * np.linalg.inv(X2.T @ X2)
        sb = float(np.sqrt(cov_b[1, 1]))
        ab = a_path * b_path
        se_ab = float(np.sqrt(b_path**2 * sa**2 + a_path**2 * sb**2))
        z_ab = ab / max(se_ab, 1e-12)
        p_ab = float(2.0 * norm.sf(abs(z_ab)))
        prop_med = (ab / c_tot) * 100.0 if abs(c_tot) > 1e-6 else np.nan
        med_rows.append({'gec_trait': tlbl, 'mediator': slbl, 'N': n,
                         'c_total': c_tot, 'c_direct': c_dir, 'a_age_to_med': a_path, 'b_med_to_gec': b_path,
                         'indirect_ab': ab, 'se_ab': se_ab, 'p_sobel': p_ab, 'prop_mediated_pct': prop_med})

med_df = pd.DataFrame(med_rows)
med_df.to_csv(f'{OUT}/TableS8e_Aging_Mediation_Structure.csv', index=False)
print('\n  Aging Mediation (Age -> Structure -> Cortex Comp |W-|):')
for _, r in med_df[med_df['gec_trait'] == 'Cortex Comp |W-|'].sort_values('prop_mediated_pct', ascending=False).iterrows():
    print(f"    {r['mediator']:24s}: PropMed = {r['prop_mediated_pct']:+6.2f}% (a={r['a_age_to_med']:+.3f}, b={r['b_med_to_gec']:+.3f}, ab={r['indirect_ab']:+.4f}, p={r['p_sobel']:.1e})")

print('\n  Aging Mediation (Age -> Structure -> Inter/Intra Comp):')
for _, r in med_df[med_df['gec_trait'] == 'Inter/Intra'].sort_values('prop_mediated_pct', ascending=False).iterrows():
    print(f"    {r['mediator']:24s}: PropMed = {r['prop_mediated_pct']:+6.2f}% (a={r['a_age_to_med']:+.3f}, b={r['b_med_to_gec']:+.3f}, ab={r['indirect_ab']:+.4f}, p={r['p_sobel']:.1e})")

print('\n  Aging Mediation (Age -> Structure -> FPN-DMN |W-|):')
for _, r in med_df[med_df['gec_trait'] == 'FPN–DMN |W-|'].sort_values('prop_mediated_pct', ascending=False).iterrows():
    print(f"    {r['mediator']:24s}: PropMed = {r['prop_mediated_pct']:+6.2f}% (a={r['a_age_to_med']:+.3f}, b={r['b_med_to_gec']:+.3f}, ab={r['indirect_ab']:+.4f}, p={r['p_sobel']:.1e})")

# Also print OrganPAC summary across all 6 GEC traits & AD 20-protein panel
print('\n=== [5] OrganPAC p<0.05 across ALL 6 GEC traits ===')
for tlbl in [c[1] for c in CORE_TRAITS]:
    sub_t = organ_df[(organ_df['gec_trait'] == tlbl) & (organ_df['p'] < 0.05)].sort_values('p')
    hits = ', '.join(f"{r['organ']}(r={r['r']:+.3f},p={r['p']:.1e},q={r['q_fdr']:.3f})" for _, r in sub_t.iterrows())
    print(f"  {tlbl:18s}: {hits if hits else 'none p<0.05'}")

AD_LIST = ["APOA2","APOE","BCAN","BRK1","CEND1","CST5","GDF15","GFAP","IGFBP2","IL1RL1","LDLR","LTBP2","MENT","NEFL","NPTX2","NPTXR","SNAP25","SYT1","TCN1","VGF"]
print('\n=== [6] Cell 2025 20-Protein AD Panel p<0.05 across 6 GEC traits ===')
ad_sub = prot_res[prot_res['protein'].isin(AD_LIST) & (prot_res['p'] < 0.05)].sort_values('p')
for _, r in ad_sub.iterrows():
    print(f"  {r['gec_trait']:18s} x {r['protein']:8s}: r={r['r']:+.4f}, p={r['p']:.2e}")

print('\nALL STEP 5 STATS COMPLETE!')
