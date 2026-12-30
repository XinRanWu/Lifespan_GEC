#!/usr/bin/env python3
"""
Comprehensive Statistical Revisions Addressing Independent Review (Items 1-5):
  [1] Exact-date Longitudinal Analysis (N = 2,494) with visit-level covariates, selection-bias check,
      and formal Age x Sign (Comp vs Coop) interaction.
  [2] Strict Leak-Free In-Fold 5-Fold CV Variance Partitioning for Figure 6 (PC1-10 in common baseline,
      no negative-R2 clipping, Full - Drop-One-Block paired bootstrap 95% CI).
  [3] Figure 3 Shared-Knot Design Info + Joint Covariate-Adjusted Quantile Regression + Asymmetry trough 95% CI.
  [4] Figure 4 Paired Bootstrap Cognition Advantage (FPN-DMN |W-| vs Static FC) + Cox PH Person-Years,
      Schoenfeld PH Test, Simplified/Penalized Dementia (n=91) Sensitivity.
  [5] Figure 7 Out-of-Sample (N=36,171) Brain Age Calibration + Strict Matched-Weight Budget Slices +
      Empirical UKB N=36,521 Aging Slopes of Segregation & Metastability.
All outputs saved cleanly to full_cohort_data/review_revisions/.
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist, norm
import statsmodels.api as sm_api
from statsmodels.regression.quantile_regression import QuantReg
from patsy import dmatrix, build_design_matrices
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/review_revisions'
os.makedirs(OUT, exist_ok=True)

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

def bh_fdr(pvals):
    p = np.asarray(pvals, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0.0, 1.0); return out

# Load master Inst2 & Inst3 tables
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv')
df3 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst3.csv')
cov2 = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
att  = pd.read_csv(f'{TBL}/UKB_AttendDate.csv', usecols=['eid', 'AttendDate_0_0', 'AttendDate_2_0', 'AttendDate_3_0'])
mri_cov = pd.read_csv(f'{TBL}/UKB_BrainMRICov.tsv', sep='\t',
                      usecols=['eid', 'fmri_all_mean_2_0', 'fmri_all_mean_3_0', 'fmri_tSNR_clean_2_0', 'fmri_tSNR_clean_3_0',
                               'site_2_0', 'site_3_0'] if False else None, nrows=1)
mri_cols_avail = list(mri_cov.columns)
rf_cov = pd.read_csv(f'{TBL}/UKB_rfMRIcov.csv', nrows=1)
gpc = pd.read_csv(f'{TBL}/UKB_GenePC.csv',
                  usecols=['userId', 'TDI_0_0', 'Edu_0_0', 'Centre_2_0'] + [f'PC{i}_0_{i}' for i in range(1, 11)]).rename(columns={'userId': 'eid'})
bp2 = pd.read_csv(f'{TBL}/UKB_BP_2_0.csv', sep='\t')
a0  = pd.read_csv(f'{TBL}/UKB_Basic.csv', sep=';', usecols=['eid', 'AgeAttend_0_0'])

df = df2.merge(cov2[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                     'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']], on='eid')
df = df.merge(att, on='eid', how='left').merge(bp2, on='eid', how='left').merge(a0, on='eid', how='left')
for c in ['BMI', 't1_vol_eTIV_2_0', 'Systolic_BP_corrected', 'Diastolic_BP_corrected']:
    df[c] = df[c].fillna(df[c].median())
site_mat = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)

# ==============================================================================
# [1] EXACT-DATE LONGITUDINAL ANALYSIS (N = 2,494) + SELECTION BIAS + AGE x SIGN
# ==============================================================================
print('=== [1] Exact-Date Longitudinal Audit & Selection-Bias Check (N = 2,494) ===')
# Load Inst3 motion & tSNR from UKB_BrainMRICov.tsv if present
need_mri3 = ['eid'] + [c for c in ['fmri_all_mean_3_0', 'fmri_tSNR_clean_3_0', 'dmri_outlier_corr_3_0', 'Centre_3_0'] if c in mri_cols_avail]
mri3 = pd.read_csv(f'{TBL}/UKB_BrainMRICov.tsv', sep='\t', usecols=need_mri3)
# Also check UKB_Basic for Centre_3_0 if not in BrainMRICov
with open(f'{TBL}/UKB_Basic.csv') as f: bhdr = f.readline().strip().split(';')
c3_col = [c for c in bhdr if 'Centre_3_0' in c or '54_3_0' in c]
if c3_col:
    b3 = pd.read_csv(f'{TBL}/UKB_Basic.csv', sep=';', usecols=['eid', c3_col[0]]).rename(columns={c3_col[0]: 'Centre_3_0'})
    mri3 = mri3.merge(b3, on='eid', how='left')

long_df = df.merge(df3, on='eid', suffixes=('_2', '_3'), how='inner').merge(mri3, on='eid', how='left')
d2_dt = pd.to_datetime(long_df['AttendDate_2_0'], errors='coerce')
d3_dt = pd.to_datetime(long_df['AttendDate_3_0'], errors='coerce')
long_df['dt_yr'] = (d3_dt - d2_dt).dt.days / 365.25
ok_dt = (long_df['dt_yr'] >= 0.5) & (long_df['dt_yr'] <= 10.0)
long_df = long_df[ok_dt].copy()
print(f"  Valid exact-date longitudinal pairs: N = {len(long_df)}, dt = {long_df['dt_yr'].mean():.3f} ± {long_df['dt_yr'].std():.3f} yr (range {long_df['dt_yr'].min():.2f}-{long_df['dt_yr'].max():.2f} yr)")

# Selection bias check: Repeat cohort vs Full cohort demographics
print(f"  Selection bias check: Full Inst2 Age={df['AgeAttend_2_0'].mean():.2f}±{df['AgeAttend_2_0'].std():.2f}, r_comp={df['r_comp'].mean():.4f} | Repeat N={len(long_df)} Base Age={long_df['AgeAttend_2_0'].mean():.2f}±{long_df['AgeAttend_2_0'].std():.2f}, r_comp={long_df['r_comp_2'].mean():.4f}")

# Longitudinal covariates: baseline Age, Sex, fixed baseline site dummies, delta_motion, delta_tSNR, delta_r_comp, delta_sc_max (+ site_changed if available)
long_df['d_motion'] = (long_df['fmri_all_mean_3_0'] - long_df['fmri_all_mean_2_0']).fillna(0.0) if 'fmri_all_mean_3_0' in long_df.columns else 0.0
long_df['d_tsnr']   = (long_df['fmri_tSNR_clean_3_0'] - long_df['fmri_tSNR_clean_2_0']).fillna(0.0) if 'fmri_tSNR_clean_3_0' in long_df.columns else 0.0
long_df['d_rcomp']  = long_df['r_comp_3'] - long_df['r_comp_2']
long_df['d_scmax']  = long_df['sc_max_3'] - long_df['sc_max_2']
if 'Centre_3_0' in long_df.columns:
    has_both_sites = long_df['Centre_3_0'].notna() & long_df['Centre_2_0'].notna()
    long_df['site_changed'] = np.where(
        has_both_sites, (long_df['Centre_3_0'] != long_df['Centre_2_0']).astype(float), np.nan
    )
else:
    long_df['site_changed'] = np.nan
print(f"  Site changes: {int(long_df['site_changed'].sum())} of {int(long_df['site_changed'].notna().sum())} known; {int(long_df['site_changed'].isna().sum())} unknown")

site_l = pd.get_dummies(long_df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
X_long_cov = pd.DataFrame({
    'age0': zcol(long_df['AgeAttend_2_0']),
    'sex':  zcol(long_df['Sex_0_0']),
    'd_mot': zcol(long_df['d_motion']),
    'd_tsnr': zcol(long_df['d_tsnr']),
    'd_rcomp': zcol(long_df['d_rcomp']),
    'd_scmax': zcol(long_df['d_scmax']),
})
for c in site_l.columns:
    if site_l[c].sum() >= 10: X_long_cov[c] = site_l[c].to_numpy(float)
if long_df['site_changed'].notna().all() and long_df['site_changed'].sum() >= 5:
    X_long_cov['site_changed'] = long_df['site_changed'].to_numpy(float)

# Compare 9 traits: Full Cross-Sec (SD/decade) | Repeat-Subsample Cross-Sec (SD/decade) | Exact-Date Unadjusted Long | Exact-Date Visit-Adjusted Long
LONG_TRAITS = [
    ('Cortex_Comp_W',       'Cortex Comp |W-|'),
    ('blk_FPN_DMN_comp_w',  'FPN–DMN |W-|'),
    ('Comp_Coop_Balance',   'Comp/Coop'),
    ('Inter_vs_Intra_Comp', 'Inter/Intra'),
    ('Comp_Asymmetry',      'Comp Asym.'),
    ('blk_DAN_DMN_comp_w',  'DAN–DMN |W-|'),
    ('Coop_Control_W',      'Cortex W+ (Comp model)'),
    ('CoopModel_W',         'Cortex W+ (Coop-only)'),
]
base_cov_cols = ['Sex_0_0','BMI','t1_vol_eTIV_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','sc_max','r_comp']
X_cs_full = sm_api.add_constant(np.column_stack([df['AgeAttend_2_0'].to_numpy(float)/10.0] + [zcol(df[c]) for c in base_cov_cols] + [site_mat]))
# Repeat subsample baseline cross-sectional design
rep_mask = df['eid'].isin(set(long_df['eid'])).to_numpy()
X_cs_rep = sm_api.add_constant(np.column_stack([df.loc[rep_mask, 'AgeAttend_2_0'].to_numpy(float)/10.0] +
                                               [zcol(df.loc[rep_mask, c]) for c in base_cov_cols] + [site_mat[rep_mask]]))

long_rows = []
for col, lbl in LONG_TRAITS:
    sd_base = float(df[col].std())
    # 1. Full cross-sectional (SD/decade)
    m_full = sm_api.OLS(df[col].to_numpy(float) / sd_base, X_cs_full).fit()
    b_cs_full = float(m_full.params[1])
    # 2. Repeat-subsample baseline cross-sectional (SD/decade)
    m_rep = sm_api.OLS(df.loc[rep_mask, col].to_numpy(float) / sd_base, X_cs_rep).fit()
    b_cs_rep, p_cs_rep = float(m_rep.params[1]), float(m_rep.pvalues[1])
    # 3. Exact-date annualized longitudinal change (SD/decade): y_rate = ((Y3 - Y2)/sd_base) / (dt_yr/10)
    y_rate = ((long_df[f'{col}_3'].to_numpy(float) - long_df[f'{col}_2'].to_numpy(float)) / sd_base) / (long_df['dt_yr'].to_numpy(float) / 10.0)
    # 3a. Unadjusted exact-date mean (HC3)
    m_unadj = sm_api.OLS(y_rate, np.ones((len(y_rate), 1))).fit(cov_type='HC3')
    # 3b. Conditional annualized change at zero visit differences (HC3).
    # This model does not include baseline site, age or sex.
    # Even better: regress Delta_Y ~ dt_decade + dt_decade*age0 + d_mot + d_tsnr + d_rcomp + d_scmax + site_dummies (slope on dt_decade = exact visit-level rate!)
    dy_sd = (long_df[f'{col}_3'].to_numpy(float) - long_df[f'{col}_2'].to_numpy(float)) / sd_base
    X_dy = sm_api.add_constant(np.column_stack([
        long_df['dt_yr'].to_numpy(float) / 10.0,
        X_long_cov.to_numpy(float)
    ]))
    # The delta covariates are not centered, so the intercept is conditional
    # on zero differences rather than the average change in this cohort.
    X_rate_adj = sm_api.add_constant(np.column_stack([
        long_df['d_motion'].to_numpy(float),
        long_df['d_tsnr'].to_numpy(float),
        long_df['d_rcomp'].to_numpy(float),
        long_df['d_scmax'].to_numpy(float),
    ]))
    m_adj = sm_api.OLS(y_rate, X_rate_adj).fit(cov_type='HC3')
    b_l, se_l, p_l = float(m_adj.params[0]), float(m_adj.bse[0]), float(m_adj.pvalues[0])
    long_rows.append({
        'trait': lbl, 'col': col, 'N_long': len(long_df),
        'cs_full_SD_per_dec': b_cs_full, 'cs_rep2494_SD_per_dec': b_cs_rep, 'cs_rep_p': p_cs_rep,
        'long_unadj_SD_per_dec': float(m_unadj.params[0]), 'long_unadj_p': float(m_unadj.pvalues[0]),
        'long_adj_SD_per_dec': b_l, 'long_adj_SE': se_l,
        'long_adj_CI_lo': b_l - 1.96*se_l, 'long_adj_CI_hi': b_l + 1.96*se_l, 'long_adj_p': p_l,
    })

ldf = pd.DataFrame(long_rows)
ldf['long_adj_q'] = bh_fdr(ldf['long_adj_p'].to_numpy())
ldf.to_csv(f'{OUT}/Rev1_ExactDate_Longitudinal_Audit.csv', index=False)
for _, r in ldf.iterrows():
    print(f"  {r['trait']:22s}: CS_36k={r['cs_full_SD_per_dec']:+.3f} | CS_2494={r['cs_rep2494_SD_per_dec']:+.3f} | Long_adj={r['long_adj_SD_per_dec']:+.3f} [{r['long_adj_CI_lo']:+.3f},{r['long_adj_CI_hi']:+.3f}] p={r['long_adj_p']:.2e} q={r['long_adj_q']:.3f}")

# Formal within-subject Age x Sign interaction: Z(Cortex_Comp_W) - Z(Coop_Control_W) ~ Age + Base
diff_sign_cs = zcol(df['Cortex_Comp_W']) - zcol(df['Coop_Control_W'])
m_int_cs = sm_api.OLS(diff_sign_cs, X_cs_full).fit()
print(f"  Cross-sectional Age x Sign (Comp - Coop): beta = {m_int_cs.params[1]:+.4f} SD/decade, t = {m_int_cs.tvalues[1]:.2f}, p = {m_int_cs.pvalues[1]:.2e}")
diff_sign_l = ((long_df['Cortex_Comp_W_3'] - long_df['Cortex_Comp_W_2'])/df['Cortex_Comp_W'].std() -
               (long_df['Coop_Control_W_3'] - long_df['Coop_Control_W_2'])/df['Coop_Control_W'].std()).to_numpy(float) / (long_df['dt_yr'].to_numpy(float)/10.0)
m_int_l = sm_api.OLS(diff_sign_l, X_rate_adj).fit(cov_type='HC3')
print(f"  Longitudinal  Age x Sign (Comp - Coop): beta = {m_int_l.params[0]:+.4f} SD/decade, p = {m_int_l.pvalues[0]:.2e}")

# ==============================================================================
# [2] STRICT LEAK-FREE IN-FOLD 5-FOLD CV VARIANCE PARTITIONING (FIGURE 6)
# ==============================================================================
print('\n=== [2] Leak-Free In-Fold 5-Fold CV Variance Partitioning (PC1-10 in common baseline, no 0-clip) ===')
PRS_COLS = ['p26202','p26204','p26206','p26210','p26212','p26214','p26216','p26218','p26220','p26223',
            'p26225','p26227','p26229','p26232','p26234','p26238','p26240','p26242','p26244','p26246',
            'p26248','p26250','p26252','p26254','p26258','p26260','p26265','p26267','p26269','p26273',
            'p26275','p26278','p26283','p26285','p26287','p26289']
prs_raw = pd.read_csv(f'{TBL}/UKB_PRS.tsv', sep='\t', usecols=['eid'] + PRS_COLS)
gbt = pd.read_csv(f'{TBL}/UKB_Genotyping_Batch.csv')
bio_sub = pd.read_csv(f'{TBL}/UKB_Biomaker.csv', usecols=['eid', 'Glycated_haemoglobin_HbA1c_0_0', 'Haemoglobin_concentration_0_0'])
# Key lifestyle & env variables (from UKB_Variables2023NM.csv)
vlist = pd.read_excel(f'{TBL}/UKB_VariablesList_TianYe2023NM.xlsx')
with open(f'{TBL}/UKB_Variables2023NM.csv') as f: nm_hdr = set(c.strip().strip('"') for c in f.readline().strip().split(','))
life_cols, env_cols = [], []
for _, r in vlist.iterrows():
    cat = str(r['Category']).lower()
    fid = str(int(r['FieldID']))
    col = f'{fid}-2.0' if f'{fid}-2.0' in nm_hdr else (f'{fid}-0.0' if f'{fid}-0.0' in nm_hdr else None)
    if col is None: continue
    if any(k in cat for k in ('alcohol', 'smoking', 'exercise', 'sleep', 'diet')): life_cols.append(col)
    elif any(k in cat for k in ('environment', 'socio', 'early', 'psychosocial')): env_cols.append(col)
nm_use = pd.read_csv(f'{TBL}/UKB_Variables2023NM.csv', usecols=['eid'] + sorted(set(life_cols + env_cols)))

df6 = df[['eid','Cortex_Comp_W','blk_FPN_DMN_comp_w','Inter_vs_Intra_Comp','Comp_Coop_Balance','Comp_Asymmetry','Coop_Control_W',
          'AgeAttend_2_0','Sex_0_0','BMI','Centre_2_0','t1_vol_eTIV_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0',
          'dmri_outlier_corr_2_0','sc_max','r_comp','Systolic_BP_corrected','Diastolic_BP_corrected']].copy()
df6 = df6.merge(gpc[['eid','TDI_0_0','Edu_0_0'] + [f'PC{i}_0_{i}' for i in range(1,11)]], on='eid', how='left')
df6 = df6.merge(gbt, on='eid', how='left').merge(prs_raw, on='eid', how='left').merge(bio_sub, on='eid', how='left').merge(nm_use, on='eid', how='left')
df6['gene_array'] = (pd.to_numeric(df6['gene_batch'], errors='coerce').fillna(0) >= 0).astype(float)

# Build raw matrices (keeping NaNs for strict IN-FOLD median imputation!)
def to_raw_mat(cols):
    arrs = []
    for c in cols:
        v = pd.to_numeric(df6[c], errors='coerce').to_numpy(float)
        if c in nm_hdr: v[v < 0] = np.nan
        if np.isfinite(v).sum() >= 5000 and np.nanstd(v) > 1e-8:
            arrs.append(v)
    return np.column_stack(arrs)

pc_cols = [f'PC{i}_0_{i}' for i in range(1, 11)]
M_base_raw = np.column_stack([
    df6['AgeAttend_2_0'].to_numpy(float), df6['AgeAttend_2_0'].to_numpy(float)**2,
    df6['Sex_0_0'].to_numpy(float), df6['t1_vol_eTIV_2_0'].to_numpy(float),
    df6['fmri_all_mean_2_0'].to_numpy(float), df6['fmri_tSNR_clean_2_0'].to_numpy(float),
    df6['dmri_outlier_corr_2_0'].to_numpy(float), df6['sc_max'].to_numpy(float),
    df6['r_comp'].to_numpy(float), df6['gene_array'].to_numpy(float),
    to_raw_mat(pc_cols), site_mat
])
M_prs_raw  = to_raw_mat(PRS_COLS)
M_life_raw = to_raw_mat(life_cols)
M_env_raw  = to_raw_mat(env_cols + ['TDI_0_0', 'Edu_0_0'])
M_vasc_raw = to_raw_mat(['BMI', 'Systolic_BP_corrected', 'Diastolic_BP_corrected', 'Glycated_haemoglobin_HbA1c_0_0', 'Haemoglobin_concentration_0_0'])

kf = KFold(n_splits=5, shuffle=True, random_state=42)
alphas = np.logspace(1, 5, 10)

def impute_and_scale_fold(M_tr, M_te):
    med = np.nanmedian(M_tr, axis=0)
    tr = np.where(np.isfinite(M_tr), M_tr, med)
    te = np.where(np.isfinite(M_te), M_te, med)
    mu = tr.mean(axis=0); sd = tr.std(axis=0); sd[sd < 1e-12] = 1.0
    return (tr - mu) / sd, (te - mu) / sd

def eval_fold_drop_blocks(y_all):
    """Exact leak-free in-fold 5-fold CV: fit OLS on Base(Age+Confounds+PC1-10) in train fold,
       then predict residual y on test fold with Full vs Drop-one-block RidgeCV (keeping negative R2!)."""
    blocks = {'PRS36': M_prs_raw, 'Lifestyle': M_life_raw, 'EnvSocio': M_env_raw, 'VascMetab': M_vasc_raw}
    bnames = list(blocks.keys())
    y_resid_oof = np.empty(len(y_all))
    pred_full = np.empty(len(y_all))
    pred_drop = {b: np.empty(len(y_all)) for b in bnames}
    pred_only = {b: np.empty(len(y_all)) for b in bnames}

    for tr, te in kf.split(M_base_raw):
        B_tr, B_te = impute_and_scale_fold(M_base_raw[tr], M_base_raw[te])
        B_tr_c = np.column_stack([np.ones(len(tr)), B_tr])
        B_te_c = np.column_stack([np.ones(len(te)), B_te])
        beta_y = np.linalg.lstsq(B_tr_c, y_all[tr], rcond=None)[0]
        ry_tr = y_all[tr] - B_tr_c @ beta_y
        ry_te = y_all[te] - B_te_c @ beta_y
        y_resid_oof[te] = ry_te

        # Impute & residualize each predictor block strictly inside training fold
        X_tr_d, X_te_d = {}, {}
        for b in bnames:
            Mt, Me = impute_and_scale_fold(blocks[b][tr], blocks[b][te])
            beta_x = np.linalg.lstsq(B_tr_c, Mt, rcond=None)[0]
            X_tr_d[b] = Mt - B_tr_c @ beta_x
            X_te_d[b] = Me - B_te_c @ beta_x

        # Full model
        XF_tr = np.hstack([X_tr_d[b] for b in bnames])
        XF_te = np.hstack([X_te_d[b] for b in bnames])
        pred_full[te] = RidgeCV(alphas=alphas).fit(XF_tr, ry_tr).predict(XF_te)

        # Single-block & Drop-one-block models
        for b in bnames:
            pred_only[b][te] = RidgeCV(alphas=alphas).fit(X_tr_d[b], ry_tr).predict(X_te_d[b])
            XD_tr = np.hstack([X_tr_d[k] for k in bnames if k != b])
            XD_te = np.hstack([X_te_d[k] for k in bnames if k != b])
            pred_drop[b][te] = RidgeCV(alphas=alphas).fit(XD_tr, ry_tr).predict(XD_te)

    ss_tot = float(np.sum((y_resid_oof - y_resid_oof.mean())**2))
    r2_full = (1.0 - float(np.sum((y_resid_oof - pred_full)**2)) / ss_tot) * 100.0
    out = {'Full_R2_pct': r2_full}
    rng = np.random.default_rng(42)
    e_full = (y_resid_oof - pred_full)**2
    for b in bnames:
        r2_only = (1.0 - float(np.sum((y_resid_oof - pred_only[b])**2)) / ss_tot) * 100.0
        r2_drop = (1.0 - float(np.sum((y_resid_oof - pred_drop[b])**2)) / ss_tot) * 100.0
        dr2_uniq = r2_full - r2_drop
        # Paired bootstrap CI for unique Delta R^2 on test squared-error differences
        e_drop = (y_resid_oof - pred_drop[b])**2
        diff_e = e_drop - e_full
        # Fast vectorized 500-bootstrap
        idx_b = rng.integers(0, len(diff_e), size=(500, len(diff_e)))
        dr2_bs = (diff_e[idx_b].sum(axis=1) / ss_tot) * 100.0
        out[f'{b}_only_R2_pct'] = r2_only
        out[f'{b}_uniq_dR2_pct'] = dr2_uniq
        out[f'{b}_uniq_CI_lo'] = float(np.percentile(dr2_bs, 2.5))
        out[f'{b}_uniq_CI_hi'] = float(np.percentile(dr2_bs, 97.5))
    return out

vp_rev_rows = []
for col, lbl in [('Cortex_Comp_W','Cortex |W-|'), ('blk_FPN_DMN_comp_w','FPN–DMN |W-|'),
                 ('Inter_vs_Intra_Comp','Inter/Intra'), ('Comp_Coop_Balance','Comp/Coop'),
                 ('Comp_Asymmetry','Comp Asym.'), ('Coop_Control_W','Cortex W+')]:
    res_vp = eval_fold_drop_blocks(zcol(df6[col]))
    res_vp['trait'] = lbl
    vp_rev_rows.append(res_vp)
    print(f"  {lbl:14s}: Full={res_vp['Full_R2_pct']:+.3f}% | Only(PRS={res_vp['PRS36_only_R2_pct']:+.3f}%, Life={res_vp['Lifestyle_only_R2_pct']:+.3f}%, Env={res_vp['EnvSocio_only_R2_pct']:+.3f}%, Vasc={res_vp['VascMetab_only_R2_pct']:+.3f}%) | Uniq(PRS={res_vp['PRS36_uniq_dR2_pct']:+.3f}%, Life={res_vp['Lifestyle_uniq_dR2_pct']:+.3f}%, Vasc={res_vp['VascMetab_uniq_dR2_pct']:+.3f}%)")
pd.DataFrame(vp_rev_rows).to_csv(f'{OUT}/Rev2_LeakFree_Variance_Partitioning.csv', index=False)

# ==============================================================================
# [3] FIG 3 SHARED-KNOT JOINT QUANTILE SPLINE & ASYMMETRY TROUGH 95% CI
# ==============================================================================
print('\n=== [3] Fig 3 Shared-Knot Joint Covariate-Adjusted Quantile Spline & Asymmetry Trough ===')
age_arr = df['AgeAttend_2_0'].to_numpy(float)
age_grid = np.linspace(46.0, 81.0, 141)
dmat_age = dmatrix("cr(age, df=4, lower_bound=46.0, upper_bound=81.0) - 1", {"age": age_arr}, return_type='dataframe')
dmat_grid = build_design_matrices([dmat_age.design_info], {"age": age_grid}, return_type='dataframe')[0]
C_joint = np.column_stack([np.ones(len(df)), dmat_age.to_numpy(float)] + [zcol(df[c]) for c in base_cov_cols] + [site_mat])
X_grid_0 = np.column_stack([np.ones(len(age_grid)), dmat_grid.to_numpy(float), np.zeros((len(age_grid), C_joint.shape[1] - 5))])

y_asym = zcol(df['Comp_Asymmetry'])
qr_med = QuantReg(y_asym, C_joint).fit(q=0.50, max_iter=2000)
pred_asym = X_grid_0 @ qr_med.params
trough_idx = int(np.argmin(pred_asym))
trough_age = float(age_grid[trough_idx])

# 200-bootstrap CI for Comp Asymmetry trough age (joint OLS spline for speed & stability + QuantReg median check)
rng_a = np.random.default_rng(2026)
trough_bs = []
for _ in range(300):
    ii = rng_a.integers(0, len(y_asym), size=len(y_asym))
    b_ls = np.linalg.lstsq(C_joint[ii], y_asym[ii], rcond=None)[0]
    p_ls = X_grid_0 @ b_ls
    trough_bs.append(float(age_grid[int(np.argmin(p_ls))]))
print(f"  Comp Asymmetry joint quantile-50 trough = {trough_age:.1f} yr | OLS-spline 300-bootstrap median = {np.median(trough_bs):.1f} yr (95% CI: [{np.percentile(trough_bs, 2.5):.1f}, {np.percentile(trough_bs, 97.5):.1f}] yr)")

# ==============================================================================
# [4] FIG 4 PAIRED COGNITION BOOTSTRAP + COX PH DIAGNOSTICS (PERSON-YEARS, PH TEST, PENALIZED DEMENTIA)
# ==============================================================================
print('\n=== [4] Fig 4 Paired Cognition Bootstrap & Cox PH Sensitivity Audit ===')
cog = pd.read_csv(f'{TBL}/UKB_CognitiveScores.txt').rename(columns={'xeid': 'eid'})
cog_defs = [('x20016_2_0',+1,False),('x23324_2_0',+1,False),('x6373_2_0',+1,False),('x21004_2_0',+1,False),
            ('x6348_2_0',-1,True),('x20023_2_0',-1,True),('x20197_2_0',+1,False),('x4282_2_0',+1,False),('x20018_2_0',+1,False)]
cm = df[['eid']].merge(cog[['eid'] + [c[0] for c in cog_defs]], on='eid', how='left')
zc_list = []
for col, sgn, dolog in cog_defs:
    v = pd.to_numeric(cm[col], errors='coerce').to_numpy(float); v[v < 0] = np.nan
    if col == 'x20018_2_0': v = np.where(np.isfinite(v), (v == 1).astype(float), np.nan)
    elif dolog: v = np.where(v > 0, np.log(v), np.nan)
    v = sgn * v
    zc_list.append((v - np.nanmean(v)) / (np.nanstd(v) + 1e-12))
Z_cog = np.column_stack(zc_list)
g_comp = np.where(np.isfinite(Z_cog).sum(axis=1) >= 4, np.nanmean(Z_cog, axis=1), np.nan)

C_bp = np.column_stack([np.ones(len(df))] + [zcol(df[c]) for c in ['AgeAttend_2_0'] + base_cov_cols + ['Systolic_BP_corrected','Diastolic_BP_corrected']] + [site_mat])
ok_c = np.isfinite(g_comp) & np.isfinite(df['blk_FPN_DMN_comp_w']) & np.isfinite(df['blk_FPN_DMN_fc'])
Q_c, _ = np.linalg.qr(C_bp[ok_c], mode='reduced')
rg = g_comp[ok_c] - Q_c @ (Q_c.T @ g_comp[ok_c]); rg /= np.std(rg)
r_gec = df.loc[ok_c, 'blk_FPN_DMN_comp_w'].to_numpy(float); r_gec = r_gec - Q_c @ (Q_c.T @ r_gec); r_gec /= np.std(r_gec)
r_fc  = df.loc[ok_c, 'blk_FPN_DMN_fc'].to_numpy(float); r_fc = r_fc - Q_c @ (Q_c.T @ r_fc); r_fc /= np.std(r_fc)
r1 = float(np.corrcoef(rg, r_gec)[0, 1])
r2 = float(np.corrcoef(rg, r_fc)[0, 1])
rng_c = np.random.default_rng(42)
diffs_c = []
n_c = len(rg)
for _ in range(2000):
    ii = rng_c.integers(0, n_c, size=n_c)
    diffs_c.append(float(np.corrcoef(rg[ii], r_gec[ii])[0, 1] - np.corrcoef(rg[ii], r_fc[ii])[0, 1]))
diffs_c = np.array(diffs_c)
p_diff = float(2.0 * min((diffs_c <= 0).mean(), (diffs_c >= 0).mean()))
print(f"  Paired Bootstrap (N={n_c}): r(FPN-DMN |W-|, g)={r1:+.4f} vs r(FPN-DMN FC, g)={r2:+.4f} | Delta r={r1-r2:+.4f} (95% CI [{np.percentile(diffs_c,2.5):+.4f}, {np.percentile(diffs_c,97.5):+.4f}], p={p_diff:.4e})")

# Cox PH Diagnostics for Dementia (n=91), Heart Failure (n=346), All-Cause Mortality (n=406)
icd_code = pd.read_excel(f'{TBL}/UKB_ICD10_Coding.xlsx')
icd_code = icd_code[icd_code['DataType'].astype(str).str.strip() == 'Date']
code_to_col = {str(r['Code']).strip().upper(): f"p{int(r['Field ID'])}" for _, r in icd_code.iterrows()}
eps_diag = [('All-Cause Mortality', None), ('All-Cause Dementia', ['F00','F01','F02','F03','G30']), ('Heart Failure', ['I50']), ('Atrial Fibrillation', ['I48'])]
with open(f'{TBL}/UKB_ICD10_Date.csv') as f: icd_hdr = set(c.strip().strip('"') for c in f.readline().strip().split(','))
need_icd = sorted(set(code_to_col[cd] for _, cds in eps_diag if cds for cd in cds if cd in code_to_col and code_to_col[cd] in icd_hdr))
icd_df = pd.read_csv(f'{TBL}/UKB_ICD10_Date.csv', usecols=['eid'] + need_icd, low_memory=False)
death_df = pd.read_csv(f'{TBL}/UKB_date_of_death.csv')
d_eid = 'eid' if 'eid' in death_df.columns else death_df.columns[0]
d_col = next(c for c in death_df.columns if 'date' in c.lower() or '40000' in c)
death_df = death_df[[d_eid, d_col]].rename(columns={d_eid: 'eid', d_col: 'death_date'}).drop_duplicates('eid')
sm_s = df.merge(icd_df, on='eid', how='left').merge(death_df, on='eid', how='left')
t_scan = pd.to_datetime(sm_s['AttendDate_2_0'], errors='coerce')
t_death = pd.to_datetime(sm_s['death_date'], errors='coerce')
censor_death = t_death.max()
all_icd_dts = [pd.to_datetime(sm_s[c], errors='coerce').max() for c in need_icd]
censor_icd = max(d for d in all_icd_dts if pd.notna(d))

cox_diag_rows = []
for ep_name, cds in eps_diag:
    t_ev = t_death if cds is None else pd.concat([pd.to_datetime(sm_s[code_to_col[cd]], errors='coerce') for cd in cds if cd in code_to_col and code_to_col[cd] in sm_s.columns], axis=1).min(axis=1)
    c_dt = censor_death if ep_name == 'All-Cause Mortality' else censor_icd
    keep = t_scan.notna() & (t_death.isna() | (t_death > t_scan)) & (t_ev.isna() | (t_ev > t_scan))
    t_end = t_ev.fillna(c_dt) if ep_name == 'All-Cause Mortality' else pd.concat([t_ev.fillna(c_dt), t_death.fillna(c_dt)], axis=1).min(axis=1)
    t_end = t_end.clip(upper=c_dt)  # selected cutoff must bound every risk interval
    dur = (t_end - t_scan).dt.days / 365.25
    ev  = (t_ev.notna() & (t_ev <= t_end) & (t_ev <= c_dt)).astype(int)
    keep = keep & (dur > 0)
    py = float(dur[keep].sum())
    for pcol, plbl in [('Cortex_Comp_W','Cortex |W-|'), ('blk_FPN_DMN_comp_w','FPN-DMN |W-|'), ('Inter_vs_Intra_Comp','Inter/Intra'), ('Coop_Control_W','Cortex W+')]:
        # Simplified parsimonious model (Age + Age^2 + Sex + Motion + SBP + DBP) & L2-penalized (0.1) sensitivity
        cdf = pd.DataFrame({
            'pred': -zcol(sm_s[pcol])[keep], 'age': zcol(sm_s['AgeAttend_2_0'])[keep],
            'age2': zcol(sm_s['AgeAttend_2_0'])[keep]**2, 'sex': zcol(sm_s['Sex_0_0'])[keep],
            'mot': zcol(sm_s['fmri_all_mean_2_0'])[keep], 'sbp': zcol(sm_s['Systolic_BP_corrected'])[keep],
            'dbp': zcol(sm_s['Diastolic_BP_corrected'])[keep], 'dur': dur[keep].to_numpy(float), 'ev': ev[keep].to_numpy(int)
        }).dropna()
        cph_simp = CoxPHFitter(penalizer=0.0).fit(cdf, duration_col='dur', event_col='ev')
        cph_pen  = CoxPHFitter(penalizer=0.1).fit(cdf, duration_col='dur', event_col='ev')
        ph_res = proportional_hazard_test(cph_simp, cdf, time_transform='rank')
        ph_p_pred = float(ph_res.summary.loc['pred', 'p']) if 'pred' in ph_res.summary.index else np.nan
        cox_diag_rows.append({
            'endpoint': ep_name, 'predictor': plbl, 'N_at_risk': len(cdf), 'N_events': int(cdf['ev'].sum()),
            'person_years': round(py, 1),
            'HR_parsimonious': float(np.exp(cph_simp.params_['pred'])), 'p_parsimonious': float(cph_simp.summary.loc['pred', 'p']),
            'HR_penalized_0.1': float(np.exp(cph_pen.params_['pred'])), 'p_penalized_0.1': float(cph_pen.summary.loc['pred', 'p']),
            'PH_test_p_pred': ph_p_pred,
        })
cd_df = pd.DataFrame(cox_diag_rows)
cd_df.to_csv(f'{OUT}/Rev4_Cox_Diagnostics_Sensitivity.csv', index=False)
print('  Cox PH Diagnostics (Dementia & Heart Failure, parsimonious + penalized + Schoenfeld PH test):')
for _, r in cd_df[cd_df['endpoint'].isin(['All-Cause Dementia', 'Heart Failure'])].iterrows():
    print(f"    {r['endpoint']:18s} | {r['predictor']:12s}: N_ev={r['N_events']:3d}, PY={r['person_years']:8.0f} | HR_simp={r['HR_parsimonious']:.2f}(p={r['p_parsimonious']:.3f}) | HR_pen={r['HR_penalized_0.1']:.2f} | PH_p={r['PH_test_p_pred']:.3f}")

# ==============================================================================
# [5] FIG 7 OUT-OF-SAMPLE BRAIN AGE + MATCHED-WEIGHT BUDGET SLICES + EMPIRICAL AGING SLOPES
# ==============================================================================
print('\n=== [5] Fig 7 Leak-Free Out-of-Sample Brain Age, Matched-Weight Slices & Empirical Aging Slopes ===')
f7 = pd.read_csv(f'{DATA}/fig7_outputs/fig7_ablation500_results.csv')
abl_eids = set(f7['eid'].astype(int))
# Retrain 41-feature Brain Age model strictly excluding the 350 ablated subjects!
ba_old = np.load(f'{DATA}/fig7_outputs/fc_brainage_model_36k.npz', allow_pickle=True)
fc_cols = list(ba_old['fc_cols'])
tr_mask = ~df['eid'].isin(abl_eids).to_numpy()
X_tr_ba = df.loc[tr_mask, fc_cols].fillna(0.0).to_numpy(float)
y_tr_ba = df.loc[tr_mask, 'AgeAttend_2_0'].to_numpy(float)
X_te_ba = df.loc[~tr_mask, fc_cols].fillna(0.0).to_numpy(float)
y_te_ba = df.loc[~tr_mask, 'AgeAttend_2_0'].to_numpy(float)
sc_oo = StandardScaler().fit(X_tr_ba)
reg_oo = RidgeCV(alphas=np.logspace(0, 5, 16)).fit(sc_oo.transform(X_tr_ba), y_tr_ba)
pred_emp_oo = reg_oo.predict(sc_oo.transform(X_te_ba))
# Check correlation between old in-sample coef and strict out-of-sample coef
r_coef = float(np.corrcoef(ba_old['coef'], reg_oo.coef_)[0, 1])
print(f"  Strict Out-of-Sample Brain Age (train N={tr_mask.sum()}, excl. 350 ablated): coef r vs full = {r_coef:.6f} | Test 350 true age={y_te_ba.mean():.2f}, emp-FC pred={pred_emp_oo.mean():.2f} (MAE={np.mean(np.abs(pred_emp_oo-y_te_ba)):.2f})")

# Matched-Weight Budget Slices (interpolating each subject's curve at exact common removed_w!)
base7 = f7[(f7['condition']=='Global_Comp') & (f7['dose']==0.0)].set_index('eid')
slice_specs = [
    ('Global_Comp', 'Global_Coop_Matched', 20.0, 'Global Comp vs Coop (|W|=20.0)'),
    ('Assoc_Comp',  'Sensory_Comp_Matched', 5.0, 'Assoc vs Sensory (matched |W|=5.0)'),
    ('Long_Comp',   'Short_Comp_Matched',   5.0, 'Long vs Short (matched |W|=5.0)'),
    ('Inter_Comp',  'Intra_Comp_Matched',   1.2, 'Inter vs Intra (matched |W|=1.2)'),
    ('Sub_Comp',    'RandCtx_Comp_Matched', 1.0, 'Subcortex vs RandCtx (matched |W|=1.0)'),
]
def interp_at_w(df_cond, target_w, metric):
    vals = {}
    for eid, grp in df_cond.groupby('eid'):
        g = grp.sort_values('removed_w')
        ws = g['removed_w'].to_numpy(float)
        ys = g[metric].to_numpy(float) - float(base7.loc[eid, metric])
        # Interpolation is valid only when this subject actually reaches the
        # requested budget. np.interp otherwise returns the endpoint value.
        if ws.min() <= target_w <= ws.max():
            vals[eid] = float(np.interp(target_w, ws, ys))
    return vals

slice_rows = []
for ct, cc, w_bud, slbl in slice_specs:
    dt_c = f7[f7['condition']==ct]; dc_c = f7[f7['condition']==cc]
    for met in ['Seg_All', 'Seg_Assoc', 'FC_G1_SD', 'FC_G2_SD', 'BrainAge_FC', 'Metastability']:
        vt = interp_at_w(dt_c, w_bud, met)
        vc = interp_at_w(dc_c, w_bud, met)
        common = sorted(set(vt.keys()) & set(vc.keys()))
        at = np.array([vt[e] for e in common]); ac = np.array([vc[e] for e in common])
        diff = at - ac
        t_st = float(diff.mean() / (diff.std(ddof=1)/np.sqrt(len(diff)) + 1e-12))
        p_st = float(2.0 * t_dist.sf(abs(t_st), len(diff) - 1))
        slice_rows.append({'comparison': slbl, 'budget_W': w_bud, 'metric': met, 'N_matched': len(common),
                           'target_delta': float(at.mean()), 'ctrl_delta': float(ac.mean()),
                           'paired_diff': float(diff.mean()), 't': t_st, 'p': p_st})
sl_df = pd.DataFrame(slice_rows)
sl_df.to_csv(f'{OUT}/Rev5_Fig7_MatchedWeight_Budget_Slices.csv', index=False)
print('  Strict Matched-Weight Budget Slices (Seg_All & BrainAge_FC):')
for _, r in sl_df[sl_df['metric'].isin(['Seg_All', 'BrainAge_FC'])].iterrows():
    print(f"    {r['comparison']:38s} | {r['metric']:11s} (N={r['N_matched']:3d}): Tgt={r['target_delta']:+.4f} vs Ctrl={r['ctrl_delta']:+.4f} (Diff={r['paired_diff']:+.4f}, p={r['p']:.2e})")

# Empirical UKB N=36,521 aging slopes for Segregation & Metastability (Base controlled)
print('\n  Empirical UKB N=36,521 Aging Slopes (Base controlled, partial r & SD/decade):')
emp_ag_rows = []
for col, lbl in [('Emp_Seg_All','Emp Seg_All'), ('Emp_Seg_Assoc','Emp Seg_Assoc'), ('meta_emp','Emp Metastability'), ('meta_comp','Sim_Comp Metastability')]:
    if col not in df.columns: continue
    y = zcol(df[col])
    m = sm_api.OLS(y, X_cs_full).fit()
    # Also partial r
    Q_na, _ = np.linalg.qr(X_cs_full[:, [0] + list(range(2, X_cs_full.shape[1]))], mode='reduced')
    ra = df['AgeAttend_2_0'].to_numpy(float); ra = ra - Q_na @ (Q_na.T @ ra)
    ry = y - Q_na @ (Q_na.T @ y)
    pr = float(np.corrcoef(ra, ry)[0, 1])
    emp_ag_rows.append({'metric': lbl, 'partial_r_age': pr, 'beta_SD_per_dec': float(m.params[1]), 'p': float(m.pvalues[1])})
    print(f"    {lbl:24s}: partial r = {pr:+.4f}, beta = {m.params[1]:+.4f} SD/decade, p = {m.pvalues[1]:.2e}")
pd.DataFrame(emp_ag_rows).to_csv(f'{OUT}/Rev5_Empirical_UKB_Aging_Readouts.csv', index=False)

print('\nALL LOCAL REVIEW REVISIONS COMPLETE!')
