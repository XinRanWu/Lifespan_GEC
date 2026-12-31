#!/usr/bin/env python3
"""
Reproducible Cognition Dependent-Correlation Comparison (Steiger's Z-test).
Matches TableS6b_Cognition_BPadj exactly:
  Covariates: C_base (Age, Sex, Site dummies, BMI, eTIV, motion, tSNR, dMRI_out, sc_max, r_comp) + SBP + DBP.
  Sample: N = 25,893 complete cases across global cognition composite (g) and all compared predictors.
Outputs:
  full_cohort_data/fig4_outputs/TableS6c_Cognition_Steiger.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, norm
from statsmodels.stats.multitest import multipletests

DATA = './full_cohort_data'
STEP1 = f'{DATA}/step1_extracted'
TBL = './ukb_tables/table'
OUT = f'{DATA}/fig4_outputs/TableS6c_Cognition_Steiger.csv'

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

def steiger_z_test(x1, x2, y, covar_rank):
    """Two-sided Steiger's Z-test (1980) for dependent correlations r(x1,y) vs r(x2,y) sharing y."""
    n = len(y)
    df_eff = n - covar_rank
    r13 = float(pearsonr(x1, y)[0])
    r23 = float(pearsonr(x2, y)[0])
    r12 = float(pearsonr(x1, x2)[0])
    rm2 = 0.5 * (r13**2 + r23**2)
    f = min((1.0 - r12) / (2.0 * (1.0 - rm2)), 1.0)
    h = (1.0 - f * rm2) / (1.0 - rm2)
    z1, z2 = np.arctanh(r13), np.arctanh(r23)
    Z = float((z1 - z2) * np.sqrt((df_eff - 3) / (2.0 * (1.0 - r12) * h)))
    p = float(2.0 * norm.sf(abs(Z)))
    # Zou (2007) asymptotic 95% CI for r13 - r23
    se1 = (1.0 - r13**2) / np.sqrt(df_eff)
    se2 = (1.0 - r23**2) / np.sqrt(df_eff)
    cov12 = ((r12 - 0.5 * r13 * r23) * (1.0 - r13**2 - r23**2 - r12**2) + r12**3) / df_eff
    se_diff = float(np.sqrt(max(se1**2 + se2**2 - 2.0 * cov12, 1e-15)))
    dr = r13 - r23
    return {
        'N': int(n), 'covar_rank': int(covar_rank), 'df_eff': int(df_eff),
        'r13': r13, 'r23': r23, 'r12': r12,
        'delta_r': dr, 'ci95_lo': dr - 1.96 * se_diff, 'ci95_hi': dr + 1.96 * se_diff,
        'steiger_Z': Z, 'p_two_sided': p,
    }

def main():
    df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv',
                      usecols=['eid', 'Cortex_Comp_W', 'Coop_Control_W', 'Inter_vs_Intra_Comp',
                               'blk_FPN_DMN_comp_w', 'blk_FPN_DMN_fc', 'Emp_Seg_All', 'r_comp', 'sc_max'])
    cov2 = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv',
                       usecols=['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                                'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0'])
    bp2 = pd.read_csv(f'{TBL}/UKB_BP_2_0.csv', sep='\t')
    cog = pd.read_csv(f'{TBL}/UKB_CognitiveScores.txt').rename(columns={'xeid': 'eid'})

    df = df2.merge(cov2, on='eid').merge(bp2, on='eid', how='left')
    for c in ['BMI', 't1_vol_eTIV_2_0', 'Systolic_BP_corrected', 'Diastolic_BP_corrected']:
        df[c] = df[c].fillna(df[c].median())

    cog_defs = [
        ('x20016_2_0', +1, False), ('x23324_2_0', +1, False), ('x6373_2_0', +1, False),
        ('x21004_2_0', +1, False), ('x6348_2_0', -1, True),   ('x20023_2_0', -1, True),
        ('x20197_2_0', +1, False), ('x4282_2_0', +1, False),  ('x20018_2_0', +1, False),
    ]
    cm = df[['eid']].merge(cog[['eid'] + [c[0] for c in cog_defs]], on='eid', how='left')
    zc_list = []
    for col, sgn, dolog in cog_defs:
        v = pd.to_numeric(cm[col], errors='coerce').to_numpy(float)
        v[v < 0] = np.nan
        if col == 'x20018_2_0':
            v = np.where(np.isfinite(v), (v == 1).astype(float), np.nan)
        elif dolog:
            v = np.where(v > 0, np.log(np.where(v > 0, v, np.nan)), np.nan)
        v = sgn * v
        zc_list.append((v - np.nanmean(v)) / (np.nanstd(v) + 1e-12))
    Z_cog = np.column_stack(zc_list)
    g_comp = np.where(np.isfinite(Z_cog).sum(axis=1) >= 4, np.nanmean(Z_cog, axis=1), np.nan)

    site_mat = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)
    cov_cols = ['AgeAttend_2_0', 'Sex_0_0', 'BMI', 't1_vol_eTIV_2_0',
                'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0',
                'sc_max', 'r_comp', 'Systolic_BP_corrected', 'Diastolic_BP_corrected']
    C = np.column_stack([np.ones(len(df))] + [zcol(df[c]) for c in cov_cols] + [site_mat])
    ok = (np.isfinite(g_comp) & np.isfinite(df['blk_FPN_DMN_comp_w'])
          & np.isfinite(df['blk_FPN_DMN_fc']) & np.isfinite(df['Emp_Seg_All']))
    C_ok = C[ok]
    covar_rank = int(np.linalg.matrix_rank(C_ok))
    Q, _ = np.linalg.qr(C_ok, mode='reduced')
    def res(v):
        v = np.asarray(v, float)[ok]
        return v - Q @ (Q.T @ v)

    yg = res(g_comp)
    contrasts = [
        ('blk_FPN_DMN_comp_w', 'blk_FPN_DMN_fc', 'FPN-DMN |W-| vs same-block FPN-DMN FC'),
        ('blk_FPN_DMN_comp_w', 'Emp_Seg_All',    'FPN-DMN |W-| vs whole-cortex Emp_Seg_All'),
        ('Inter_vs_Intra_Comp', 'Emp_Seg_All',   'Inter/Intra vs whole-cortex Emp_Seg_All'),
        ('Cortex_Comp_W',      'Coop_Control_W', 'Cortex |W-| vs Cortex W+ (sign contrast)'),
    ]
    rows = []
    for m1, m2, lbl in contrasts:
        st = steiger_z_test(res(df[m1]), res(df[m2]), yg, covar_rank)
        rows.append({'comparison': lbl, 'metric_1': m1, 'metric_2': m2, **st})
    out_df = pd.DataFrame(rows)
    out_df['q_fdr_4'] = multipletests(out_df['p_two_sided'], method='fdr_bh')[1]
    out_df.to_csv(OUT, index=False)
    print(out_df[['comparison', 'N', 'covar_rank', 'df_eff', 'r13', 'r23', 'r12', 'delta_r', 'steiger_Z', 'p_two_sided', 'q_fdr_4']].to_string(index=False))

if __name__ == '__main__':
    main()
