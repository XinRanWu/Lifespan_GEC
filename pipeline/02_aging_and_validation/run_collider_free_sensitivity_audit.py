#!/usr/bin/env python3
"""
Collider-Free Covariate Sensitivity Audit (P0 Review Revision).
Compares the manuscript's primary C_base (including BMI, eTIV, sc_max, r_comp)
against a strict collider-free C_clean (excluding BMI, eTIV, sc_max, r_comp;
matching prep_ukb_gec_gwas.py cov_primary_cols: Sex, Site, motion, tSNR, dMRI QC)
across:
  1. Fig 3 Cross-sectional aging (N = 36,521) + Age x Sign (Comp - Coop)
  2. Fig 4b Global Cognition (g) across core GEC & FPN-DMN FC
  3. Fig 5c Non-circular brain structure (Total GM, Cortical Thickness, Log WMH, WM FA, WM MD)
  4. Fig 6d Top UKB Standard PRS (AD, BIP, SCZ, HbA1c, Stroke, LDL)

Saves: full_cohort_data/review_revisions/TableS_ColliderFree_Sensitivity.csv
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
import statsmodels.api as sm

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
SMRI  = '/path/to/UKBiobank/sMRI'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/review_revisions'
os.makedirs(OUT, exist_ok=True)

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

def partial_r(y, x, C):
    m = np.isfinite(y) & np.isfinite(x) & np.all(np.isfinite(C), axis=1)
    n = int(m.sum())
    if n < 500:
        return np.nan, np.nan, n
    yy, xx, CC = y[m], x[m], C[m]
    std_c = np.std(CC, axis=0)
    keep_c = np.arange(CC.shape[1])[(std_c > 1e-10) | (np.arange(CC.shape[1]) == 0)]
    CC = CC[:, keep_c]
    Q, _ = np.linalg.qr(CC, mode='reduced')
    ry = yy - Q @ (Q.T @ yy)
    rx = xx - Q @ (Q.T @ xx)
    r = float(np.corrcoef(rx, ry)[0, 1])
    dof = n - CC.shape[1] - 1
    p = float(2.0 * t_dist.sf(abs(r * np.sqrt(dof / max(1.0 - r * r, 1e-12))), dof))
    return r, p, n

def main():
    gec_cols = [
        'eid', 'Cortex_Comp_W', 'Coop_Control_W', 'CoopModel_W',
        'Comp_Coop_Balance', 'Inter_vs_Intra_Comp', 'Comp_Asymmetry',
        'blk_FPN_DMN_comp_w', 'blk_DAN_DMN_comp_w', 'blk_FPN_DMN_fc',
        'sc_max', 'r_comp'
    ]
    df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv', usecols=gec_cols)
    cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv', usecols=[
        'eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
        'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0'
    ])
    df = df2.merge(cov, on='eid', how='inner')
    for c in ['BMI', 't1_vol_eTIV_2_0']:
        df[c] = df[c].fillna(df[c].median())

    site_mat = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)
    age = df['AgeAttend_2_0'].to_numpy(float)

    # Covariate designs WITHOUT Age (for Fig 3 aging)
    clean_noage = ['Sex_0_0', 'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0']
    full_noage  = clean_noage + ['BMI', 't1_vol_eTIV_2_0', 'sc_max', 'r_comp']
    C_clean_noage = np.column_stack([np.ones(len(df))] + [zcol(df[c]) for c in clean_noage] + [site_mat])
    C_full_noage  = np.column_stack([np.ones(len(df))] + [zcol(df[c]) for c in full_noage]  + [site_mat])

    # Covariate designs WITH Age (for Fig 4/5/6)
    C_clean_age = np.column_stack([C_clean_noage, zcol(age)])
    C_full_age  = np.column_stack([C_full_noage,  zcol(age)])

    rows = []

    # --- 1. Fig 3 Cross-sectional Aging ---
    print('=== [1] Fig 3 Cross-Sectional Aging: Full C_base vs Collider-Free C_clean ===')
    aging_traits = [
        ('Cortex_Comp_W', 'Cortex Comp |W-|'),
        ('Coop_Control_W', 'Cortex W+ (Comp model)'),
        ('CoopModel_W', 'Coop-only W+'),
        ('Comp_Coop_Balance', 'Comp/Coop Balance'),
        ('Inter_vs_Intra_Comp', 'Inter/Intra Comp'),
        ('blk_FPN_DMN_comp_w', 'FPN-DMN |W-|'),
        ('blk_DAN_DMN_comp_w', 'DAN-DMN |W-|'),
    ]
    for col, lbl in aging_traits:
        y = df[col].to_numpy(float)
        r_f, p_f, n_f = partial_r(y, age, C_full_noage)
        r_c, p_c, n_c = partial_r(y, age, C_clean_noage)
        # Also standardized beta (SD/decade)
        yz = y / np.std(y)
        b_f = float(sm.OLS(yz, np.column_stack([C_full_noage, age / 10.0])).fit().params[-1])
        b_c = float(sm.OLS(yz, np.column_stack([C_clean_noage, age / 10.0])).fit().params[-1])
        rows.append(dict(
            domain='Fig3_Aging', predictor='Age', outcome=lbl, N=n_c,
            r_full=r_f, p_full=p_f, beta_full_sd_dec=b_f,
            r_collider_free=r_c, p_collider_free=p_c, beta_clean_sd_dec=b_c,
            delta_r=r_c - r_f
        ))
        print(f"  {lbl:24s}: Full r={r_f:+.4f} ({b_f:+.3f} SD/dec) | Clean r={r_c:+.4f} ({b_c:+.3f} SD/dec)")

    # Formal Age x Sign (Z_Comp - Z_Coop)
    diff_sign = zcol(df['Cortex_Comp_W']) - zcol(df['Coop_Control_W'])
    m_f = sm.OLS(diff_sign, np.column_stack([C_full_noage, age / 10.0])).fit()
    m_c = sm.OLS(diff_sign, np.column_stack([C_clean_noage, age / 10.0])).fit()
    rows.append(dict(
        domain='Fig3_Aging', predictor='Age', outcome='Age x Sign (Comp - Coop)', N=len(df),
        r_full=np.nan, p_full=float(m_f.pvalues[-1]), beta_full_sd_dec=float(m_f.params[-1]),
        r_collider_free=np.nan, p_collider_free=float(m_c.pvalues[-1]), beta_clean_sd_dec=float(m_c.params[-1]),
        delta_r=np.nan
    ))
    print(f"  {'Age x Sign (Comp-Coop)':24s}: Full beta={m_f.params[-1]:+.4f} (p={m_f.pvalues[-1]:.2e}) | Clean beta={m_c.params[-1]:+.4f} (p={m_c.pvalues[-1]:.2e})")

    # --- 2. Fig 4b Global Cognition (g) ---
    print('\n=== [2] Fig 4b Global Cognition (g): Full C_base vs Collider-Free C_clean ===')
    cog = pd.read_csv(f'{TBL}/UKB_CognitiveScores.txt').rename(columns={'xeid': 'eid'})
    cog_defs = [
        ('x20016_2_0', +1.0, False), ('x23324_2_0', +1.0, False), ('x6373_2_0', +1.0, False),
        ('x21004_2_0', +1.0, False), ('x6348_2_0',  -1.0, True),  ('x20023_2_0', -1.0, True),
        ('x20197_2_0', +1.0, False), ('x4282_2_0',  +1.0, False), ('x20018_2_0', +1.0, False),
    ]
    cm = df[['eid']].merge(cog[['eid'] + [c[0] for c in cog_defs]], on='eid', how='left')
    zcols = []
    for col, sgn, do_log in cog_defs:
        v = pd.to_numeric(cm[col], errors='coerce').to_numpy(float)
        v[v < 0] = np.nan
        if col == 'x20018_2_0': v = np.where(np.isfinite(v), (v == 1).astype(float), np.nan)
        elif do_log: v = np.where(v > 0, np.log(v), np.nan)
        v = sgn * v
        zcols.append((v - np.nanmean(v)) / (np.nanstd(v) + 1e-12))
    Z = np.column_stack(zcols)
    g_cog = np.where(np.isfinite(Z).sum(axis=1) >= 4, np.nanmean(Z, axis=1), np.nan)
    for col, lbl in [('Cortex_Comp_W', 'Cortex |W-|'), ('Coop_Control_W', 'Cortex W+'),
                     ('Inter_vs_Intra_Comp', 'Inter/Intra'), ('blk_FPN_DMN_comp_w', 'FPN-DMN |W-|'),
                     ('blk_FPN_DMN_fc', 'FPN-DMN FC')]:
        r_f, p_f, n_f = partial_r(g_cog, df[col].to_numpy(float), C_full_age)
        r_c, p_c, n_c = partial_r(g_cog, df[col].to_numpy(float), C_clean_age)
        rows.append(dict(
            domain='Fig4_Cognition', predictor=lbl, outcome='Global Cognition (g)', N=n_c,
            r_full=r_f, p_full=p_f, beta_full_sd_dec=np.nan,
            r_collider_free=r_c, p_collider_free=p_c, beta_clean_sd_dec=np.nan,
            delta_r=r_c - r_f
        ))
        print(f"  {lbl:18s} vs g: Full r={r_f:+.4f} (p={p_f:.2e}) | Clean r={r_c:+.4f} (p={p_c:.2e})")

    # --- 3. Fig 5c Non-circular Brain Structure ---
    print('\n=== [3] Fig 5c Non-Circular Structure vs Cortex |W-|: Full vs Clean ===')
    aseg = pd.read_csv(f'{SMRI}/UKB_FSASEG_2_0_volume.csv', usecols=['eid', 'Vol_M_TG_2_0'])
    with open(f'{TBL}/UKB_BrainImagingVars.csv') as f:
        bi_hdr = [c.strip().strip('"') for c in f.readline().strip().split(',')]
    fa_cols = [c for c in bi_hdr if c.startswith('FA_') and c.endswith('_2_0')]
    md_cols = [c for c in bi_hdr if c.startswith('MD_') and c.endswith('_2_0')]
    bi = pd.read_csv(f'{TBL}/UKB_BrainImagingVars.csv', usecols=['eid', 'WMHyperInt_WB_Total_2_0'] + fa_cols + md_cols)
    gt = pd.read_csv(f'{SMRI}/UKB_Glasser360_thickness_2_0.txt', sep=r'\s+', skiprows=1, header=None)
    gt_m = pd.DataFrame({'eid': pd.to_numeric(gt.iloc[:, 0], errors='coerce').astype('Int64'),
                         'Mean_Cortical_Thick': gt.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').mean(axis=1)})
    sm_df = df[['eid']].merge(aseg, on='eid', how='left').merge(bi, on='eid', how='left').merge(gt_m, on='eid', how='left')
    sm_df['Log_WMH'] = np.log1p(np.maximum(sm_df['WMHyperInt_WB_Total_2_0'], 0))
    sm_df['Global_WM_FA'] = sm_df[fa_cols].apply(pd.to_numeric, errors='coerce').mean(axis=1)
    sm_df['Global_WM_MD'] = sm_df[md_cols].apply(pd.to_numeric, errors='coerce').mean(axis=1)
    for scol, slbl in [('Vol_M_TG_2_0', 'Total GM Vol'), ('Mean_Cortical_Thick', 'Mean Cortical Thick'),
                       ('Log_WMH', 'Log WMH'), ('Global_WM_FA', 'Global WM FA'), ('Global_WM_MD', 'Global WM MD')]:
        r_f, p_f, n_f = partial_r(sm_df[scol].to_numpy(float), df['Cortex_Comp_W'].to_numpy(float), C_full_age)
        r_c, p_c, n_c = partial_r(sm_df[scol].to_numpy(float), df['Cortex_Comp_W'].to_numpy(float), C_clean_age)
        rows.append(dict(
            domain='Fig5_Structure', predictor='Cortex |W-|', outcome=slbl, N=n_c,
            r_full=r_f, p_full=p_f, beta_full_sd_dec=np.nan,
            r_collider_free=r_c, p_collider_free=p_c, beta_clean_sd_dec=np.nan,
            delta_r=r_c - r_f
        ))
        print(f"  {slbl:20s}: Full r={r_f:+.4f} (p={p_f:.2e}) | Clean r={r_c:+.4f} (p={p_c:.2e})")

    # --- 4. Fig 6d Top PRS (adding PC1-10 + Array to both models) ---
    print('\n=== [4] Fig 6d Top PRS vs Cortex |W-| & FPN-DMN |W-|: Full vs Clean ===')
    prs_cols = {'p26206': 'AD PRS', 'p26214': 'BIP PRS', 'p26275': 'SCZ PRS',
                'p26238': 'HbA1c PRS', 'p26248': 'Stroke PRS', 'p26250': 'LDL PRS'}
    gpc = pd.read_csv(f'{TBL}/UKB_GenePC.csv', usecols=['userId'] + [f'PC{i}_0_{i}' for i in range(1, 11)]).rename(columns={'userId': 'eid'})
    gbt = pd.read_csv(f'{TBL}/UKB_Genotyping_Batch.csv')
    prs = pd.read_csv(f'{TBL}/UKB_PRS.tsv', sep='\t', usecols=['eid'] + list(prs_cols.keys()))
    pm = df[['eid']].merge(gpc, on='eid', how='left').merge(gbt, on='eid', how='left').merge(prs, on='eid', how='left')
    pc_cols = [f'PC{i}_0_{i}' for i in range(1, 11)]
    for c in pc_cols:
        pm[c] = pm[c].fillna(pm[c].median())
    gb_num = pd.to_numeric(pm['gene_batch'], errors='coerce')
    arr_ind = np.where(np.isfinite(gb_num), (gb_num > 0).astype(float), np.nan)
    C_gen = np.column_stack([zcol(pm[c]) for c in pc_cols] + [arr_ind])
    C_full_prs  = np.column_stack([C_full_age,  C_gen])
    C_clean_prs = np.column_stack([C_clean_age, C_gen])

    for pcol, plbl in prs_cols.items():
        yv = pd.to_numeric(pm[pcol], errors='coerce').to_numpy(float)
        for tcol, tlbl in [('Cortex_Comp_W', 'Cortex |W-|'), ('blk_FPN_DMN_comp_w', 'FPN-DMN |W-|')]:
            r_f, p_f, n_f = partial_r(yv, df[tcol].to_numpy(float), C_full_prs)
            r_c, p_c, n_c = partial_r(yv, df[tcol].to_numpy(float), C_clean_prs)
            rows.append(dict(
                domain='Fig6_PRS', predictor=tlbl, outcome=plbl, N=n_c,
                r_full=r_f, p_full=p_f, beta_full_sd_dec=np.nan,
                r_collider_free=r_c, p_collider_free=p_c, beta_clean_sd_dec=np.nan,
                delta_r=r_c - r_f
            ))
            print(f"  {tlbl:12s} x {plbl:10s}: Full r={r_f:+.4f} (p={p_f:.2e}) | Clean r={r_c:+.4f} (p={p_c:.2e})")

    out_df = pd.DataFrame(rows)
    out_fp = f'{OUT}/TableS_ColliderFree_Sensitivity.csv'
    out_df.to_csv(out_fp, index=False)
    print(f'\nSaved collider-free sensitivity audit ({len(out_df)} rows) to {out_fp}')

if __name__ == '__main__':
    main()
