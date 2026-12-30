#!/usr/bin/env python3
"""
Generate Production-Ready UKB GEC GWAS Input Package (REGENIE & PLINK2 / fastGWA):
  - Phenotypes (raw & rank-based inverse normal transformed [INT]): 9 core GEC + benchmark traits
  - Covariates (Primary collider-free GWAS covars + Sensitivity imaging/anthropometric covars)
  - Keep files (All QC Inst-2, European All, Unrelated All, European Unrelated)
  - Trait & sample QC summary CSV
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm, skew

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/gwas_prep'
os.makedirs(OUT, exist_ok=True)

TRAITS = [
    'Cortex_Comp_W',
    'blk_FPN_DMN_comp_w',
    'Inter_vs_Intra_Comp',
    'Comp_Coop_Balance',
    'Comp_Asymmetry',
    'Coop_Control_W',
    'CoopModel_W',
    'blk_DAN_DMN_comp_w',
    'Emp_Seg_All',
]

def rank_int(x):
    """Blom rank-based inverse normal transformation (standard in UKB imaging GWAS)."""
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    ok = np.isfinite(x)
    n = ok.sum()
    if n > 0:
        r = rankdata(x[ok])
        out[ok] = norm.ppf((r - 0.375) / (n + 0.25))
    return out

df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv', usecols=['eid', 'sc_max', 'r_comp'] + TRAITS)
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
gpc = pd.read_csv(f'{TBL}/UKB_GenePC.csv', usecols=['userId'] + [f'PC{i}_0_{i}' for i in range(1, 21)]).rename(columns={'userId': 'eid'})
gb  = pd.read_csv(f'{TBL}/UKB_Genotyping_Batch.csv')
kin = pd.read_csv(f'{TBL}/UKB_Kinship.csv')
bas = pd.read_csv(f'{TBL}/UKB_Basic.csv', sep=';', usecols=['eid', 'Race_1'])

m = (df2.merge(cov[['eid','AgeAttend_2_0','Sex_0_0','BMI','Centre_2_0',
                    'fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','t1_vol_eTIV_2_0']], on='eid')
        .merge(gpc, on='eid', how='left')
        .merge(gb, on='eid', how='left')
        .merge(kin, on='eid', how='left')
        .merge(bas, on='eid', how='left'))

# Require valid genetic PCs (PC1..PC20), genotyping batch, Age, Sex, Centre
pc_cols = [f'PC{i}_0_{i}' for i in range(1, 21)]
req = ['AgeAttend_2_0', 'Sex_0_0', 'Centre_2_0', 'gene_batch'] + pc_cols
m_qc = m.dropna(subset=req).copy().sort_values('eid').reset_index(drop=True)
m_qc['FID'] = m_qc['eid'].astype(int)
m_qc['IID'] = m_qc['eid'].astype(int)

# Rename PC columns cleanly to PC1..PC20
pc_clean = {f'PC{i}_0_{i}': f'PC{i}' for i in range(1, 21)}
m_qc = m_qc.rename(columns=pc_clean)
pc_names = [f'PC{i}' for i in range(1, 21)]

# Construct standard GWAS covariates
age_c = m_qc['AgeAttend_2_0'].to_numpy(float) - m_qc['AgeAttend_2_0'].mean()
sex_v = m_qc['Sex_0_0'].to_numpy(float)
m_qc['Age'] = m_qc['AgeAttend_2_0']
m_qc['Age2'] = age_c ** 2
m_qc['Sex'] = sex_v.astype(int)
m_qc['Age_x_Sex'] = age_c * sex_v
m_qc['Genotyping_Array'] = (m_qc['gene_batch'] > 0).astype(int)  # 1 = UKB Axiom, 0 = UK BiLEVE
site_d = pd.get_dummies(m_qc['Centre_2_0'].astype(int), prefix='Site', drop_first=True).astype(int)
for c in site_d.columns:
    m_qc[c] = site_d[c].values
site_cols = list(site_d.columns)

# Median-impute minor missingness in imaging/anthropometric covariates ONLY for covariate completeness
for c in ['fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0', 'BMI']:
    m_qc[c] = m_qc[c].fillna(m_qc[c].median())

# 1. Write Phenotype files (Raw & INT)
pheno_raw = m_qc[['FID', 'IID'] + TRAITS].copy()
pheno_raw.to_csv(f'{OUT}/ukb_gec_gwas_pheno_raw.txt', sep='\t', index=False, na_rep='NA', float_format='%.8g')

pheno_int = m_qc[['FID', 'IID']].copy()
summary_rows = []
for tr in TRAITS:
    raw_v = m_qc[tr].to_numpy(float)
    int_v = rank_int(raw_v)
    pheno_int[tr] = int_v
    ok = np.isfinite(raw_v)
    summary_rows.append({
        'trait': tr, 'N_valid': int(ok.sum()),
        'raw_mean': float(np.mean(raw_v[ok])), 'raw_sd': float(np.std(raw_v[ok])),
        'raw_skew': float(skew(raw_v[ok])),
        'int_mean': float(np.nanmean(int_v)), 'int_sd': float(np.nanstd(int_v)),
        'int_skew': float(skew(int_v[ok])),
    })
pheno_int.to_csv(f'{OUT}/ukb_gec_gwas_pheno_int.txt', sep='\t', index=False, na_rep='NA', float_format='%.8g')

# 2. Write Covariate files (Primary collider-free & Sensitivity full)
cov_primary_cols = ['FID', 'IID', 'Age', 'Age2', 'Sex', 'Age_x_Sex', 'Genotyping_Array'] + site_cols + \
                   ['fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0'] + pc_names
cov_sens_cols    = cov_primary_cols + ['t1_vol_eTIV_2_0', 'BMI', 'sc_max', 'r_comp']

m_qc[cov_primary_cols].to_csv(f'{OUT}/ukb_gec_gwas_covar_primary.txt', sep='\t', index=False, na_rep='NA', float_format='%.8g')
m_qc[cov_sens_cols].to_csv(f'{OUT}/ukb_gec_gwas_covar_sensitivity.txt', sep='\t', index=False, na_rep='NA', float_format='%.8g')

# 3. Write Keep files (FID IID, no header, space-delimited for PLINK2 / REGENIE / fastGWA)
keep_defs = {
    'keep_all_inst2_qc.txt':     m_qc,
    'keep_eur_all.txt':          m_qc[m_qc['Race_1'] == 1.0],
    'keep_unrelated_all.txt':    m_qc[m_qc['Kinship_status'] == 0.0],
    'keep_eur_unrelated.txt':    m_qc[(m_qc['Race_1'] == 1.0) & (m_qc['Kinship_status'] == 0.0)],
}
keep_counts = {}
for fn, sub in keep_defs.items():
    sub[['FID', 'IID']].to_csv(f'{OUT}/{fn}', sep=' ', index=False, header=False)
    keep_counts[fn] = len(sub)

pd.DataFrame(summary_rows).to_csv(f'{OUT}/gwas_sample_trait_summary.csv', index=False)
print('=== UKB GEC GWAS Prep Complete ===')
print('Keep file sample counts:')
for k, v in keep_counts.items():
    print(f'  {k:28s}: N = {v:,}')
print('\nTrait summary:')
print(pd.DataFrame(summary_rows)[['trait','N_valid','raw_mean','raw_sd','raw_skew','int_skew']].to_string(index=False))
