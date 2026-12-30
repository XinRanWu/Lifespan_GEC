#!/usr/bin/env python3
"""Reproduce Rev1 cross-sectional coefficients and their 95% CIs."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'full_cohort_data'
OUT = DATA / 'review_revisions'
existing = pd.read_csv(OUT / 'Rev1_ExactDate_Longitudinal_Audit.csv')
traits = existing['col'].tolist()
base_covariates = ['Sex_0_0', 'BMI', 't1_vol_eTIV_2_0', 'fmri_all_mean_2_0',
                   'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']
features = pd.read_csv(DATA / 'step1_extracted/ukb_gec_features_inst2.csv',
                       usecols=['eid', 'sc_max', 'r_comp'] + traits)
cov = pd.read_csv(DATA / 'ukb_master_covariates_inst2.csv',
                  usecols=['eid', 'AgeAttend_2_0', 'Centre_2_0'] + base_covariates[:-2])
df = features.merge(cov, on='eid', validate='one_to_one')
for column in ['BMI', 't1_vol_eTIV_2_0']:
    df[column] = df[column].fillna(df[column].median())

def zcol(x):
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)

site = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True, dtype=float)
X = np.column_stack([np.ones(len(df)), df['AgeAttend_2_0'].to_numpy(float)/10] +
                    [zcol(df[c].to_numpy(float)) for c in base_covariates] + [site.to_numpy()])
if not np.isfinite(X).all() or np.linalg.matrix_rank(X) != X.shape[1]:
    raise ValueError('Invalid or rank-deficient cross-sectional model')
rows = []
for _, old in existing.iterrows():
    trait = old['col']
    y = df[trait].to_numpy(float)
    fit = sm.OLS(y / df[trait].std(), X, missing='raise').fit()
    beta, se = float(fit.params[1]), float(fit.bse[1])
    if not np.isclose(beta, old['cs_full_SD_per_dec'], atol=1e-9, rtol=1e-7):
        raise ValueError(f'Coefficient mismatch for {trait}: {beta} vs {old["cs_full_SD_per_dec"]}')
    ci = fit.conf_int(alpha=.05)[1]
    rows.append({'trait': trait, 'n': len(df), 'beta': beta, 'se': se,
                 'ci_low': float(ci[0]), 'ci_high': float(ci[1]), 'p': float(fit.pvalues[1])})
result = pd.DataFrame(rows)
result.to_csv(OUT / 'Rev12_CrossSectional_CI.csv', index=False)
print(result.to_string(index=False))
