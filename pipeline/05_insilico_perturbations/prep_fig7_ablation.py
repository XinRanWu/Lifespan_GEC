#!/usr/bin/env python3
"""
Local Prep for Figure 7 (Individualized Virtual Ablation on Siyuan-1):
  1. Select N = 500 younger UKB Inst2 subjects (age 46-56, balanced 250F/250M, high r_comp QC).
  2. Train & save exact 36,521-subject Ridge FC Brain Age model (36 8x8 block FCs + 5 global FC metrics)
     so Siyuan-1 ablation script can score exact Delta BrainAge_FC (years) on every simulated FC!
"""
import os, numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
PIPE  = '/path/to/Lifespan_GEC/full_cohort_pipeline'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/fig7_outputs'
os.makedirs(OUT, exist_ok=True)

df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv')
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
df  = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0']], on='eid', how='inner')

# 1. Select N = 500 younger subjects (age <= 56, balanced 250F/250M, r_comp >= 0.55)
young = df[(df['AgeAttend_2_0'] <= 56.0) & (df['r_comp'] >= 0.55)].copy()
print(f'Eligible young subjects (age<=56, r_comp>=0.55): {len(young)} (F={(young["Sex_0_0"]==0).sum()}, M={(young["Sex_0_0"]==1).sum()})')
rng = np.random.default_rng(2026)
f_sel = young[young['Sex_0_0'] == 0].sample(n=250, random_state=2026)
m_sel = young[young['Sex_0_0'] == 1].sample(n=250, random_state=2026)
sel500 = pd.concat([f_sel, m_sel], ignore_index=True).sort_values('eid')
sel500[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'r_comp', 'r_coop']].to_csv(f'{OUT}/ablation_young500_eids.csv', index=False)
print(f"Selected N={len(sel500)}: age={sel500['AgeAttend_2_0'].mean():.2f}±{sel500['AgeAttend_2_0'].std():.2f} (range {sel500['AgeAttend_2_0'].min():.1f}-{sel500['AgeAttend_2_0'].max():.1f}), r_comp={sel500['r_comp'].mean():.3f}")

# 2. Train 36,521-subject Empirical FC Brain Age model on exact 8x8 block FCs + 5 global FC metrics
blk_fc_cols = [c for c in df.columns if c.startswith('blk_') and c.endswith('_fc')]
glob_fc_cols = ['global_fc_emp', 'Emp_Seg_All', 'Emp_Seg_Assoc', 'Emp_FC_Pos_Mean', 'Emp_FC_Neg_Mean']
fc_cols = blk_fc_cols + glob_fc_cols
print(f'Found {len(blk_fc_cols)} block FC cols: {blk_fc_cols[:6]} ...')

X = df[fc_cols].fillna(0.0).to_numpy(float)
y = df['AgeAttend_2_0'].to_numpy(float)

# 5-fold CV check
kf = KFold(n_splits=5, shuffle=True, random_state=42)
alphas = np.logspace(0, 5, 16)
pred_cv = np.empty(len(y))
for tr, te in kf.split(X):
    sc = StandardScaler().fit(X[tr])
    reg = RidgeCV(alphas=alphas).fit(sc.transform(X[tr]), y[tr])
    pred_cv[te] = reg.predict(sc.transform(X[te]))
r_cv = float(np.corrcoef(y, pred_cv)[0, 1])
mae_cv = float(np.mean(np.abs(pred_cv - y)))
print(f'36k Empirical FC Brain Age (p={len(fc_cols)}): 5-fold CV r = {r_cv:.4f}, MAE = {mae_cv:.3f} yr')

# Fit full model & save
sc_full = StandardScaler().fit(X)
reg_full = RidgeCV(alphas=alphas).fit(sc_full.transform(X), y)
np.savez(
    f'{OUT}/fc_brainage_model_36k.npz',
    fc_cols=np.array(fc_cols),
    mean=sc_full.mean_,
    scale=sc_full.scale_,
    coef=reg_full.coef_,
    intercept=float(reg_full.intercept_),
    cv_r=r_cv,
    cv_mae=mae_cv,
)
print(f'Saved {OUT}/fc_brainage_model_36k.npz')
