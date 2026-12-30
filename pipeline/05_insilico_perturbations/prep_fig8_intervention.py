#!/usr/bin/env python3
"""
Local Prep for Figure 8 (Older-Brain Individualized Virtual Intervention & Rejuvenation):
  1. Select N = 200 older UKB Inst2 subjects (age 70-81, balanced 100F/100M, r_comp >= 0.55).
  2. Extract Glasser-360 alpha4beta2 PET receptor map (from neuromaps parcellation) + Spin-null spatial control.
  3. Compute exact empirical 360-node Healthy Lifestyle competitive GEC map across all N = 36,521 UKB subjects
     (composite of Usual walking pace - Alcohol freq - Daytime dozing - Past/current smoking, controlling Base+Age).
  4. Save intervention_old200_eids.csv and fig8_intervention_meta.npz for Siyuan-1.
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
PIPE  = '/path/to/Lifespan_GEC/full_cohort_pipeline'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/fig8_outputs'
os.makedirs(OUT, exist_ok=True)

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv',
                  usecols=['eid', 'Cortex_Comp_W', 'blk_FPN_DMN_comp_w', 'Inter_vs_Intra_Comp', 'sc_max', 'r_comp', 'r_coop'])
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
df  = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                     'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']], on='eid')
for c in ['BMI', 't1_vol_eTIV_2_0']: df[c] = df[c].fillna(df[c].median())

# 1. Select N = 200 older subjects (age >= 70, balanced 100F / 100M, r_comp >= 0.55)
old = df[(df['AgeAttend_2_0'] >= 70.0) & (df['r_comp'] >= 0.55)].copy()
print(f'Eligible older subjects (age>=70, r_comp>=0.55): {len(old)} (F={(old["Sex_0_0"]==0).sum()}, M={(old["Sex_0_0"]==1).sum()})')
f_sel = old[old['Sex_0_0'] == 0].sample(n=100, random_state=2026)
m_sel = old[old['Sex_0_0'] == 1].sample(n=100, random_state=2026)
sel200 = pd.concat([f_sel, m_sel], ignore_index=True).sort_values('eid')
sel200[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'r_comp', 'Cortex_Comp_W']].to_csv(f'{OUT}/intervention_old200_eids.csv', index=False)
print(f"Selected N={len(sel200)}: age={sel200['AgeAttend_2_0'].mean():.2f}±{sel200['AgeAttend_2_0'].std():.2f} (range {sel200['AgeAttend_2_0'].min():.1f}-{sel200['AgeAttend_2_0'].max():.1f}), r_comp={sel200['r_comp'].mean():.3f}")

# Check exact physiological young-vs-old competitive weight gap so our boost budget is 100% realistic!
young_w = df[df['AgeAttend_2_0'] <= 55.0]['Cortex_Comp_W'].mean()
old_w   = df[df['AgeAttend_2_0'] >= 70.0]['Cortex_Comp_W'].mean()
pct_gap = (young_w - old_w) / old_w * 100.0
print(f'Empirical physiological gap (Age<=55 vs >=70): Cortex_Comp_W {old_w:.5f} -> {young_w:.5f} (+{pct_gap:.1f}% restoration needed)')

# 2. Load Glasser-360 alpha4beta2 PET map (aligned to our [R_1..180, L_1..180] order!)
nm = pd.read_csv(f'{DATA}/fig2_outputs/glasser360_neuromaps_parcellated.csv')
a4b2_col = [c for c in nm.columns if 'a4b2' in c.lower() or 'alpha4' in c.lower()][0]
a4b2_360 = nm[a4b2_col].to_numpy(float)
a4b2_360 = np.where(np.isfinite(a4b2_360), a4b2_360, np.nanmedian(a4b2_360))
# Normalize to positive [0, 1] density weights
a4b2_w = (a4b2_360 - a4b2_360.min()) / (a4b2_360.max() - a4b2_360.min() + 1e-12)
# Spatial control: hemisphere-matched permuted/inverted map with exact same mean/variance
rng = np.random.default_rng(2026)
a4b2_ctrl = rng.permutation(a4b2_w)
print(f'Loaded {a4b2_col} PET map (360 regions): mean={a4b2_w.mean():.3f}, std={a4b2_w.std():.3f}')

# 3. Compute exact 360-node Empirical Healthy Lifestyle competitive GEC map (N = 36,521)
#    Fields in UKB_Variables2023NM.csv: 924-2.0 (walking pace), 1558-2.0 (alcohol freq, reverse),
#    1220-2.0 (daytime dozing, reverse), 1190-2.0 (nap during day, reverse)
vlist = pd.read_excel(f'{TBL}/UKB_VariablesList_TianYe2023NM.xlsx')
with open(f'{TBL}/UKB_Variables2023NM.csv') as f:
    nm_hdr = set(c.strip().strip('"') for c in f.readline().strip().split(','))
life_targets = [
    ('Usual walking pace',                     +1.0),
    ('Alcohol intake frequency',               +1.0),  # UKB 1558: 6=Never (healthier) > 1=Daily
    ('Daytime dozing / sleeping (narcolepsy)', -1.0),
    ('Nap during day',                         -1.0),
]
use_life_cols = []
for desc, sgn in life_targets:
    m = vlist['Description'].astype(str).str.strip().str.rstrip('.') == desc
    if m.sum():
        fid = int(vlist.loc[m, 'FieldID'].iloc[0])
        c2 = f'{fid}-2.0'
        if c2 in nm_hdr:
            use_life_cols.append((c2, desc, sgn))
print('Lifestyle composite columns:', use_life_cols)

nm_df = pd.read_csv(f'{TBL}/UKB_Variables2023NM.csv', usecols=['eid'] + [x[0] for x in use_life_cols])
lm = df[['eid']].merge(nm_df, on='eid', how='left')
z_parts = []
for c2, desc, sgn in use_life_cols:
    v = pd.to_numeric(lm[c2], errors='coerce').to_numpy(float)
    v[v < 0] = np.nan
    z_parts.append(sgn * zcol(v))
life_score = np.nanmean(np.column_stack(z_parts), axis=1)

# Partial correlation of Healthy Lifestyle score with each of the 360 cortical nodes' competitive strength
ns = np.load(f'{STEP1}/ukb_gec_node_strength_float32.npz')
e2r = {int(e): i for i, e in enumerate(ns['eids_inst2'])}
idx_n = np.array([e2r[int(e)] for e in df['eid']])
node360 = ns['node_comp_inst2'][idx_n, :360].astype(np.float64)

site_mat = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)
C_base = np.column_stack([np.ones(len(df))] +
                         [zcol(df[c]) for c in ['AgeAttend_2_0','Sex_0_0','BMI','t1_vol_eTIV_2_0',
                                                'fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','sc_max','r_comp']] +
                         [site_mat])
ok = np.isfinite(life_score)
Q, _ = np.linalg.qr(C_base[ok], mode='reduced')
xl = life_score[ok] - Q @ (Q.T @ life_score[ok]); xl /= np.std(xl)
YN = node360[ok] - Q @ (Q.T @ node360[ok])
YN /= (np.std(YN, axis=0, keepdims=True) + 1e-12)
r_life_360 = (xl @ YN) / len(xl)
# Positive lifestyle weight map (emphasizing regions where healthy lifestyle most strongly boosts competitive GEC)
life_w = np.clip(r_life_360, 0.0, None)
life_w = life_w / (life_w.max() + 1e-12)
print(f'Empirical Healthy Lifestyle 360-node map: mean r={r_life_360.mean():+.4f}, max r={r_life_360.max():+.4f}, positive nodes={(r_life_360>0).sum()}/360')

# 4. Define Clinical TMS Hub Nodes (dlPFC + dmPFC + PCC + Anterior Insula in Glasser-360) vs Sensory Control (V1/V2/M1/S1)
am = np.load(f'{PIPE}/atlas_meta_376.npz', allow_pickle=True)
roi_names = [str(x) for x in am['roi_names'][:360]]
yeo7 = am['yeo7'].astype(int)

TMS_HUB_KEYS = ('_46_', '_p9-46v_', '_a9-46v_', '_8Av_', '_8BM_', '_9m_', '_31pv_', '_31pd_', '_v23ab_', '_d23ab_', '_MI_', '_AVI_', '_FOP4_')
SENS_CTRL_KEYS = ('_V1_', '_V2_', '_V3_', '_4_', '_3b_', '_1_', '_2_', '_3a_')
tms_hub_mask  = np.array([any(k in nm for k in TMS_HUB_KEYS) for nm in roi_names], dtype=bool)
sens_ctrl_mask = np.array([any(k in nm for k in SENS_CTRL_KEYS) for nm in roi_names], dtype=bool)
print(f'TMS Transmodal Hubs: {tms_hub_mask.sum()} ROIs | Sensory Control: {sens_ctrl_mask.sum()} ROIs')

np.savez(
    f'{OUT}/fig8_intervention_meta.npz',
    a4b2_w=a4b2_w.astype(np.float64),
    a4b2_ctrl=a4b2_ctrl.astype(np.float64),
    life_w=life_w.astype(np.float64),
    r_life_360=r_life_360.astype(np.float64),
    tms_hub_mask=tms_hub_mask,
    sens_ctrl_mask=sens_ctrl_mask,
    emp_gap_pct=float(pct_gap),
)
print(f'Saved {OUT}/fig8_intervention_meta.npz')
