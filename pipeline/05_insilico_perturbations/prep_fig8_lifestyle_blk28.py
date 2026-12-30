#!/usr/bin/env python3
"""
Upgrade Figure 8 Lifestyle_Healthy to a Standard 5-Domain Healthy Lifestyle Composite
mapped directly onto the 28-block cortical competitive connection matrix (N = 36,521).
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

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

NETS = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN']
blk28_cols = [f'blk_{NETS[i]}_{NETS[j]}_comp_w' for i in range(7) for j in range(i, 7)]

df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv', usecols=['eid', 'sc_max', 'r_comp'] + blk28_cols)
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
bas = pd.read_csv(f'{TBL}/UKB_Basic.csv', sep=';', usecols=['eid','SmokingStatus_2_0','AlcoholIntakeFreq_2_0','SleepHour_2_0','Insomnia_2_0','BMI_2_0'])
bp2 = pd.read_csv(f'{TBL}/UKB_BP_2_0.csv', sep='\t', usecols=['eid','Systolic_BP_corrected'])
walk = pd.read_csv(f'{TBL}/UKB_Variables2023NM.csv', usecols=['eid', '924-2.0']).rename(columns={'924-2.0': 'WalkingPace_2_0'})

df = (df2.merge(cov[['eid','AgeAttend_2_0','Sex_0_0','BMI','Centre_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','t1_vol_eTIV_2_0']], on='eid')
         .merge(bas, on='eid', how='left')
         .merge(bp2, on='eid', how='left')
         .merge(walk, on='eid', how='left'))

# Clean UKB negative missing codes (<0 -> NaN)
for c in ['SmokingStatus_2_0','AlcoholIntakeFreq_2_0','SleepHour_2_0','Insomnia_2_0','WalkingPace_2_0']:
    v = pd.to_numeric(df[c], errors='coerce')
    v[v < 0] = np.nan
    df[c] = v

# 5 Standard Healthy Lifestyle Domains (all oriented: higher = healthier)
d_smoke = -zcol(df['SmokingStatus_2_0'])                              # 0=Never > 1=Prev > 2=Curr
d_pa    = +zcol(df['WalkingPace_2_0'])                                # 3=Brisk > 2=Steady > 1=Slow
d_sleep = 0.5 * (zcol((df['SleepHour_2_0'] >= 7) & (df['SleepHour_2_0'] <= 8)) - zcol(df['Insomnia_2_0']))
d_alc   = +zcol(df['AlcoholIntakeFreq_2_0'])                          # UKB 1558: 6=Never > 1=Daily
d_metab = 0.5 * (-zcol(df['BMI_2_0'].fillna(df['BMI'])) - zcol(df['Systolic_BP_corrected']))

life_5dom = np.nanmean(np.column_stack([d_smoke, d_pa, d_sleep, d_alc, d_metab]), axis=1)
df['life_5dom'] = life_5dom

# Covariates (Age, Sex, Site, Motion, tSNR, dMRI QC, TIV, sc_max, r_comp)
for c in ['t1_vol_eTIV_2_0']:
    df[c] = df[c].fillna(df[c].median())
site_mat = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)
C_base = np.column_stack([np.ones(len(df))] +
                         [zcol(df[c]) for c in ['AgeAttend_2_0','Sex_0_0','t1_vol_eTIV_2_0',
                                                'fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','sc_max','r_comp']] +
                         [site_mat])
ok = np.isfinite(life_5dom)
Q, _ = np.linalg.qr(C_base[ok], mode='reduced')
xl = life_5dom[ok] - Q @ (Q.T @ life_5dom[ok]); xl /= np.std(xl)

Y28 = df.loc[ok, blk28_cols].to_numpy(float)
Y28 = Y28 - Q @ (Q.T @ Y28)
Y28 /= (np.std(Y28, axis=0, keepdims=True) + 1e-12)
r28 = (xl @ Y28) / len(xl)

# Build 7x7 symmetric block partial-r matrix & 376x376 connection-matrix weight
am = np.load(f'{PIPE}/atlas_meta_376.npz', allow_pickle=True)
yeo7 = am['yeo7'].astype(int)
R7 = np.zeros((7, 7), dtype=np.float64)
idx = 0
blk_rows = []
for i in range(7):
    for j in range(i, 7):
        R7[i, j] = R7[j, i] = r28[idx]
        blk_rows.append({'block': f'{NETS[i]}-{NETS[j]}', 'partial_r_life5': float(r28[idx])})
        idx += 1

# Keep only strictly positive protective network blocks (contrast-preserving connection-matrix weight!)
R7_pos = np.clip(R7, 0.0, None)
R7_pos = R7_pos / (R7_pos.max() + 1e-12)
W_life_blk28 = np.zeros((376, 376), dtype=np.float64)
for i in range(7):
    mi = (yeo7 == (i + 1))
    for j in range(7):
        mj = (yeo7 == (j + 1))
        W_life_blk28[:360, :360][np.ix_(mi, mj)] = R7_pos[i, j]
np.fill_diagonal(W_life_blk28, 0.0)

np.savez(f'{OUT}/fig8_lifestyle_blk28_meta.npz', W_life_blk28=W_life_blk28, R7=R7, R7_pos=R7_pos)
bdf = pd.DataFrame(blk_rows).sort_values('partial_r_life5', ascending=False)
bdf.to_csv(f'{OUT}/fig8_lifestyle5_blk28_partial_r.csv', index=False)
print(f'Valid N for 5-domain Healthy Lifestyle composite: {ok.sum()}')
print('Top 10 lifestyle-protected cortical competitive network blocks:')
print(bdf.head(10).to_string(index=False))
print('Bottom 5 blocks:')
print(bdf.tail(5).to_string(index=False))
