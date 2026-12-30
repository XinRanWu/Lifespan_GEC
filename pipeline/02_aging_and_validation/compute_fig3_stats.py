#!/usr/bin/env python3
"""
Step 3a: Compute all exact statistics for Figure 3 & Table S4 (N = 36,521 Inst2 + N = 2,494 paired Inst2<->Inst3).
  - 5 core macro normative centile curves (5/25/50/75/95th via spline QuantReg) & peak-age test
  - 36 network blocks (8x8): Base partial r vs +sc_nnz & local FBC/FC partial r (BH-FDR)
  - 10 physical distance bins (MNI mm): partial r & spline trajectories
  - 10 official Sydnor (2021) S-A axis bins (computed from 36,521 x 360 node_comp_inst2): partial r & trajectories
  - N = 2,494 paired longitudinal within-person annualized slopes (controlling dMotion, d_r_comp, Sex, Site)
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
import statsmodels.api as sm
from patsy import dmatrix

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
FIG2  = '/path/to/Lifespan_GEC/full_cohort_data/fig2_outputs'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/fig3_outputs'
os.makedirs(OUT, exist_ok=True)

NET_NAMES = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN', 'Sub']

# 1. Load Inst2 features + master covariates
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv')
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
df  = df2.merge(cov[['eid', 'AgeAttend_2_0', 'AgeAttend_3_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                     'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0',
                     'fmri_all_mean_3_0', 'fmri_tSNR_clean_3_0']],
                on='eid', how='inner')
for c in ['BMI', 't1_vol_eTIV_2_0']:
    df[c] = df[c].fillna(df[c].median())

# 2. Compute 10 official Sydnor (2021) S-A axis decile bins from individual 36,521 x 360 node strengths
nm_parc = pd.read_csv(f'{FIG2}/glasser360_neuromaps_parcellated.csv')
sa_sydnor = nm_parc['S-A Axis'].to_numpy(dtype=float)  # 360, exact [R_1..180, L_1..180] order
sa_order = np.argsort(sa_sydnor)
sa_bins_sydnor = [sa_order[k*36:(k+1)*36] for k in range(10)]

ns = np.load(f'{STEP1}/ukb_gec_node_strength_float32.npz')
# Align eids_inst2 with df['eid']
eid_to_row = {int(e): i for i, e in enumerate(ns['eids_inst2'])}
idx_align = np.array([eid_to_row[int(e)] for e in df['eid']])
nc2_360 = ns['node_comp_inst2'][idx_align, :360].astype(np.float64)
np2_360 = ns['node_coop_inst2'][idx_align, :360].astype(np.float64)
for k, bidx in enumerate(sa_bins_sydnor, 1):
    df[f'sydnor_sa{k:02d}_comp'] = nc2_360[:, bidx].mean(axis=1)
    df[f'sydnor_sa{k:02d}_coop'] = np2_360[:, bidx].mean(axis=1)

# Base confound matrix (excluding Age)
site_d = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
base_cols = ['Sex_0_0', 'BMI', 't1_vol_eTIV_2_0', 'fmri_all_mean_2_0',
             'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']
C_base = np.column_stack(
    [np.ones(len(df))] +
    [(df[c].to_numpy(dtype=float) - df[c].mean()) / (df[c].std() + 1e-12) for c in base_cols] +
    [site_d[c].to_numpy(dtype=float) for c in site_d.columns]
)
age = df['AgeAttend_2_0'].to_numpy(dtype=float)

def partial_r(y, x, C):
    m = np.isfinite(y) & np.isfinite(x)
    y, x, C = y[m], x[m], C[m]
    ry = y - C @ np.linalg.lstsq(C, y, rcond=None)[0]
    rx = x - C @ np.linalg.lstsq(C, x, rcond=None)[0]
    r  = float(np.corrcoef(rx, ry)[0, 1])
    dof = len(y) - C.shape[1] - 1
    tv = r * np.sqrt(dof / max(1.0 - r * r, 1e-12))
    p  = float(2.0 * t_dist.sf(abs(tv), dof))
    # Linear slope in SD per decade
    beta_dec = float(np.cov(rx, ry)[0, 1] / (np.var(rx) + 1e-12)) * 10.0 / (np.std(y) + 1e-12)
    return r, p, beta_dec, len(y)

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float); n = len(p)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[order] = np.clip(q, 0.0, 1.0)
    return out

def resid_keep_mean(y, C):
    """Residualize y against confounds C (keeping intercept/mean intact for normative modeling)."""
    C_no_int = C[:, 1:]
    C_centered = C_no_int - C_no_int.mean(axis=0, keepdims=True)
    beta = np.linalg.lstsq(C_centered, y - y.mean(), rcond=None)[0]
    return y - C_centered @ beta

# 3. 5 Macro endophenotypes: partial r, quadratic nonlinearity test, and spline quantile curves
MACRO = [
    ('Cortex_Comp_W',       'Cortex Comp |W-|',    1e3),
    ('Comp_Asymmetry',      'Comp Asymmetry',      1.0),
    ('Comp_Coop_Balance',   'Comp/Coop Balance',   1.0),
    ('Inter_vs_Intra_Comp', 'Inter / Intra Comp',  1.0),
    ('Coop_Control_W',      'Coop Control W+',     1e3),
]
age_grid = np.linspace(46.0, 81.0, 120)
B_fit  = np.asarray(dmatrix('cr(x, df=4)', {'x': age}))
B_grid = np.asarray(dmatrix('cr(x, df=4, lower_bound=45.0, upper_bound=82.0)', {'x': age_grid}))
# Refit B_fit with identical explicit bounds so B_grid matches 100%
B_fit  = np.asarray(dmatrix('cr(x, df=4, lower_bound=45.0, upper_bound=82.0)', {'x': np.clip(age, 45.0, 82.0)}))

print('=== 1. 5 Core Macro Endophenotypes (N = 36,521) ===')
macro_curves = {'age_grid': age_grid}
macro_summary = []
for col, lbl, scale in MACRO:
    y_raw = df[col].to_numpy(dtype=float) * scale
    r_b, p_b, b_dec, n_ok = partial_r(y_raw, age, C_base)
    C_sens = np.column_stack([C_base,
                              (df['sc_nnz'].to_numpy() - df['sc_nnz'].mean()) / df['sc_nnz'].std(),
                              (df['Emp_FBC_Cortex_Mean'].to_numpy() - df['Emp_FBC_Cortex_Mean'].mean()) / df['Emp_FBC_Cortex_Mean'].std(),
                              (df['global_fc_emp'].to_numpy() - df['global_fc_emp'].mean()) / df['global_fc_emp'].std()])
    r_s, p_s, _, _ = partial_r(y_raw, age, C_sens)

    y_adj = resid_keep_mean(y_raw, C_base)
    # Quadratic nonlinearity test
    a_c = age - age.mean()
    X_quad = np.column_stack([np.ones(len(age)), a_c, a_c**2])
    ols_q = sm.OLS(y_adj, X_quad).fit()
    p_quad = float(ols_q.pvalues[2])

    # Fit 5th, 25th, 50th, 75th, 95th centile curves
    for q in [0.05, 0.25, 0.50, 0.75, 0.95]:
        qr = sm.QuantReg(y_adj, B_fit).fit(q=q, max_iter=1500)
        macro_curves[f'{col}_q{int(q*100):02d}'] = B_grid @ qr.params

    med = macro_curves[f'{col}_q50']
    idx_max = int(np.argmax(med))
    idx_min = int(np.argmin(med))
    sd_y = np.std(y_adj)
    # Check interior peak or trough supported by p_quad < 0.001 and >0.05 SD from both endpoints
    peak_age = np.nan
    peak_type = 'none'
    if p_quad < 0.001:
        if 48.0 < age_grid[idx_max] < 78.0 and (med[idx_max] - med[0] > 0.05*sd_y) and (med[idx_max] - med[-1] > 0.05*sd_y):
            peak_age = float(age_grid[idx_max]); peak_type = 'peak'
        elif 48.0 < age_grid[idx_min] < 78.0 and (med[0] - med[idx_min] > 0.05*sd_y) and (med[-1] - med[idx_min] > 0.05*sd_y):
            peak_age = float(age_grid[idx_min]); peak_type = 'trough'

    macro_summary.append({
        'feature': col, 'label': lbl, 'scale': scale, 'N': n_ok,
        'r_base': r_b, 'p_base': p_b, 'beta_sd_per_dec': b_dec,
        'r_sens': r_s, 'p_sens': p_s, 'p_quad': p_quad,
        'peak_age': peak_age, 'peak_type': peak_type,
        'mean_adj': float(y_adj.mean()), 'sd_adj': float(sd_y),
    })
    print(f"  {lbl:20s}: r_base={r_b:+.4f} (p={p_b:.2e}, {b_dec:+.3f} SD/dec) | r_sens={r_s:+.4f} | p_quad={p_quad:.2e} | {peak_type}={peak_age}")

# 4. All 36 8x8 network blocks: Base vs +sc_nnz & local FBC/FC
print('\n=== 2. 36 Network Blocks Aging (Base vs +sc_nnz+FBC+FC) ===')
blk_rows = []
for a in range(8):
    for b in range(a, 8):
        key = f'blk_{NET_NAMES[a]}_{NET_NAMES[b]}'
        y = df[f'{key}_comp_w'].to_numpy(dtype=float)
        r0, p0, b0, n0 = partial_r(y, age, C_base)
        C_loc = np.column_stack([
            C_base,
            (df['sc_nnz'].to_numpy() - df['sc_nnz'].mean()) / df['sc_nnz'].std(),
            (df[f'{key}_fbc'].to_numpy() - df[f'{key}_fbc'].mean()) / (df[f'{key}_fbc'].std() + 1e-12),
            (df[f'{key}_fc'].to_numpy()  - df[f'{key}_fc'].mean())  / (df[f'{key}_fc'].std() + 1e-12),
        ])
        r1, p1, b1, _ = partial_r(y, age, C_loc)
        blk_rows.append({'a': a, 'b': b, 'block': f'{NET_NAMES[a]}-{NET_NAMES[b]}',
                         'r_base': r0, 'p_base': p0, 'beta_dec_base': b0,
                         'r_sens': r1, 'p_sens': p1, 'beta_dec_sens': b1})
blk_df = pd.DataFrame(blk_rows)
blk_df['q_base'] = bh_fdr(blk_df['p_base'])
blk_df['q_sens'] = bh_fdr(blk_df['p_sens'])
print('  Top 8 declining blocks (Base):')
for _, r in blk_df.sort_values('r_base').head(8).iterrows():
    print(f"    {r['block']:10s}: r_base={r['r_base']:+.4f} (q={r['q_base']:.2e}) | r_sens={r['r_sens']:+.4f} (q={r['q_sens']:.2e})")

# 5. 10 Physical Distance Bins & 10 Sydnor S-A Axis Bins
print('\n=== 3. 10 Physical Distance Bins (MNI mm) ===')
gm = np.load(f'{STEP1}/ukb_gec_group_matrices.npz', allow_pickle=True)
dist_edges = gm['dist_bin_edges_mm']
dist_rows = []
for k in range(1, 11):
    y = df[f'dist{k:02d}_comp_w'].to_numpy(dtype=float)
    r0, p0, b0, _ = partial_r(y, age, C_base)
    y_adj = resid_keep_mean(y, C_base)
    # Z-score relative to age 48-52 baseline for crisp trajectory comparison
    m50 = (age >= 48) & (age <= 52)
    yz = (y_adj - y_adj[m50].mean()) / (y_adj.std() + 1e-12)
    ols_sp = sm.OLS(yz, B_fit).fit()
    macro_curves[f'dist{k:02d}_curve'] = B_grid @ ols_sp.params
    mid_mm = 0.5 * (dist_edges[k-1] + dist_edges[k])
    dist_rows.append({'bin': k, 'mm_lo': float(dist_edges[k-1]), 'mm_hi': float(dist_edges[k]),
                      'mm_mid': float(mid_mm), 'r_base': r0, 'p_base': p0, 'beta_dec': b0})
    print(f"  Dist Bin {k:2d} ({dist_edges[k-1]:5.1f}-{dist_edges[k]:5.1f} mm): r={r0:+.4f}, slope={b0:+.3f} SD/dec")

print('\n=== 4. 10 Official Sydnor (2021) S-A Axis Bins ===')
sa_rows = []
for k in range(1, 11):
    y = df[f'sydnor_sa{k:02d}_comp'].to_numpy(dtype=float)
    r0, p0, b0, _ = partial_r(y, age, C_base)
    y_adj = resid_keep_mean(y, C_base)
    m50 = (age >= 48) & (age <= 52)
    yz = (y_adj - y_adj[m50].mean()) / (y_adj.std() + 1e-12)
    ols_sp = sm.OLS(yz, B_fit).fit()
    macro_curves[f'sa{k:02d}_curve'] = B_grid @ ols_sp.params
    sa_mean = float(sa_sydnor[sa_bins_sydnor[k-1]].mean())
    sa_rows.append({'bin': k, 'sa_mean': sa_mean, 'r_base': r0, 'p_base': p0, 'beta_dec': b0})
    print(f"  S-A Bin {k:2d} (S-A={sa_mean:+.2f}): r={r0:+.4f}, slope={b0:+.3f} SD/dec")

# 6. Longitudinal Within-Person Validation (N = 2,494 paired Inst2 <-> Inst3)
print('\n=== 5. Longitudinal Within-Person Validation (N = 2,494 paired) ===')
df3 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst3.csv')
ml = df.merge(df3, on='eid', suffixes=('_i2', '_i3'))
ml['d_age'] = ml['AgeAttend_3_0'] - ml['AgeAttend_2_0']
ml['d_mot'] = ml['fmri_all_mean_3_0'] - ml['fmri_all_mean_2_0']
ml['d_rcomp'] = ml['r_comp_i3'] - ml['r_comp_i2']
ml = ml[ml['d_age'].notna() & (ml['d_age'] > 0.5)].copy()
print(f"  Valid paired with exact d_age > 0.5 yr: N = {len(ml)}, mean d_age = {ml['d_age'].mean():.2f} +/- {ml['d_age'].std():.2f} yr")

# Add intact Subcortex-Cortex mean to ml
sub_cols_i2 = [f'blk_{n}_Sub_comp_w_i2' for n in NET_NAMES[:7]]
sub_cols_i3 = [f'blk_{n}_Sub_comp_w_i3' for n in NET_NAMES[:7]]
ml['Sub_Cortex_comp_i2'] = ml[sub_cols_i2].mean(axis=1)
ml['Sub_Cortex_comp_i3'] = ml[sub_cols_i3].mean(axis=1)
df['Sub_Cortex_comp'] = df[[f'blk_{n}_Sub_comp_w' for n in NET_NAMES[:7]]].mean(axis=1)

LONG_TARGETS = [
    ('Cortex_Comp_W',       'Cortex Comp |W-|'),
    ('Comp_Asymmetry',      'Comp Asymmetry'),
    ('Comp_Coop_Balance',   'Comp/Coop Balance'),
    ('Inter_vs_Intra_Comp', 'Inter / Intra Comp'),
    ('blk_FPN_DMN_comp_w',  'FPN–DMN Comp'),
    ('blk_SN_DMN_comp_w',   'SN–DMN Comp'),
    ('blk_DAN_DMN_comp_w',  'DAN–DMN Comp'),
    ('Sub_Cortex_comp',     'Subcortex–Cortex'),
    ('Coop_Control_W',      'Coop Control W+'),
]

# Longitudinal regression: annualized delta_Z ~ 1 + d_mot_z + d_rcomp_z + sex_c + age_base_c
# Intercept = adjusted mean annualized within-person change (SD per decade)!
l_ok = ml['d_mot'].notna() & ml['d_rcomp'].notna()
ml_c = ml[l_ok].copy()
X_long = np.column_stack([
    np.ones(len(ml_c)),
    ml_c['d_mot'].to_numpy() - ml_c['d_mot'].mean(),
    ml_c['d_rcomp'].to_numpy() - ml_c['d_rcomp'].mean(),
    ml_c['Sex_0_0'].to_numpy() - ml_c['Sex_0_0'].mean(),
    ml_c['AgeAttend_2_0'].to_numpy() - ml_c['AgeAttend_2_0'].mean(),
])

long_rows = []
for col, lbl in LONG_TARGETS:
    sd_pop = df[col].std()
    _, p_cs, beta_cs, _ = partial_r(df[col].to_numpy(dtype=float), age, C_base)
    # Cross-sectional SE of beta_dec
    ry = df[col].to_numpy(dtype=float) / sd_pop
    ols_cs = sm.OLS(ry, np.column_stack([C_base, age / 10.0])).fit()
    b_cs = float(ols_cs.params[-1]); se_cs = float(ols_cs.bse[-1])

    # Longitudinal annualized change in SD per decade
    dy_dec = ((ml_c[f'{col}_i3'].to_numpy() - ml_c[f'{col}_i2'].to_numpy()) / sd_pop) / ml_c['d_age'].to_numpy() * 10.0
    # Trim extreme >5 SD/yr motion outliers? Keep all observations (data-integrity gate!) and use HC3 robust SE
    ols_l = sm.OLS(dy_dec, X_long).fit(cov_type='HC3')
    b_l = float(ols_l.params[0]); se_l = float(ols_l.bse[0]); p_l = float(ols_l.pvalues[0])
    # Also unadjusted mean dZ/dec
    b_raw = float(dy_dec.mean()); se_raw = float(dy_dec.std(ddof=1) / np.sqrt(len(dy_dec)))
    long_rows.append({
        'feature': col, 'label': lbl, 'N_long': len(ml_c),
        'cs_beta_dec': b_cs, 'cs_se_dec': se_cs, 'cs_p': p_cs,
        'long_beta_dec': b_l, 'long_se_dec': se_l, 'long_p': p_l,
        'long_raw_dec': b_raw, 'long_raw_se': se_raw,
    })
    print(f"  {lbl:20s}: CS = {b_cs:+.3f} ± {se_cs:.3f} SD/dec | Long(adj) = {b_l:+.3f} ± {se_l:.3f} (p={p_l:.2e}) | Long(raw) = {b_raw:+.3f}")

# Save all stats & curves for plotting + Table S4
np.savez(f'{OUT}/fig3_curves.npz', **macro_curves)
pd.DataFrame(macro_summary).to_csv(f'{OUT}/fig3_macro_summary.csv', index=False)
blk_df.to_csv(f'{OUT}/fig3_blocks36_aging.csv', index=False)
pd.DataFrame(dist_rows).to_csv(f'{OUT}/fig3_dist10_aging.csv', index=False)
pd.DataFrame(sa_rows).to_csv(f'{OUT}/fig3_sa10_aging.csv', index=False)
pd.DataFrame(long_rows).to_csv(f'{OUT}/fig3_longitudinal_validation.csv', index=False)
print(f'\nSaved all Step 3 stats to {OUT}')
