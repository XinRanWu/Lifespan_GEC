#!/usr/bin/env python3
"""
Complete 6-Panel Supplementary Figure S6 (2 rows x 3 cols):
  Row 1 (Full-Cohort Parameter, 3-Factor & Kinship Sensitivity):
    (a) Threshold & Consensus SC invariance (N = 36,521)
    (b) Exact 3-factor decomposition of FPN-DMN aging decline (N = 3,525)
    (c) Full cohort (N = 36,521) vs Kinship-unrelated (N = 24,645) aging slopes
  Row 2 (Independent Schaefer-200 + Tian-S16 Parcellation Replication, N = 498):
    (d) Model fit replication (r_comp = 0.694 vs r_coop = 0.537; 95.4% win rate, d_z = 1.32)
    (e) Cross-parcellation individual concordance (Schaefer-200 vs Glasser-360 Cortex |W-|, r = 0.726)
    (f) Covariate-adjusted aging slope replication (Schaefer-200 vs Glasser-360 on exact same N = 498)
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, gaussian_kde, ttest_rel
import statsmodels.api as sm_api
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.2,
    'axes.linewidth': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
})

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
REV   = '/path/to/Lifespan_GEC/full_cohort_data/review_revisions'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/supp_figs_step3'

COL_COMP = '#1F5A8A'
COL_COOP = '#C85A32'
COL_TEAL = '#2A8C7B'
COL_GRAY = '#6E7F91'

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

# Row 1a data
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv',
                  usecols=['eid','Cortex_Comp_W_thr0','Cortex_Comp_W','Cortex_Comp_W_thr0005','Cortex_Comp_Consensus','sc_max','r_comp'])
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
df  = df2.merge(cov[['eid','AgeAttend_2_0','Sex_0_0','BMI','Centre_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','t1_vol_eTIV_2_0']], on='eid')
for c in ['BMI','t1_vol_eTIV_2_0']: df[c] = df[c].fillna(df[c].median())
site_d = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
X = pd.DataFrame({
    'const': 1.0, 'age_dec': (df['AgeAttend_2_0'].values - 64.0) / 10.0, 'sex': df['Sex_0_0'].values,
    'mot': zcol(df['fmri_all_mean_2_0']), 'tsnr': zcol(df['fmri_tSNR_clean_2_0']),
    'dmri': zcol(df['dmri_outlier_corr_2_0']), 'tiv': zcol(df['t1_vol_eTIV_2_0']),
    'bmi': zcol(df['BMI']), 'sc_max': zcol(df['sc_max']), 'r_comp': zcol(df['r_comp']),
}, index=df.index)
X = pd.concat([X, site_d], axis=1)

thr_items = [
    ('Cortex_Comp_W_thr0',    'Thr = 0\n(all $W^-<0$)'),
    ('Cortex_Comp_W',         'Thr = .0002\n(prod.)'),
    ('Cortex_Comp_W_thr0005', 'Thr = .0005\n(strict)'),
    ('Cortex_Comp_Consensus', 'Consensus\nSC (≥50%)'),
]
thr_betas, thr_ses = [], []
for col, _ in thr_items:
    mod = sm_api.OLS(zcol(df[col]), X).fit()
    thr_betas.append(float(mod.params['age_dec']))
    thr_ses.append(float(mod.bse['age_dec']))

k_df = pd.read_csv(f'{REV}/Rev8_Kinship_Unrelated_Sensitivity.csv')

# Row 2 data: Schaefer-200 + Tian-S16 (N = 500)
s2 = pd.read_csv(f'{REV}/schaefer200_500_results.csv')
m5 = pd.read_csv(f'{REV}/schaefer200_500_eids.csv')
g_extra = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv',
                      usecols=['eid', 'Cortex_Comp_W_thr0', 'Cortex_Comp_W_thr0005', 'Comp_Coop_Balance',
                               'CoopModel_W', 'meta_comp', 'meta_emp', 'sc_nnz'])
ms = s2.merge(m5, on='eid', suffixes=('_s200', '_g360')).merge(g_extra, on='eid', suffixes=('', '_g360_ext'))
ms['Comp_Coop_Balance_s200'] = ms['Cortex_Comp_W_s200'] / (ms['Cortex_Comp_W_s200'] + ms['Coop_Control_W_s200'] + 1e-12)
for c in ['BMI','t1_vol_eTIV_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0']:
    ms[c] = ms[c].fillna(ms[c].median())
site_s = pd.get_dummies(ms['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
Xs = pd.DataFrame({
    'const': 1.0, 'age_dec': (ms['AgeAttend_2_0'].values - 64.0) / 10.0, 'sex': ms['Sex_0_0'].values,
    'mot': zcol(ms['fmri_all_mean_2_0']), 'tsnr': zcol(ms['fmri_tSNR_clean_2_0']),
    'dmri': zcol(ms['dmri_outlier_corr_2_0']), 'tiv': zcol(ms['t1_vol_eTIV_2_0']), 'bmi': zcol(ms['BMI']),
}, index=ms.index)
Xs = pd.concat([Xs, site_s], axis=1)

fig = plt.figure(figsize=(205 / 25.4, 142 / 25.4), dpi=300, facecolor='white')
gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.05, 1.05, 1.05],
                       hspace=0.46, wspace=0.58, left=0.075, right=0.985, top=0.92, bottom=0.08)

def plbl(ax, ch, dx=-0.24, dy=1.14):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')

# ================= ROW 1 =================
# Panel a
ax_a = fig.add_subplot(gs[0, 0])
plbl(ax_a, 'a')
xa = np.arange(len(thr_items))
ax_a.axhline(0, color='#444444', lw=0.75, ls='--')
ax_a.bar(xa, thr_betas, width=0.56, color=[COL_COMP, '#164266', '#2D6DA3', COL_TEAL], alpha=0.90,
         yerr=1.96*np.array(thr_ses), capsize=2.3, error_kw={'lw': 0.85, 'ecolor': '#111111'})
for i, bv in enumerate(thr_betas):
    ax_a.text(i, bv - 1.96*thr_ses[i] - 0.012, f'{bv:.3f}', ha='center', va='top', fontsize=5.9, fontweight='bold')
ax_a.set_xticks(xa); ax_a.set_xticklabels([x[1] for x in thr_items], fontsize=5.6)
ax_a.set_ylim(-0.29, 0.03)
ax_a.set_ylabel('Age slope (s.d. / decade, ±95% CI)', fontsize=6.6)
ax_a.set_title(r'Threshold & consensus invariance' + '\n' + r'(Cortex $|W^-|$, N = 36,521)', fontsize=7.1, fontweight='bold', pad=5)

# Panel b
ax_b = fig.add_subplot(gs[0, 1])
plbl(ax_b, 'b', dx=-0.34)
f3_labels = [
    'Total FPN–DMN ' + r'$|W^-|$' + '\n(Thr = 0.0002)',
    'SC support rate\np(SC > 0)',
    'Cond. neg. fraction\np(W < 0 | SC > 0)',
    'Cond. edge weight\n' + r'E[$|W^-|$ | W < 0]',
]
f3_r = [-0.1556, -0.1490, -0.1140, -0.0360]
yb = np.arange(len(f3_labels))[::-1]
ax_b.axvline(0, color='#444444', lw=0.75, ls='--')
ax_b.barh(yb, f3_r, height=0.56, color=[COL_COMP, '#3A74A8', COL_TEAL, COL_GRAY], alpha=0.90)
for i, rv in enumerate(f3_r):
    ax_b.text(rv - 0.006, yb[i], f'$r={rv:+.3f}$', ha='right', va='center', fontsize=5.7, fontweight='bold')
ax_b.set_yticks(yb); ax_b.set_yticklabels(f3_labels, fontsize=5.6)
ax_b.set_xlim(-0.245, 0.025)
ax_b.set_xlabel('Age correlation $r$ (N = 3,525 audit)', fontsize=6.6)
ax_b.set_title('Exact 3-factor FPN–DMN decomposition\n(Thr 0 / .0002 / .0005: r = −.156 / −.156 / −.155)', fontsize=6.7, fontweight='bold', pad=5)

# Panel c
ax_c = fig.add_subplot(gs[0, 2])
plbl(ax_c, 'c', dx=-0.28)
k_order = [
    ('Cortex_Comp_W',       r'Cortex $|W^-|$'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$'),
    ('Inter_vs_Intra_Comp', 'Inter/Intra'),
    ('Comp_Coop_Balance',   'Comp/Coop'),
    ('Comp_Asymmetry',      'Comp Asym.'),
    ('Coop_Control_W',      r'Cortex $W^+$'),
    ('CoopModel_W',         r'Coop-only $W^+$'),
]
yc = np.arange(len(k_order))
ax_c.axvline(0, color='#444444', lw=0.75, ls='--')
ax_c.axhline(4.5, color='#CCCCCC', lw=0.7, ls='-')
for off, sub_k, col_k, mk, lbl_k in [(-0.16, 'Full_Inst2', COL_COMP, 'o', 'Full (N=36,521)'),
                                     (+0.16, 'Unrelated_Kinship0', COL_COOP, 's', 'Unrelated (N=24,645)')]:
    sub = k_df[k_df['subset'] == sub_k].set_index('metric')
    vals = [float(sub.loc[m, 'beta_SD_per_dec']) for m, _ in k_order]
    ses  = [float(sub.loc[m, 'se']) for m, _ in k_order]
    ax_c.errorbar(vals, yc + off, xerr=1.96*np.array(ses), fmt=mk, color=col_k, ms=3.2,
                  elinewidth=0.95, capsize=1.6, label=lbl_k)
ax_c.set_yticks(yc); ax_c.set_yticklabels([x[1] for x in k_order], fontsize=5.8)
ax_c.invert_yaxis(); ax_c.set_xlim(-0.27, 0.09)
ax_c.set_xlabel('Age slope (s.d. / decade, ±95% CI)', fontsize=6.6)
ax_c.set_title('Kinship-unrelated sensitivity\n(all 7 metrics invariant)', fontsize=7.1, fontweight='bold', pad=5)
ax_c.legend(loc='lower left', fontsize=5.2, frameon=True, facecolor='white', edgecolor='#DDDDDD')

# ================= ROW 2: SCHAEFER-200 + TIAN-S16 REPLICATION (N = 500) =================
# Panel d: Model fit density (Schaefer-200)
ax_d = fig.add_subplot(gs[1, 0])
plbl(ax_d, 'd')
xg = np.linspace(0.15, 0.95, 200)
rc_s = ms['r_comp_s200'].to_numpy(float)
rp_s = ms['r_coop_s200'].to_numpy(float)
k_comp = gaussian_kde(rc_s)(xg)
k_coop = gaussian_kde(rp_s)(xg)
ax_d.fill_between(xg, k_coop, color=COL_COOP, alpha=0.25)
ax_d.plot(xg, k_coop, color=COL_COOP, lw=1.4, label=f'Coop-only (r={rp_s.mean():.3f})')
ax_d.fill_between(xg, k_comp, color=COL_COMP, alpha=0.30)
ax_d.plot(xg, k_comp, color=COL_COMP, lw=1.5, label=f'Comp+Coop (r={rc_s.mean():.3f})')
ax_d.axvline(rp_s.mean(), color=COL_COOP, ls='--', lw=0.8)
ax_d.axvline(rc_s.mean(), color=COL_COMP, ls='--', lw=0.8)
win_pct = (rc_s > rp_s).mean() * 100.0
dz_s = (rc_s - rp_s).mean() / (rc_s - rp_s).std()
_, p_fit = ttest_rel(rc_s, rp_s)
def fmt_p_sci(pv):
    if pv == 0.0 or pv < 1e-300:
        return '< 10^{-300}'
    exp = int(np.floor(np.log10(pv)))
    mant = pv / (10.0 ** exp)
    return f'{mant:.1f}\\times10^{{{exp}}}'
ax_d.text(0.04, 0.56, f'Win rate: {win_pct:.1f}%\nPaired $d_z={dz_s:.2f}$\n$p={fmt_p_sci(p_fit)}$',
          transform=ax_d.transAxes, ha='left', va='top', fontsize=5.6,
          bbox=dict(boxstyle='round,pad=0.22', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))
ax_d.set_xlim(0.15, 0.95)
ax_d.set_xlabel('Empirical–simulated FC correlation ($r$)', fontsize=6.6)
ax_d.set_ylabel('Density', fontsize=6.6)
ax_d.set_title(f'Schaefer-200 + Tian-16 fit\n(N = {len(ms)} stratified UKB)', fontsize=7.1, fontweight='bold', pad=5)
ax_d.legend(loc='upper left', fontsize=5.4, frameon=False)

# Panel e: Multi-metric cross-parcellation reproducibility (Glasser-360 vs Schaefer-200, N = 500)
ax_e = fig.add_subplot(gs[1, 1])
plbl(ax_e, 'e', dx=-0.42)
conc_items = [
    (r'Cortex $W^+$ (Coop-only)', 'CoopModel_W',            'CoopModel_W_g360_ext',           COL_COOP),
    (r'Cortex $W^+$ (Comp)',      'Coop_Control_W_s200',    'Coop_Control_W_g360',            '#D9886A'),
    (r'Comp / Coop Balance',      'Comp_Coop_Balance_s200', 'Comp_Coop_Balance',              '#D49A2A'),
    (r'Cortex $|W^-|$ (.0005)',   'Cortex_Comp_W_thr0005',  'Cortex_Comp_W_thr0005_g360_ext', '#2D6DA3'),
    (r'Cortex $|W^-|$ (prod.)',   'Cortex_Comp_W_s200',     'Cortex_Comp_W_g360',             COL_COMP),
    (r'Cortex $|W^-|$ (thr 0)',   'Cortex_Comp_W_thr0',     'Cortex_Comp_W_thr0_g360_ext',    '#4A7CB5'),
    (r'Model fit $r_{\rm coop}$', 'r_coop_s200',            'r_coop_g360',                    '#7B68A6'),
    (r'Model fit $r_{\rm comp}$', 'r_comp_s200',            'r_comp_g360',                    COL_TEAL),
    (r'Metastability (Comp)',     'meta_comp',              'meta_comp_g360_ext',             '#5F9EA0'),
    (r'Emp. Metastab. (ref.)',    'meta_emp',               'meta_emp_g360_ext',              '#8A94A0'),
    (r'Struct. SC nnz (ref.)',    'sc_nnz',                 'sc_nnz_g360_ext',                '#6E7781'),
]
ye = np.arange(len(conc_items))
for i, (mlbl, cs, cg, mcol) in enumerate(conc_items):
    rp, _ = pearsonr(ms[cs].to_numpy(float), ms[cg].to_numpy(float))
    rs, _ = spearmanr(ms[cs].to_numpy(float), ms[cg].to_numpy(float))
    ax_e.barh(i, rp, height=0.64, color=mcol, alpha=0.84, edgecolor='none',
              label='Pearson $r$' if i == 0 else None)
    ax_e.scatter([rs], [i], marker='D', s=12, facecolor='white', edgecolor='#111111',
                 linewidth=0.75, zorder=5, label=r'Spearman $\rho$' if i == 0 else None)
    x_txt = max(rp, rs) + 0.025
    ax_e.text(x_txt, i, f'{rp:.2f}/{rs:.2f}', va='center', ha='left', fontsize=4.6, color='#222222')
ax_e.axhline(8.5, color='#CCCCCC', ls=':', lw=0.75)
ax_e.set_yticks(ye)
ax_e.set_yticklabels([x[0] for x in conc_items], fontsize=5.1)
ax_e.invert_yaxis()
ax_e.set_xlim(0.0, 1.24)
ax_e.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax_e.set_xlabel(r'Cross-parcellation concordance ($r$ / $\rho$)', fontsize=6.4)
ax_e.set_title(f'Multi-metric reproducibility\n(Glasser vs Schaefer, N = {len(ms)})', fontsize=7.1, fontweight='bold', pad=12)
ax_e.legend(loc='lower center', bbox_to_anchor=(0.45, 1.00), ncol=2, fontsize=4.9, frameon=False,
            columnspacing=0.6, handletextpad=0.25)

# Panel f: Aging slope replication (Schaefer-200 vs Glasser-360 on exact same N = 500)
ax_f = fig.add_subplot(gs[1, 2])
plbl(ax_f, 'f', dx=-0.28)
rep_pairs = [
    (r'Cortex' + '\n' + r'$|W^-|$',       'Cortex_Comp_W_g360',     'Cortex_Comp_W_s200'),
    ('Comp/\nCoop',                       'Comp_Coop_Balance',      'Comp_Coop_Balance_s200'),
    (r'Cortex $W^+$' + '\n(Comp)',        'Coop_Control_W_g360',    'Coop_Control_W_s200'),
    (r'Cortex $W^+$' + '\n(Coop)',        'CoopModel_W_g360_ext',   'CoopModel_W'),
]
xf = np.arange(len(rep_pairs))
wf = 0.34
ax_f.axhline(0, color='#444444', lw=0.75, ls='--')
g_vals, g_ses, s_vals, s_ses = [], [], [], []
for _, cg, cs in rep_pairs:
    mg = sm_api.OLS(zcol(ms[cg]), Xs).fit()
    ms_m = sm_api.OLS(zcol(ms[cs]), Xs).fit()
    g_vals.append(float(mg.params['age_dec'])); g_ses.append(float(mg.bse['age_dec']))
    s_vals.append(float(ms_m.params['age_dec'])); s_ses.append(float(ms_m.bse['age_dec']))
ax_f.bar(xf - wf/2, g_vals, width=wf, color=COL_COMP, alpha=0.90, yerr=1.96*np.array(g_ses),
         capsize=2.0, error_kw={'lw': 0.8, 'ecolor': '#111111'}, label='Glasser-360 + Tian-16')
ax_f.bar(xf + wf/2, s_vals, width=wf, color=COL_TEAL, alpha=0.90, yerr=1.96*np.array(s_ses),
         capsize=2.0, error_kw={'lw': 0.8, 'ecolor': '#111111'}, label='Schaefer-200 + Tian-16')
for i in range(len(rep_pairs)):
    ax_f.text(xf[i] - wf/2 - 0.03, g_vals[i] - 1.96*g_ses[i] - 0.014, f'{g_vals[i]:.2f}', ha='center', va='top', fontsize=4.8, fontweight='bold', color=COL_COMP)
    ax_f.text(xf[i] + wf/2 + 0.03, s_vals[i] - 1.96*s_ses[i] - 0.014, f'{s_vals[i]:.2f}', ha='center', va='top', fontsize=4.8, fontweight='bold', color=COL_TEAL)
ax_f.set_xticks(xf); ax_f.set_xticklabels([x[0] for x in rep_pairs], fontsize=5.6)
ax_f.set_ylim(-0.56, 0.05)
ax_f.set_ylabel('Age slope (s.d. / decade, ±95% CI)', fontsize=6.6)
ax_f.set_title(f'Aging slope replication\n(exact same N = {len(ms)} subjects)', fontsize=7.1, fontweight='bold', pad=5)
ax_f.legend(loc='lower right', fontsize=5.1, frameon=True, facecolor='white', edgecolor='#DDDDDD')
print(f'N={len(ms)}: r_comp={rc_s.mean():.4f} vs r_coop={rp_s.mean():.4f}, win={win_pct:.1f}%, dz={dz_s:.3f}, p={p_fit:.2e}')
print('Aging slopes Glasser:', [round(v, 3) for v in g_vals], '| Schaefer:', [round(v, 3) for v in s_vals])

for ext in ['png', 'pdf', 'svg']:
    fig.savefig(f'{OUT}/FigureS6_Sensitivity_Thresholds_3Factor_Kinship.{ext}', dpi=300 if ext == 'png' else None)
print('Saved complete 6-panel FigureS6_Sensitivity_Thresholds_3Factor_Kinship.{png,pdf,svg}')
