#!/usr/bin/env python3
"""
Figure S12: GEC Predictive Increment & Ground-Truth Parameter Recovery Audit.
  (a) Repeat-cohort (N = 2,494 & Unrelated N = 1,592) strict in-fold 5-fold CV ΔR² (95% CI)
      predicting Inst-3 empirical Seg_All beyond baseline Seg_All + covariates + FBC + FC + lag-1 FC.
  (b) Purely Cooperative Ground-Truth (W >= 0, N = 60 stratified) vs Empirical UKB competitive strength
      across thresholds (0, 0.0002, 0.0005): false signal is only 1.6%–1.9% of empirical.
  (c) Artifactual Age Slope under PureCoop (Clean & SNR=4) vs Empirical Age Slope on exact same scaffolds.
  (d) Known Competitive Ground-Truth (-30% FewerEdges vs -30% WeakerEdges) & Observation Mismatch
      (HRF Delay, LowSNR, ShortT=340) paired % change in Cortex |W-| vs Baseline_GT.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.5,
    'axes.linewidth': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
})

REV = '/path/to/Lifespan_GEC/full_cohort_data/review_revisions'
COL_COMP = '#1F5A8A'
COL_COOP = '#C85A32'
COL_NEUT = '#5E6B78'
COL_WARN = '#B87A1E'
COL_TEAL = '#2A8C7B'

p_df  = pd.read_csv(f'{REV}/Rev6_Repeat2494_Incremental_Prediction.csv')
gt_s  = pd.read_csv(f'{REV}/Rev7_GroundTruth_Recovery_Summary.csv')
sl_df = pd.read_csv(f'{REV}/Rev7_PureCoop_Artifactual_AgeSlopes.csv')
dl_df = pd.read_csv(f'{REV}/Rev7_KnownComp_ObsMismatch_Deltas.csv')

fig = plt.figure(figsize=(185 / 25.4, 136 / 25.4), dpi=300)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.48,
                       left=0.15, right=0.97, top=0.93, bottom=0.09)

def add_panel_label(ax, lbl, dx=-0.16, dy=1.08):
    ax.text(dx, dy, lbl, transform=ax.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')

# ==============================================================================
# Panel a: Repeat-Cohort Incremental Prediction (Inst-3 Emp_Seg_All)
# ==============================================================================
ax_a = fig.add_subplot(gs[0, 0])
add_panel_label(ax_a, 'a', dx=-0.22, dy=1.10)

comps_order = [
    ('B1_FBC_FC',             'A_Base',                'FBC + static FC\n(vs Base A)'),
    ('B2_FBC_FC_Lag1',        'B1_FBC_FC',             '+ lag-1 FC\n(vs B1)'),
    ('B3_FBC_FC_Lag1_Freq',   'B2_FBC_FC_Lag1',        '+ Peak freq f_diff\n(vs B2)'),
    ('S1_B2_plus_CoopScalar', 'B2_FBC_FC_Lag1',        '+ Coop GEC\n(vs B2)'),
    ('C1_B2_plus_CompLocked', 'B2_FBC_FC_Lag1',        '+ Comp GEC\n(locked, vs B2)'),
    ('S2_S1_plus_CompLocked', 'S1_B2_plus_CoopScalar', '+ Comp over Coop\n(sign spec.)'),
]

y_pos = np.arange(len(comps_order))[::-1]
ax_a.axvline(0, color='#333333', lw=0.8, ls='--', zorder=1)
for idx, (m_new, m_ref, lbl) in enumerate(comps_order):
    yp = y_pos[idx]
    for off, coh, col, mk, mlab in [(+0.15, 'Full_Repeat', COL_COMP, 'o', 'Full repeat (N=2,494)'),
                                     (-0.15, 'Unrelated_Kinship0', COL_TEAL, 's', 'Unrelated (N=1,592)')]:
        r = p_df[(p_df['cohort'] == coh) & (p_df['model_new'] == m_new) & (p_df['model_ref'] == m_ref)].iloc[0]
        dr2 = r['delta_r2']
        lo, hi = r['delta_r2_lo'], r['delta_r2_hi']
        ax_a.errorbar(dr2, yp + off, xerr=[[dr2 - lo], [hi - dr2]], fmt=mk, color=col,
                      ms=4.2, elinewidth=1.1, capsize=2.2, zorder=3,
                      label=mlab if idx == 0 else None)

ax_a.set_yticks(y_pos)
ax_a.set_yticklabels([c[2] for c in comps_order], fontsize=6.8)
ax_a.set_xlabel(r'Out-of-fold paired $\Delta R^2$ (95% bootstrap CI)', fontsize=7.5)
ax_a.set_title('Repeat-cohort prediction of Inst-3 Seg_All\n(Base Model A R² = 0.217, MAE = 0.070)', fontsize=7.8, fontweight='bold', pad=6)
ax_a.set_xlim(-0.014, 0.018)
ax_a.legend(frameon=False, fontsize=6.4, loc='lower right')

# ==============================================================================
# Panel b: Purely Cooperative Ground Truth vs Empirical Competitive Strength
# ==============================================================================
ax_b = fig.add_subplot(gs[0, 1])
add_panel_label(ax_b, 'b', dx=-0.18, dy=1.10)

pc_c = gt_s[gt_s['cond'] == 'PureCoop_Clean_S1'].iloc[0]
pc_n = gt_s[gt_s['cond'] == 'PureCoop_ObsSNR4'].iloc[0]
emp_w = pc_c['emp_ctx_w_mean'] * 1e4  # x 10^-4

thrs = ['Thr = 0', 'Thr = 0.0002\n(Prod)', 'Thr = 0.0005']
tags = ['t0', 't0002', 't0005']
x_b = np.arange(len(tags))
w_bar = 0.24

vals_clean = [pc_c[f'ctx_w_{t}_mean'] * 1e4 for t in tags]
vals_snr4  = [pc_n[f'ctx_w_{t}_mean'] * 1e4 for t in tags]
vals_emp   = [emp_w] * 3  # empirical Cortex_Comp_W reference (~1.53 x 10^-4)

ax_b.bar(x_b - w_bar, vals_emp,   width=w_bar, color=COL_COMP, alpha=0.88, label='Empirical UKB (same 60)')
ax_b.bar(x_b,         vals_clean, width=w_bar, color=COL_COOP, alpha=0.85, label='PureCoop GT (Clean)')
ax_b.bar(x_b + w_bar, vals_snr4,  width=w_bar, color=COL_WARN, alpha=0.85, label='PureCoop GT (SNR=4)')

for i in range(3):
    pct_c = 100.0 * vals_clean[i] / emp_w
    pct_n = 100.0 * vals_snr4[i] / emp_w
    ax_b.text(x_b[i], vals_clean[i] + 0.05, f'{pct_c:.1f}%', ha='center', va='bottom', fontsize=6.2, color=COL_COOP, fontweight='bold')
    ax_b.text(x_b[i] + w_bar, vals_snr4[i] + 0.05, f'{pct_n:.1f}%', ha='center', va='bottom', fontsize=6.2, color=COL_WARN, fontweight='bold')
ax_b.text(x_b[1] - w_bar, emp_w + 0.05, f'{emp_w:.2f}', ha='center', va='bottom', fontsize=6.2, color=COL_COMP, fontweight='bold')

ax_b.set_xticks(x_b)
ax_b.set_xticklabels(thrs, fontsize=7.0)
ax_b.set_ylabel(r'Whole-cortex Comp $|W^-|$ ($\times 10^{-4}$)', fontsize=7.5)
ax_b.set_ylim(0, emp_w * 1.40)
ax_b.set_title(r'Purely cooperative GT ($W \geq 0$, N = 60)' + '\ngenerates <2% of empirical ' + r'$|W^-|$', fontsize=7.6, fontweight='bold', pad=6)
ax_b.legend(frameon=False, fontsize=6.2, loc='upper right')

# ==============================================================================
# Panel c: Artifactual Age Slope vs Empirical Age Slope (Exact Same Scaffolds)
# ==============================================================================
ax_c = fig.add_subplot(gs[1, 0])
add_panel_label(ax_c, 'c', dx=-0.22, dy=1.10)

sl_t = sl_df[sl_df['thr'] == 't0002'].copy()
metrics_c = [('Cortex_Comp_W', r'Cortex $|W^-|$'), ('FPN_DMN_Comp_W', r'FPN–DMN $|W^-|$')]
sources_c = [
    ('Empirical_Same80',  'Empirical UKB',        COL_COMP),
    ('PureCoop_Clean_S1', 'PureCoop GT (Clean)',  COL_COOP),
    ('PureCoop_ObsSNR4',  'PureCoop GT (SNR=4)',  COL_WARN),
]
x_c = np.arange(len(metrics_c))
w_c = 0.24
ax_c.axhline(0, color='#333333', lw=0.8, ls='--')

for si, (src, slbl, col) in enumerate(sources_c):
    betas, ses = [], []
    for mcol, _ in metrics_c:
        row = sl_t[(sl_t['source'] == src) & (sl_t['metric'] == mcol)].iloc[0]
        betas.append(row['beta_per_dec'] * 1e5)
        ses.append(row['se'] * 1e5)
    xpos = x_c + (si - 1) * w_c
    ax_c.bar(xpos, betas, width=w_c, color=col, alpha=0.88, yerr=ses, capsize=2.5,
             error_kw={'lw': 0.9, 'ecolor': '#222222'}, label=slbl)
    for xi, bv, sv in zip(xpos, betas, ses):
        if src != 'Empirical_Same80':
            ax_c.text(xi, max(bv + sv, 0) + 0.35, f'{bv:+.2f}', ha='center', va='bottom', fontsize=6.0, color=col, fontweight='bold')

ax_c.set_xticks(x_c)
ax_c.set_xticklabels([m[1] for m in metrics_c], fontsize=7.5)
ax_c.set_ylabel(r'Age slope ($\times 10^{-5}$ / decade, $\pm$SE)', fontsize=7.5)
ax_c.set_title('Artifactual age slope under PureCoop GT\n(<4% & opposite sign vs empirical decline)', fontsize=7.8, fontweight='bold', pad=6)
ax_c.legend(frameon=False, fontsize=6.3, loc='lower left')

# ==============================================================================
# Panel d: Known Competitive GT (-30%) & Observation Mismatch Paired % Shift
# ==============================================================================
ax_d = fig.add_subplot(gs[1, 1])
add_panel_label(ax_d, 'd', dx=-0.18, dy=1.10)

d_ctx = dl_df[dl_df['metric'] == 'Cortex_Comp_W'].copy()
cond_specs = [
    ('FewerEdges_30pct',  'GT: Fewer edges (-30%)',    COL_COMP),
    ('WeakerEdges_30pct', 'GT: Weaker edges (-30%)',   '#3B7CB0'),
    ('Obs_HRF_Delay',     'Obs: HRF lag (±1.5 TR)',    COL_NEUT),
    ('Obs_LowSNR',        'Obs: Low SNR (+35% noise)', COL_WARN),
    ('Obs_ShortT_340',    'Obs: Short scan (T=340)',   COL_COOP),
]
yd = np.arange(len(cond_specs))[::-1]
ax_d.axvline(0, color='#333333', lw=0.8, ls='--')
ax_d.axvline(-30, color=COL_COMP, lw=0.7, ls=':', alpha=0.7)

for i, (ckey, clbl, col) in enumerate(cond_specs):
    r = d_ctx[d_ctx['cond'] == ckey].iloc[0]
    mval = r['pct_change_mean']
    seval = r['pct_change_sd'] / np.sqrt(r['N'])
    ax_d.barh(yd[i], mval, height=0.55, color=col, alpha=0.86, xerr=1.96 * seval,
              error_kw={'lw': 0.9, 'ecolor': '#222222', 'capsize': 2.2})
    ha = 'left' if mval >= 0 else 'right'
    off = 4.0 if mval >= 0 else -4.0
    ax_d.text(mval + off + (1.96 * seval if mval >= 0 else -1.96 * seval), yd[i],
              f'{mval:+.1f}%', va='center', ha=ha, fontsize=6.5, fontweight='bold', color='#222222')

ax_d.set_yticks(yd)
ax_d.set_yticklabels([c[1] for c in cond_specs], fontsize=6.8)
ax_d.set_xlabel(r'Paired % change in Cortex $|W^-|$ vs Baseline GT ($\pm$95% CI)', fontsize=7.2)
ax_d.set_xlim(-82, 136)
ax_d.set_title('Known-GT sensitivity & observation mismatch\n(N = 31–32 stratified scaffolds)', fontsize=7.8, fontweight='bold', pad=6)

for ext in ['png', 'pdf', 'svg']:
    out_p = f'{REV}/FigureS12_GEC_Validity_Prediction_Recovery.{ext}'
    fig.savefig(out_p, dpi=300 if ext == 'png' else None)
print('Saved FigureS12_GEC_Validity_Prediction_Recovery.{png,pdf,svg}')
