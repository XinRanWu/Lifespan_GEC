#!/usr/bin/env python3
"""
Upgraded Nature-Grade Main Figure 8 (2 rows, 190 mm double-column):
  - Row 1 (a–d): Streamlined 4-panel older-brain exact-budget enhancement (N = 200; 0–30% dose):
      Sim_Seg_All, Sim_Seg_Assoc, Metastability (UKB 5–95th corridor), FC_Emp_Corr.
  - Row 2 (e–f): Formal 36-block bidirectional spatial aging alignment (E3, N = 100 young + N = 100 older):
      (e) Lower-triangular + diagonal 8x8 FC change matrices: Empirical Longitudinal (N=2,478) vs Older AssocHub +7.5% (r=-0.494)
      (f) Bidirectional 36-block spatial Pearson r forest plot (Cross-sectional N=36,321 & Longitudinal N=2,478, 95% CI).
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
    'font.size': 7.2,
    'axes.linewidth': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
})

F8_DIR = './full_cohort_data/fig8_outputs'
STEP1  = './full_cohort_data/step1_extracted'
E3_DIR = './full_cohort_data/mechanism_checks/formal_review'

df = pd.read_csv(f'{F8_DIR}/fig8_intervention200_results.csv')
emp = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv', usecols=['meta_emp'])
e3_df = pd.read_csv(f'{E3_DIR}/E3.csv')
maps_df = pd.read_csv(f'{E3_DIR}/maps.csv')

m_p05, m_p95 = np.nanpercentile(emp['meta_emp'], [5, 95])
m_med = float(np.nanmedian(emp['meta_emp']))

CORE_STRATS = [
    ('TMS_AssocHub',      'Assoc. Hub',         '#1F5A8A', '-',  'o', 1.7),
    ('TMS_SensoryCtrl',   'Sensory Ctrl',       '#7A8B99', '--', 's', 1.35),
    ('Lifestyle_Healthy', 'Lifestyle (28-Blk)', '#C85A32', '-',  'D', 1.55),
    ('Global_Boost',      'Global Boost',       '#4A4A4A', '-.', 'x', 1.25),
]
doses = sorted(df['dose'].unique())
d_pct = [d * 100.0 for d in doses]
xt_lbls = [f'{x:.1f}%' if x % 1 else f'{int(x)}%' for x in d_pct]

NET8_DISP = ['Vis', 'SMN', 'DAN', 'VAN', 'Lim', 'FPN', 'DMN', 'Sub']
NET8_RAW  = ['Vis', 'SMN', 'DAN', 'SN',  'Lim', 'FPN', 'DMN', 'Sub']

def vec36_to_lower8(col_name):
    M = np.full((8, 8), np.nan, dtype=float)
    lookup = dict(zip(maps_df['block'], maps_df[col_name]))
    for i, a in enumerate(NET8_RAW):
        for j in range(i + 1):
            b = NET8_RAW[j]
            M[i, j] = lookup[f'{b}_{a}']
    return M

fig = plt.figure(figsize=(190 / 25.4, 140 / 25.4), dpi=300, facecolor='white')
gs_outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.02],
                             hspace=0.44, left=0.068, right=0.985, top=0.845, bottom=0.085)

# ==============================================================================
# ROW 1 (a–d): Streamlined 4-panel older-brain virtual enhancement (N = 200)
# ==============================================================================
gs1 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[0], wspace=0.38)
specs = [
    (0, 'a', 'Seg_All',       'Sim_Seg_All',              'Whole-cortex segregation\n(Sim_Seg_All)'),
    (1, 'b', 'Seg_Assoc',     'Sim_Seg_Assoc',            'Association segregation\n(nominal targets)'),
    (2, 'c', 'Metastability', 'Metastability (SD of R)',  'Metastability & UKB\n5th–95th percentiles'),
    (3, 'd', 'FC_Emp_Corr',   'FC_Emp_Corr (r)',          'Empirical FC fidelity\n(nominal targets)'),
]
first_ax = None
for ci, plbl, col_m, ylab, title_s in specs:
    ax = fig.add_subplot(gs1[0, ci])
    if first_ax is None: first_ax = ax
    ax.text(-0.24, 1.18, plbl, transform=ax.transAxes, fontsize=10.2, fontweight='bold', va='top', ha='left')
    if col_m == 'Metastability':
        ax.axhspan(m_p05, m_p95, color='#D9EFE5', alpha=0.65, zorder=0)
        ax.axhline(m_med, color='#2A8C7B', lw=0.75, ls=':', zorder=1)
        ax.text(29.5, m_p95 - 0.004, 'UKB 5–95th\n(N=36,521)', ha='right', va='top', fontsize=5.2, color='#1F6E5F')
        ax.set_ylim(0.03, 0.22)
    for sk, sl, col, ls, mk, lw in CORE_STRATS:
        sub = df[df['strategy'] == sk]
        means = [sub[sub['dose'] == d][col_m].mean() for d in doses]
        sems  = [sub[sub['dose'] == d][col_m].sem() for d in doses]
        ax.errorbar(d_pct, means, yerr=1.96 * np.array(sems), color=col, ls=ls, marker=mk,
                    ms=3.0, lw=lw, capsize=1.6, label=sl)
    ax.set_xticks(d_pct)
    ax.set_xticklabels(xt_lbls, fontsize=5.8)
    ax.set_xlabel('Target boost (% initial |W−|)', fontsize=6.4)
    ax.set_ylabel(ylab, fontsize=6.4)
    ax.set_title(title_s, fontsize=6.8, fontweight='bold', pad=5)

handles, labels = first_ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.52, 0.985),
           ncol=4, frameon=False, fontsize=6.8, handlelength=2.0, columnspacing=1.6)

# ==============================================================================
# ROW 2 (e–f): Lower-Triangular 8x8 Matrices (e) + Older-Only 36-Block Spatial Alignment Forest (f)
# ==============================================================================
gs2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.12, 1.00], wspace=0.42)

# --- Panel e: 2 Lower-Triangular + Diagonal 8x8 matrices ---
gs2_e = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs2[0, 0], wspace=0.28)
cmap_tri = plt.cm.RdBu_r.copy()
cmap_tri.set_bad(color='white')
e_specs = [
    ('quality',      'Emp. Longitudinal\n(N=2,478, ΔFC/dec)'),
    ('AssocHub_075', 'Older Assoc. Hub +7.5%\n(r=−0.494, N=100)'),
]
e_axes = []
for km, (col_m, ttl_m) in enumerate(e_specs):
    axm = fig.add_subplot(gs2_e[0, km])
    e_axes.append(axm)
    M = vec36_to_lower8(col_m)
    vmax = float(np.nanpercentile(np.abs(M), 97))
    im = axm.imshow(M, cmap=cmap_tri, vmin=-vmax, vmax=vmax, aspect='equal', interpolation='nearest')
    axm.set_title(ttl_m, fontsize=6.6, fontweight='bold' if km == 0 else 'normal', pad=5)
    axm.set_xticks(range(8)); axm.set_xticklabels(NET8_DISP, rotation=90, fontsize=5.6)
    axm.tick_params(length=2.5, pad=2)
    if km == 0:
        axm.set_yticks(range(8)); axm.set_yticklabels(NET8_DISP, fontsize=5.6)
        axm.text(-0.28, 1.22, 'e', transform=axm.transAxes, fontsize=10.2, fontweight='bold', va='top', ha='left')
    else:
        axm.set_yticks([])
    axm.spines['top'].set_visible(False)
    axm.spines['right'].set_visible(False)
    axm.spines['left'].set_linewidth(0.6)
    axm.spines['bottom'].set_linewidth(0.6)

bb_e0 = e_axes[0].get_position(); bb_e1 = e_axes[1].get_position()
cax_e = fig.add_axes([bb_e0.x0 + 0.04, bb_e0.y0 - 0.065, (bb_e1.x1 - bb_e0.x0) - 0.08, 0.011])
cb_e = fig.colorbar(im, cax=cax_e, orientation='horizontal')
cb_e.set_ticks([-vmax, 0, vmax]); cb_e.set_ticklabels(['−', '0', '+'], fontsize=5.6)
cb_e.outline.set_linewidth(0.5)
cax_e.set_xlabel(r'Normalized 36-block $\Delta$FC pattern (lower triangle + diagonal)', fontsize=5.6, labelpad=1.5)

# --- Panel f: Older-Only 36-block Spatial Alignment Forest Plot (E3, N=100 older) ---
ax_f = fig.add_subplot(gs2[0, 1])
bbf = ax_f.get_position()
ax_f.set_position([bbf.x0 + 0.032, bbf.y0, bbf.width - 0.032, bbf.height])
ax_f.text(-0.34, 1.15, 'f', transform=ax_f.transAxes, fontsize=10.2, fontweight='bold', va='top', ha='left')

order_c = ['AssocHub_075', 'SensoryCtrl_075', 'Lifestyle_075', 'Global_075']
lbl_c   = ['Assoc. Hub\n+7.5%', 'Sensory Ctrl\n+7.5%', 'Lifestyle\n+7.5%', 'Global\n+7.5%']
e3_cs = e3_df[(e3_df['map']=='cross') & (e3_df['scope']=='36')].set_index('contrast')
e3_lg = e3_df[(e3_df['map']=='quality') & (e3_df['scope']=='36')].set_index('contrast')

yp = np.arange(len(order_c))
strat_cols = ['#1F5A8A', '#7A8B99', '#C85A32', '#4A4A4A']
for i, (c, col_dot) in enumerate(zip(order_c, strat_cols)):
    r1, lo1, hi1 = e3_cs.loc[c, ['r', 'lo', 'hi']]
    ax_f.errorbar(r1, i - 0.16, xerr=[[r1-lo1], [hi1-r1]], fmt='D', ms=3.4, mfc='white', mec=col_dot,
                  ecolor=col_dot, lw=1.0, alpha=0.85, label='Cross-sectional (N=36,321)' if i == 0 else None)
    r2, lo2, hi2 = e3_lg.loc[c, ['r', 'lo', 'hi']]
    ax_f.errorbar(r2, i + 0.16, xerr=[[r2-lo2], [hi2-r2]], fmt='o', ms=4.0, color=col_dot,
                  lw=1.45, label='Longitudinal (N=2,478 pairs)' if i == 0 else None)

ax_f.axvline(0, color='#444444', ls='--', lw=0.75)
ax_f.set_yticks(yp); ax_f.set_yticklabels(lbl_c, fontsize=6.0)
ax_f.invert_yaxis()
ax_f.set_xlim(-0.84, 0.12)
ax_f.set_xlabel('36-block spatial Pearson r (95% CI)', fontsize=6.4)
ax_f.set_title('Inverse spatial alignment with aging (N = 100)', fontsize=6.8, fontweight='bold', pad=6)
ax_f.legend(frameon=True, facecolor='white', edgecolor='#E0E0E0', loc='lower right', fontsize=5.4)

for ext in ['png', 'pdf', 'svg']:
    fig.savefig(f'{F8_DIR}/Figure8_Virtual_Intervention_Main.{ext}', dpi=300 if ext == 'png' else None)
plt.close(fig)
print('Saved upgraded 2-row Figure8_Virtual_Intervention_Main.{png,pdf,svg}!')
