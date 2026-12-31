#!/usr/bin/env python3
"""
Redesigned Nature-Grade Main Figure 7 & Supplementary Figure S11 (Clean Virtual Ablation, N = 500):
  - Strictly clean N = 500 dataset (fig7_ablation500_results_clean500.csv) with mutually exclusive
    Association [DAN, VAN, FPN, DMN] vs Primary Sensory [Vis, SMN] masks (zero cross-edge overlap).
  - Unified Palette aligned with Figs 2–6 & 8:
      Navy Blue (#1F5A8A)  = Target Competitive Ablation
      Terracotta (#C85A32) = Cooperative Ablation Control
      Slate Gray (#6E7F91) = Anatomical/Spatial Competitive Control
  - Main Figure 7:
      (a) Top 3 rows x 5 cols: Non-redundant core readouts (ΔSim_Seg_All, ΔFC-G1, ΔMetastability)
      (b) Bottom-left: Strict subject-specific common achievable weight budget paired comparison (N=500)
      (c) Bottom-right: Empirical UKB (N=36,521) aging direction vs In silico Comp/Coop ablation mirror
  - Supplementary Figure S11:
      4 rows x 5 cols of secondary readouts (ΔSim_Seg_Assoc, ΔFC-G2, ΔD_FC, ΔFC Brain-Age readout).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import ttest_rel

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.0,
    'axes.linewidth': 0.7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
})

F7_DIR = './full_cohort_data/fig7_outputs'
REV    = './full_cohort_data/review_revisions'

df_main = pd.read_csv(f'{F7_DIR}/fig7_ablation500_results_clean500.csv')
emp_df  = pd.read_csv(f'{REV}/Rev5_Empirical_UKB_Aging_Readouts.csv')

COL_COMP = '#1F5A8A'
COL_COOP = '#C85A32'
COL_CTRL = '#708090'
COL_TEAL = '#2A8C7B'

# Compute delta relative to each subject's dose=0.0 baseline
METRICS_ALL = ['Seg_All', 'Seg_Assoc', 'Metastability', 'FC_G1_SD', 'FC_G2_SD', 'D_FC', 'BrainAge_FC']
base_main = df_main[df_main['dose'] == 0.0].groupby('eid', as_index=False)[METRICS_ALL].first()
base_sd = {m: float(base_main[m].std()) for m in METRICS_ALL}
m_df = df_main.merge(base_main, on='eid', suffixes=('', '_0'))
for m in METRICS_ALL:
    m_df[f'd_{m}'] = m_df[m] - m_df[f'{m}_0']

# Compute exact subject-specific common achievable budget paired comparisons (all N=500 subjects!)
SLICE_PAIRS = [
    ('Global_Comp', 'Global_Coop_Matched', 'Global Comp vs Coop\n(common |W|, N=500)',   COL_COOP),
    ('Assoc_Comp',  'Sensory_Comp_Matched','Assoc. vs Sensory\n(common |W|, N=500)',     COL_CTRL),
    ('Long_Comp',   'Short_Comp_Matched',  'Long vs Short Range\n(common |W|, N=500)',   COL_CTRL),
    ('Inter_Comp',  'Intra_Comp_Matched',  'Inter vs Intra Net.\n(common |W|, N=500)',   COL_CTRL),
    ('Sub_Comp',    'RandCtx_Comp_Matched','Subcortex vs Cortex\n(common |W|, N=500)',   COL_CTRL),
]
slice_rows = []
for tc, cc, clbl, _ in SLICE_PAIRS:
    st = m_df[m_df['condition'] == tc]
    sc = m_df[m_df['condition'] == cc]
    for met in ['Seg_All', 'Seg_Assoc', 'FC_G1_SD', 'Metastability']:
        vt_l, vc_l, wb_l = [], [], []
        for eid, gt in st.groupby('eid'):
            gc = sc[sc['eid'] == eid]
            gt = gt.sort_values('removed_w'); gc = gc.sort_values('removed_w')
            wmax = min(float(gt['removed_w'].max()), float(gc['removed_w'].max()))
            vt_l.append(float(np.interp(wmax, gt['removed_w'].to_numpy(), gt[f'd_{met}'].to_numpy())))
            vc_l.append(float(np.interp(wmax, gc['removed_w'].to_numpy(), gc[f'd_{met}'].to_numpy())))
            wb_l.append(wmax)
        vt_a, vc_a, wb_a = np.array(vt_l), np.array(vc_l), np.array(wb_l)
        t_v, p_v = ttest_rel(vt_a, vc_a)
        slice_rows.append({
            'comparison': f'{tc} vs {cc}', 'label': clbl, 'metric': met, 'N': len(vt_a),
            'common_budget_mean': float(wb_a.mean()), 'common_budget_median': float(np.median(wb_a)),
            'target_delta': float(vt_a.mean()), 'ctrl_delta': float(vc_a.mean()),
            'diff_delta': float((vt_a - vc_a).mean()), 't': float(t_v), 'p': float(p_v),
        })
sl_df = pd.DataFrame(slice_rows)
sl_df.to_csv(f'{REV}/Rev5_Fig7_MatchedWeight_Budget_Slices.csv', index=False)

COLS_SPEC_5 = [
    ('Global_Comp', 'Global_Coop_Matched', 'Global Comp vs Coop\n(exact matched |W|)',   'Global Comp',   'Global Coop',   COL_COOP, None),
    ('Assoc_Comp',  'Sensory_Comp_Matched','Assoc. vs Sensory\n(mutually exclusive)',    'Assoc. Comp',   'Sensory Comp',  COL_CTRL, None),
    ('Long_Comp',   'Short_Comp_Matched',  'Long vs Short Range\n(exact matched |W|)',   'Long-Range',    'Short-Range',   COL_CTRL, None),
    ('Inter_Comp',  'Intra_Comp_Matched',  'Inter vs Intra Net.\n(common |W| in b)',     'Inter-Network', 'Intra-Network', COL_CTRL, None),
    ('Sub_Comp',    'RandCtx_Comp_Matched','Subcortex vs Cortex\n(exact matched |W|)',   'Subcort–Ctx',   'Random Ctx',    COL_CTRL, None),
]
COLS_SPEC = COLS_SPEC_5
doses = [0.0, 0.25, 0.50, 0.75, 1.0]
dpct  = [0, 25, 50, 75, 100]

# Precompute GEC_coop benchmark mean delta
coop_b = m_df[m_df['condition'] == 'GEC_coop_bench']

def plot_curve_grid(fig, gs_grid, row_specs, show_panel_a=True):
    for r_i, (mkey, ylab, ylims) in enumerate(row_specs):
        col_d = f'd_{mkey}'
        for c_i, (t_cond, c_cond, ctitle, tlbl, clbl, ctrl_col, extra_ctrl) in enumerate(COLS_SPEC):
            ax = fig.add_subplot(gs_grid[r_i, c_i])
            ax.axhline(0.0, color='#BBBBBB', lw=0.6, ls=':', zorder=0)

            curves = [(t_cond, tlbl, COL_COMP, 'o', '-'),
                      (c_cond, clbl, ctrl_col, 's', '--')]
            if extra_ctrl is not None:
                curves.append((extra_ctrl[0], extra_ctrl[1], extra_ctrl[2], '^', ':'))
            for cond, lbl, col, mk, ls in curves:
                sub = m_df[m_df['condition'] == cond]
                means = [sub[sub['dose'] == d][col_d].mean() for d in doses]
                sems  = [sub[sub['dose'] == d][col_d].sem() for d in doses]
                means = np.array(means); ci95 = 1.96 * np.array(sems)
                ax.plot(dpct, means, color=col, ls=ls, marker=mk, ms=2.5, lw=1.30, label=lbl, zorder=3)
                ax.fill_between(dpct, means - ci95, means + ci95, color=col, alpha=0.14, edgecolor='none', zorder=2)

            if c_i == 0 and len(coop_b):
                bv = float(coop_b[col_d].mean())
                ax.axhline(bv, color='#444444', ls='--', lw=0.8, zorder=1, label=r'GEC$_{\mathrm{coop}}$ ref.' if r_i == 0 else None)

            ax.set_ylim(ylims)
            ax.set_xticks([0, 50, 100])
            if r_i == len(row_specs) - 1:
                ax.set_xticklabels(['0%', '50%', '100%'], fontsize=5.8)
                ax.set_xlabel('Ablation dose', fontsize=6.0)
            else:
                ax.set_xticklabels([])

            if c_i == 0:
                ax.set_ylabel(ylab, fontsize=6.3, fontweight='bold')
            else:
                ax.set_yticklabels([])

            if r_i == 0:
                ax.set_title(ctitle, fontsize=6.2, fontweight='bold', pad=4)
                ax.legend(loc='lower left' if mkey != 'Metastability' else 'upper left',
                          fontsize=4.6, frameon=True, facecolor='white', edgecolor='#E0E0E0',
                          framealpha=0.88, handlelength=1.1, labelspacing=0.18, borderpad=0.22)
            if show_panel_a and r_i == 0 and c_i == 0:
                ax.text(-0.50, 1.24, 'a', transform=ax.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')

# ==============================================================================
# MAIN FIGURE 7: Top (a) 3x5 Core Curves + Bottom (b) Slices + (c) Empirical Mirror + Right (d) 8x8 / (e) Young E3 Forest
# ==============================================================================
E3_DIR  = './full_cohort_data/mechanism_checks/formal_review'
maps_df = pd.read_csv(f'{E3_DIR}/maps.csv')
e3_df   = pd.read_csv(f'{E3_DIR}/E3.csv')
NET8_DISP = ['Vis', 'SMN', 'DAN', 'VAN', 'Lim', 'FPN', 'DMN', 'Sub']
NET8_RAW  = ['Vis', 'SMN', 'DAN', 'SN',  'Lim', 'FPN', 'DMN', 'Sub']

def vec36_to_lower8(col_name):
    M = np.full((8, 8), np.nan, dtype=float)
    lookup = dict(zip(maps_df['block'], maps_df[col_name]))
    for i, a in enumerate(NET8_RAW):
        for j in range(i + 1):
            b = NET8_RAW[j]
            key = f'{b}_{a}'
            M[i, j] = lookup[key]
    return M

fig = plt.figure(figsize=(212 / 25.4, 192 / 25.4), dpi=300, facecolor='white')
gs_outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.88, 1.18],
                             hspace=0.29, left=0.080, right=0.985, top=0.945, bottom=0.062)

gs_top = gridspec.GridSpecFromSubplotSpec(3, 5, subplot_spec=gs_outer[0], hspace=0.24, wspace=0.14)
core_rows = [
    ('Seg_All',       r'$\Delta$ Sim_Seg_All',               (-0.13, 0.035)),
    ('FC_G1_SD',      r'$\Delta$ Gradient G1' + '\n(S–A span)', (-0.0105, 0.0028)),
    ('Metastability', r'$\Delta$ Metastability',             (-0.011, 0.018)),
]
plot_curve_grid(fig, gs_top, core_rows, show_panel_a=True)

# Bottom row: Panel b (Slices) + Panel c (Empirical Mirror) + Panel d (Lower-Tri 8x8 E3 Matrices)
gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[1], width_ratios=[1.12, 0.96, 1.38], wspace=0.34)

# --- Panel b: Strict Matched-Weight Slices (Δ Sim_Seg_All) ---
ax_b = fig.add_subplot(gs_bot[0, 0])
bbb = ax_b.get_position()
ax_b.set_position([bbb.x0 + 0.042, bbb.y0, bbb.width - 0.036, bbb.height])
ax_b.text(-0.42, 1.13, 'b', transform=ax_b.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')

slice_specs = [
    ('Global_Comp vs Global_Coop_Matched', 'Global Comp vs Coop\n(med. |W|=22.9)', COL_COOP),
    ('Assoc_Comp vs Sensory_Comp_Matched', 'Assoc. vs Sensory\n(med. |W|=0.53)',   COL_CTRL),
    ('Long_Comp vs Short_Comp_Matched',    'Long vs Short Range\n(med. |W|=5.80)', COL_CTRL),
    ('Inter_Comp vs Intra_Comp_Matched',   'Inter vs Intra Net.\n(med. |W|=1.05)', COL_CTRL),
    ('Sub_Comp vs RandCtx_Comp_Matched',   'Subcortex vs Cortex\n(med. |W|=0.64)', COL_CTRL),
]
yb = np.arange(len(slice_specs))[::-1]
hb = 0.34
ax_b.axvline(0.0, color='#444444', lw=0.8, ls='--')

s_seg = sl_df[sl_df['metric'] == 'Seg_All'].set_index('comparison')
for i, (ckey, clbl, ctrl_c) in enumerate(slice_specs):
    r = s_seg.loc[ckey]
    vt, vc, pv = float(r['target_delta']), float(r['ctrl_delta']), float(r['p'])
    ax_b.barh(yb[i] + hb/2, vt, height=hb, color=COL_COMP, alpha=0.92, label='Target Comp ablation' if i == 0 else None)
    ax_b.barh(yb[i] - hb/2, vc, height=hb, color=ctrl_c,   alpha=0.82,
              label='Matched Coop control' if i == 0 else ('Matched Spatial control' if i == 1 else None))
    p_str = f'$p={pv:.1e}$' if pv < 1e-3 else (f'$p={pv:.3f}$' if pv < 0.05 else f'$p={pv:.2f}$ (n.s.)')
    x_txt = min(vt, vc) - 0.004
    ax_b.text(x_txt, yb[i], p_str, ha='right', va='center', fontsize=5.4,
              fontweight='bold' if pv < 0.05 else 'normal', color='#222222' if pv < 0.05 else '#666666')

ax_b.set_yticks(yb)
ax_b.set_yticklabels([x[1] for x in slice_specs], fontsize=5.6)
ax_b.set_xlim(-0.188, 0.032)
ax_b.set_xlabel(r'Interpolated $\Delta$ Sim_Seg_All at common budget ($N=500$)', fontsize=6.2)
ax_b.set_title('Subject-specific common weight budget', fontsize=7.0, fontweight='bold', pad=6)
ax_b.legend(loc='upper left', bbox_to_anchor=(0.01, 0.78), fontsize=4.6, frameon=True, facecolor='white', edgecolor='#DDDDDD')

# --- Panel c: Empirical UKB (N=36,521) Aging Direction vs In Silico Ablation Mirror ---
ax_c = fig.add_subplot(gs_bot[0, 1])
ax_c.text(-0.22, 1.12, 'c', transform=ax_c.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')

emp_idx = emp_df.set_index('metric')
g_comp100 = m_df[(m_df['condition'] == 'Global_Comp') & (m_df['dose'] == 1.0)]
g_coop100 = m_df[(m_df['condition'] == 'Global_Coop_Matched') & (m_df['dose'] == 1.0)]

mirror_specs = [
    ('Seg_All',       'Emp Seg_All',       'Whole-cortex\nsegregation'),
    ('Seg_Assoc',     'Emp Seg_Assoc',     'Association\nsegregation'),
    ('Metastability', 'Emp Metastability', 'Whole-brain\nmetastability'),
]
xc = np.arange(len(mirror_specs))
wc = 0.25
ax_c.axhline(0.0, color='#444444', lw=0.8, ls='--')

# Scale Empirical UKB aging over 3 decades (age 50 -> 80, i.e., 3 * beta_SD_per_dec)
# vs In Silico 100% matched ablation in baseline SD units (Δ / baseline SD)
emp_vals  = [3.0 * float(emp_idx.loc[ek, 'beta_SD_per_dec']) for _, ek, _ in mirror_specs]
comp_vals = [float(g_comp100[f'd_{mk}'].mean()) / base_sd[mk] for mk, _, _ in mirror_specs]
coop_vals = [float(g_coop100[f'd_{mk}'].mean()) / base_sd[mk] for mk, _, _ in mirror_specs]

ax_c.bar(xc - wc, emp_vals,  width=wc, color=COL_TEAL, alpha=0.90, label='Empirical UKB aging (30 yr, N=36.5k)')
ax_c.bar(xc,      comp_vals, width=wc, color=COL_COMP, alpha=0.92, label='In silico Comp ablation (N=500, |W|=24.5)')
ax_c.bar(xc + wc, coop_vals, width=wc, color=COL_COOP, alpha=0.85, label='In silico Coop ablation (N=500, |W|=24.5)')

for i in range(len(mirror_specs)):
    ax_c.text(xc[i] - wc, emp_vals[i] + (0.04 if emp_vals[i] >= 0 else -0.05),
              f'{emp_vals[i]:+.2f}', ha='center', va='bottom' if emp_vals[i] >= 0 else 'top', fontsize=4.7, color=COL_TEAL, fontweight='bold')
    ax_c.text(xc[i], comp_vals[i] + (0.04 if comp_vals[i] >= 0 else -0.05),
              f'{comp_vals[i]:+.2f}', ha='center', va='bottom' if comp_vals[i] >= 0 else 'top', fontsize=4.7, color=COL_COMP, fontweight='bold')

ax_c.set_xticks(xc)
ax_c.set_xticklabels([x[2] for x in mirror_specs], fontsize=5.8)
ax_c.set_ylim(-1.65, 0.72)
ax_c.set_ylabel('Standardized shift (s.d.)', fontsize=6.4)
ax_c.set_title('Empirical UKB vs in silico\n(3/3 Comp vs 0/3 Coop)', fontsize=6.8, fontweight='bold', pad=6)
ax_c.legend(loc='lower right', fontsize=4.6, frameon=True, facecolor='white', edgecolor='#DDDDDD')

# --- Right column: Panel d (top, 3 lower-tri 8x8 matrices) + Panel e (bottom, compact young E3 forest) ---
gs_de = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 2], height_ratios=[1.15, 0.92], hspace=0.58)
gs_d  = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_de[0], wspace=0.12)
cmap_tri = plt.cm.RdBu_r.copy()
cmap_tri.set_bad(color='white')

d_specs = [
    ('quality',          'Emp. Long.\n(N=2,478)'),
    ('Comp_100',         'Comp 100%\n(r=+0.521)'),
    ('Coop_Matched_100', 'Coop 100%\n(r=−0.401)'),
]
d_axes = []
for km, (col_m, ttl_m) in enumerate(d_specs):
    axm = fig.add_subplot(gs_d[0, km])
    d_axes.append(axm)
    M = vec36_to_lower8(col_m)
    vmax = float(np.nanpercentile(np.abs(M), 97))
    im = axm.imshow(M, cmap=cmap_tri, vmin=-vmax, vmax=vmax, aspect='equal', interpolation='nearest')
    axm.set_title(ttl_m, fontsize=5.8, fontweight='bold' if km == 0 else 'normal', pad=3)
    axm.set_xticks(range(8)); axm.set_xticklabels(NET8_DISP, rotation=90, fontsize=4.5)
    axm.tick_params(length=1.8, pad=1.2)
    if km == 0:
        axm.set_yticks(range(8)); axm.set_yticklabels(NET8_DISP, fontsize=4.5)
        axm.text(-0.36, 1.38, 'd', transform=axm.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')
    else:
        axm.set_yticks([])
    axm.spines['top'].set_visible(False)
    axm.spines['right'].set_visible(False)
    axm.spines['left'].set_linewidth(0.5)
    axm.spines['bottom'].set_linewidth(0.5)

bb_d0 = d_axes[0].get_position(); bb_d2 = d_axes[2].get_position()
fig.text(0.5 * (bb_d0.x0 + bb_d2.x1), bb_d0.y1 + 0.032,
         r'36-block spatial pattern (young $N=100$)',
         ha='center', va='bottom', fontsize=6.5, fontweight='bold')
cax_d = fig.add_axes([bb_d0.x0 + 0.04, bb_d0.y0 - 0.036, (bb_d2.x1 - bb_d0.x0) - 0.08, 0.006])
cb_d = fig.colorbar(im, cax=cax_d, orientation='horizontal')
cb_d.set_ticks([-vmax, 0, vmax]); cb_d.set_ticklabels(['−', '0', '+'], fontsize=4.8)
cb_d.outline.set_linewidth(0.4)

# --- Panel e: Compact Young-Only 36-block Spatial Alignment Forest Plot ---
ax_e = fig.add_subplot(gs_de[1])
bbe = ax_e.get_position()
ax_e.set_position([bbe.x0 + 0.032, bbe.y0 - 0.012, bbe.width - 0.032, bbe.height + 0.012])
ax_e.text(-0.36, 1.24, 'e', transform=ax_e.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')

y_order = ['Comp_50', 'Coop_Matched_50', 'Comp_100', 'Coop_Matched_100']
y_lbls  = ['Comp 50%', 'Coop 50%', 'Comp 100%', 'Coop 100%']
e3_cs = e3_df[(e3_df['map']=='cross') & (e3_df['scope']=='36')].set_index('contrast')
e3_lg = e3_df[(e3_df['map']=='quality') & (e3_df['scope']=='36')].set_index('contrast')

for i, c in enumerate(y_order):
    col_dot = COL_COMP if c.startswith('Comp') else COL_COOP
    r1, lo1, hi1 = e3_cs.loc[c, ['r', 'lo', 'hi']]
    ax_e.errorbar(r1, i - 0.16, xerr=[[r1-lo1], [hi1-r1]], fmt='D', ms=2.8, mfc='white', mec=col_dot,
                  ecolor=col_dot, lw=0.85, alpha=0.80, label='Cross-sec. (36.3k)' if i == 0 else None)
    r2, lo2, hi2 = e3_lg.loc[c, ['r', 'lo', 'hi']]
    ax_e.errorbar(r2, i + 0.16, xerr=[[r2-lo2], [hi2-r2]], fmt='o', ms=3.3, color=col_dot,
                  lw=1.20, label='Longit. (2,478)' if i == 0 else None)

ax_e.axvline(0.0, color='#444444', ls='--', lw=0.7)
ax_e.set_yticks(np.arange(4)); ax_e.set_yticklabels(y_lbls, fontsize=5.2)
ax_e.invert_yaxis()
ax_e.set_xlim(-0.82, 0.85)
ax_e.tick_params(axis='x', labelsize=5.2)
ax_e.set_xlabel('36-block spatial Pearson r (95% CI)', fontsize=5.6)
ax_e.legend(loc='upper left', bbox_to_anchor=(0.01, 1.02), fontsize=4.4, frameon=False, handletextpad=0.3, labelspacing=0.15)

for ext in ['png', 'pdf', 'svg']:
    fig.savefig(f'{F7_DIR}/Figure7_Virtual_Ablation_TableGrid.{ext}', dpi=300 if ext == 'png' else None)
plt.close(fig)
print('Saved redesigned Main Figure 7.')

# ==============================================================================
# SUPPLEMENTARY FIGURE S11: Secondary Readouts (4 rows x 5 cols, unified palette)
# ==============================================================================
fig_s = plt.figure(figsize=(190 / 25.4, 152 / 25.4), dpi=300, facecolor='white')
gs_s = gridspec.GridSpec(4, 5, figure=fig_s, hspace=0.26, wspace=0.14,
                         left=0.095, right=0.985, top=0.93, bottom=0.07)
supp_rows = [
    ('Seg_Assoc',   r'$\Delta$ Sim_Seg_Assoc' + '\n(DAN/VAN/FPN/DMN)', (-0.155, 0.042)),
    ('FC_G2_SD',    r'$\Delta$ Gradient G2' + '\n(Vis–SMN span)', (-0.0125, 0.003)),
    ('D_FC',        r'$\Delta$ Dim. ($D_{\mathrm{FC}}$)' + '\n(Part. ratio)', (-6.0, 15.5)),
    ('BrainAge_FC', r'$\Delta$ FC Brain-Age' + '\nreadout (yr)',  (-0.5, 3.6)),
]
COLS_SPEC_S11 = [
    (a, b, c.replace('(common |W| in b)', '(common |W|)'), d, e, f, g)
    for (a, b, c, d, e, f, g) in COLS_SPEC
]
COLS_SPEC = COLS_SPEC_S11
plot_curve_grid(fig_s, gs_s, supp_rows, show_panel_a=False)
for ext in ['png', 'pdf', 'svg']:
    fig_s.savefig(f'{F7_DIR}/FigureS11_Virtual_Ablation_Extended.{ext}', dpi=300 if ext == 'png' else None)
plt.close(fig_s)
print('Saved unified Supplementary Figure S11.')
