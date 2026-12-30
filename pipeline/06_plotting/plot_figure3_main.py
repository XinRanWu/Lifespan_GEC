#!/usr/bin/env python3
"""
Step 3b: Generate publication-grade Figure 3: Lifespan Aging Trajectories & Longitudinal Validation.
Full UKB Cohort (Inst2 N = 36,521; Longitudinal Paired Inst2<->Inst3 N = 2,494).
Exports editable PDF (fonttype 42), SVG, and 300-DPI PNG at Nature double-column width (180 mm).
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 7.0,
    'axes.titlesize': 7.2,
    'axes.labelsize': 6.8,
    'xtick.labelsize': 5.8,
    'ytick.labelsize': 5.8,
    'legend.fontsize': 5.6,
    'axes.linewidth': 0.7,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

OUT = '/path/to/Lifespan_GEC/full_cohort_data/fig3_outputs'
COL_COMP = '#1F5A99'
COL_COOP = '#C85A32'
COL_TEAL = '#2A9D8F'
NET_NAMES = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN', 'Sub']
NET_COLS  = ['#781286', '#4682B4', '#00760E', '#C43AFA', '#C4A000', '#E69422', '#CD3E4E', '#555555']

# Load precomputed Step 3a stats & curves
curves = np.load(f'{OUT}/fig3_curves.npz')
age_g  = curves['age_grid']
m_df   = pd.read_csv(f'{OUT}/fig3_macro_summary.csv')
b_df   = pd.read_csv(f'{OUT}/fig3_blocks36_aging.csv')
bc_df  = pd.read_csv(f'{OUT}/fig3_blocks36_coop_vs_comp.csv')
n8_df  = pd.read_csv(f'{OUT}/fig3_net8_aging.csv')
d_df   = pd.read_csv(f'{OUT}/fig3_dist10_aging.csv')
sa_df  = pd.read_csv(f'{OUT}/fig3_sa10_aging.csv')

fig = plt.figure(figsize=(8.6, 7.6), dpi=300, facecolor='white')
gs_main = gridspec.GridSpec(
    3, 1, figure=fig,
    height_ratios=[1.02, 1.24, 1.18],
    hspace=0.34,
    left=0.068, right=0.975, top=0.955, bottom=0.072
)

def plabel(ax, ch, dx=-0.16, dy=1.08):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left', color='black')

# ==============================================================================
# ROW 1: Panel a — 5 Normative Centile Curves (45–82y, N = 36,521)
# ==============================================================================
gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_main[0], wspace=0.30)
macro_titles = [
    ('Cortex_Comp_W',       'Cortex Comp ' + r'$|W^-|$ ($\times 10^{-3}$)', COL_COMP),
    ('Inter_vs_Intra_Comp', 'Inter / Intra Comp Ratio',                      COL_COMP),
    ('Coop_Control_W',      'Coop Control ' + r'$W^+$ ($\times 10^{-3}$)',   COL_COOP),
]

for idx, (col, ttl, col_hex) in enumerate(macro_titles):
    ax = fig.add_subplot(gs_a[idx])
    q05 = curves[f'{col}_q05']; q25 = curves[f'{col}_q25']
    q50 = curves[f'{col}_q50']; q75 = curves[f'{col}_q75']; q95 = curves[f'{col}_q95']

    ax.fill_between(age_g, q05, q95, color=col_hex, alpha=0.14, edgecolor='none')
    ax.fill_between(age_g, q25, q75, color=col_hex, alpha=0.28, edgecolor='none')
    ax.plot(age_g, q05, color=col_hex, lw=0.45, ls=':', alpha=0.7)
    ax.plot(age_g, q95, color=col_hex, lw=0.45, ls=':', alpha=0.7)
    ax.plot(age_g, q50, color=col_hex, lw=1.45)

    row_m = m_df[m_df['feature'] == col].iloc[0]
    r_val = row_m['r_base']
    p_val = row_m['p_base']
    p_str = r'$p<10^{-100}$' if p_val < 1e-100 else (f'$p={p_val:.1e}$' if p_val < 1e-3 else f'$p={p_val:.3f}$')

    # Do NOT mark uncalibrated interior trough (95% bootstrap CI spans 46–63y)
    ax.set_xlim(46, 81)
    ax.set_xticks([50, 60, 70, 80])
    ax.set_xlabel('Age (yr)', fontsize=6.0)
    if idx == 0:
        ax.set_ylabel('Cross-sectional\nquantile spline (5–95th)', fontsize=6.0)
    ax.set_title(ttl, fontsize=6.4, pad=4, color=col_hex, fontweight='bold')
    # Place clean stat badge away from median and any peak/trough vertical line
    ax.text(0.05, 0.06, f'$r={r_val:+.3f}$\n{p_str}', transform=ax.transAxes,
            fontsize=5.5, va='bottom', ha='left', color='#222222',
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.82))
    if idx == 0:
        plabel(ax, 'a', dx=-0.38, dy=1.10)

# ==============================================================================
# ROW 2: Panel b (Side-by-side Comp |W-| vs Coop W+ 8x8 Aging incl. Diagonals) & Panel c (8-Network Trajectories)
# ==============================================================================
gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[1], width_ratios=[1.32, 1.0], wspace=0.38)

# --- Panel b: Side-by-side 8x8 split-offset heatmaps (keeps ALL 8 intra-network diagonals in BOTH triangles!) ---
gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r2[0], wspace=0.14)
ax_b1 = fig.add_subplot(gs_b[0])
ax_b2 = fig.add_subplot(gs_b[1])

mat_comp_base = np.zeros((8, 8)); mat_comp_sens = np.zeros((8, 8))
mat_coop_base = np.zeros((8, 8)); mat_coop_sens = np.zeros((8, 8))
q_comp_base = np.ones((8, 8));    q_comp_sens = np.ones((8, 8))
q_coop_base = np.ones((8, 8));    q_coop_sens = np.ones((8, 8))
net_idx = {n: i for i, n in enumerate(NET_NAMES)}
for _, r in bc_df.iterrows():
    na, nb = r['blk'].split('-')
    a, b = net_idx[na], net_idx[nb]
    mat_comp_base[a, b] = mat_comp_base[b, a] = r['comp_base']
    mat_comp_sens[a, b] = mat_comp_sens[b, a] = r['comp_sens']
    mat_coop_base[a, b] = mat_coop_base[b, a] = r['coop_base']
    mat_coop_sens[a, b] = mat_coop_sens[b, a] = r['coop_sens']
    q_comp_base[a, b] = q_comp_base[b, a] = r['q_comp_base']
    q_comp_sens[a, b] = q_comp_sens[b, a] = r['q_comp_sens']
    q_coop_base[a, b] = q_coop_base[b, a] = r['q_coop_base']
    q_coop_sens[a, b] = q_coop_sens[b, a] = r['q_coop_sens']

cmap_r = plt.cm.RdBu_r
norm_r = Normalize(vmin=-0.16, vmax=0.16)
GAP = 0.56  # Strictly > 0.50 so diagonal cells (i==j) of Lower (Base) and Upper (+SC/FC) have zero overlap!

def draw_split_offset_heatmap(ax_m, M_low, Q_low, M_up, Q_up, ttl_m, col_m, show_y):
    ax_m.set_xlim(-0.5 - GAP, 7.5 + GAP)
    ax_m.set_ylim(7.5 + GAP, -0.5 - GAP)
    ax_m.set_aspect('equal')
    # Draw lower-left triangle INCLUDING diagonal (i >= j) shifted (-GAP, +GAP)
    for i in range(8):
        for j in range(i + 1):
            rv, qv = M_low[i, j], Q_low[i, j]
            is_sig = (qv < 0.05)
            fc = cmap_r(norm_r(rv)) if is_sig else 'white'
            ec = 'white' if is_sig else '#D6DBE0'
            rect = mpl.patches.Rectangle((j - 0.5 - GAP, i - 0.5 + GAP), 1.0, 1.0,
                                         facecolor=fc, edgecolor=ec, linewidth=0.35)
            ax_m.add_patch(rect)
            if is_sig and abs(rv) >= 0.08:
                tc = 'white' if abs(rv) > 0.10 else '#111111'
                ax_m.text(j - GAP, i + GAP, f'{rv:+.2f}'.replace('0.', '.'),
                          ha='center', va='center', fontsize=4.1, color=tc)
    # Draw upper-right triangle INCLUDING diagonal (i <= j) shifted (+GAP, -GAP)
    for i in range(8):
        for j in range(i, 8):
            rv, qv = M_up[i, j], Q_up[i, j]
            is_sig = (qv < 0.05)
            fc = cmap_r(norm_r(rv)) if is_sig else 'white'
            ec = 'white' if is_sig else '#D6DBE0'
            rect = mpl.patches.Rectangle((j - 0.5 + GAP, i - 0.5 - GAP), 1.0, 1.0,
                                         facecolor=fc, edgecolor=ec, linewidth=0.35)
            ax_m.add_patch(rect)
            if is_sig and abs(rv) >= 0.08:
                tc = 'white' if abs(rv) > 0.10 else '#111111'
                ax_m.text(j + GAP, i - GAP, f'{rv:+.2f}'.replace('0.', '.'),
                          ha='center', va='center', fontsize=4.1, color=tc)
    ax_m.set_xticks(np.arange(8) - GAP)
    ax_m.set_xticklabels(NET_NAMES, rotation=45, ha='right', fontsize=5.2)
    ax_m.set_yticks(np.arange(8) + GAP)
    ax_m.set_yticklabels(NET_NAMES if show_y else [], fontsize=5.2)
    for sp in ['top', 'right']:
        ax_m.spines[sp].set_visible(False)
    for sp in ['bottom', 'left']:
        ax_m.spines[sp].set_visible(True); ax_m.spines[sp].set_linewidth(0.5)
    ax_m.set_title(ttl_m, fontsize=6.6, pad=4, color=col_m, fontweight='bold')

draw_split_offset_heatmap(ax_b1, mat_comp_base, q_comp_base, mat_comp_sens, q_comp_sens, r'Competitive $|W^-|$', COL_COMP, True)
draw_split_offset_heatmap(ax_b2, mat_coop_base, q_coop_base, mat_coop_sens, q_coop_sens, r'Cooperative $W^+$',   COL_COOP, False)

# Exact height-matched colorbar right beside ax_b2 + white 'n.s.' swatch below colorbar
bb1 = ax_b1.get_position(); bb2 = ax_b2.get_position()
cax_b = fig.add_axes([bb2.x1 + 0.008, bb2.y0 + 0.022, 0.011, bb2.height - 0.022])
sm_b = ScalarMappable(cmap=cmap_r, norm=norm_r); sm_b.set_array([])
cb_b = fig.colorbar(sm_b, cax=cax_b)
cb_b.ax.tick_params(labelsize=5.1, length=2, pad=1.5)
cb_b.set_label('Age partial $r$ (FDR $q<0.05$)', fontsize=5.4)
# White swatch for n.s. (FDR q >= 0.05) aligned right under colorbar
ns_ax = fig.add_axes([bb2.x1 + 0.008, bb2.y0, 0.011, 0.012])
ns_ax.set_xlim(0, 1); ns_ax.set_ylim(0, 1); ns_ax.set_xticks([]); ns_ax.set_yticks([])
ns_ax.add_patch(mpl.patches.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#B0B8C0', lw=0.6))
ns_ax.text(1.35, 0.5, 'n.s.', va='center', ha='left', fontsize=5.0, color='#444444')
for sp in ns_ax.spines.values(): sp.set_visible(False)

fig.text(0.5 * (bb1.x0 + bb2.x1), bb1.y1 + 0.022,
         r'Lower-left: Base | Upper-right: +SC/FC (BH-FDR $q<0.05$; labels: $|r|\geq 0.08$)',
         ha='center', va='bottom', fontsize=5.1, color='#444444')
fig.text(bb1.x0 - 0.055, bb1.y1 + 0.023, 'b', fontsize=9.5, fontweight='bold', ha='left', va='bottom')

# --- Panel c: Aging Trajectories by 8 Functional Networks (height-matched to Panel b!) ---
ax_c_net = fig.add_subplot(gs_r2[1])
bbc = ax_c_net.get_position()
# Match exact vertical height & baseline of Panel b so Row 2 is 100% visually balanced!
ax_c_net.set_position([bbc.x0 + 0.025, bb1.y0, bbc.width - 0.015, bb1.height])

# Plot in descending order of decline so legend reads cleanly from steepest to shallowest
n8_sorted = n8_df.sort_values('end_z80', ascending=True).reset_index(drop=True)
col_map = dict(zip(NET_NAMES, NET_COLS))
for _, r in n8_sorted.iterrows():
    nm = r['network']
    lw_n = 1.65 if nm in ('FPN', 'DMN', 'SN') else 1.15
    ax_c_net.plot(age_g, curves[f'net_{nm}_curve'], color=col_map[nm], lw=lw_n, alpha=0.92,
                  label=f"{nm} ($r={r['r_base']:+.2f}$)")
ax_c_net.axhline(0, color='#888888', ls=':', lw=0.6)
ax_c_net.set_xlim(46, 81)
ax_c_net.set_xlabel('Age (yr)')
ax_c_net.set_ylabel('Network $|W^-|$ change\n(s.d. relative to age 50)')
ax_c_net.set_title('Aging trajectories by functional network', fontsize=6.6, pad=5)
ax_c_net.legend(loc='lower left', ncol=2, fontsize=4.9, columnspacing=0.7, handlelength=1.2, handletextpad=0.35)
plabel(ax_c_net, 'c', dx=-0.22, dy=1.08)

# ==============================================================================
# ROW 3: Panels d (Distance), e (S-A Axis), and f (Cross-Sec vs Longitudinal) SIDE-BY-SIDE!
# ==============================================================================
gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_main[2], width_ratios=[1.0, 1.0, 1.20], wspace=0.68)

# --- Panel c: 10 Physical Distance Bins (MNI mm) ---
gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r3[0], width_ratios=[1.0, 0.055], wspace=0.06)
ax_c = fig.add_subplot(gs_c[0])
cmap_d = plt.cm.viridis_r
norm_d = Normalize(vmin=d_df['mm_mid'].min(), vmax=d_df['mm_mid'].max())

for _, row in d_df.iterrows():
    k = int(row['bin'])
    col_c = cmap_d(norm_d(row['mm_mid']))
    ax_c.plot(age_g, curves[f'dist{k:02d}_curve'], color=col_c, lw=1.25, alpha=0.92)

ax_c.axhline(0, color='#888888', ls=':', lw=0.6)
ax_c.set_xlim(46, 81)
ax_c.set_xlabel('Age (yr)')
ax_c.set_ylabel('Competitive $|W^-|$ change\n(s.d. relative to age 50)')
ax_c.set_title('Aging across 10 physical distance deciles', fontsize=6.8, pad=4)
ax_c.text(0.04, 0.06,
          f"Short (2–32 mm): $r={d_df.iloc[0]['r_base']:+.3f}$\nLong (113–158 mm): $r={d_df.iloc[-1]['r_base']:+.3f}$",
          transform=ax_c.transAxes, fontsize=5.4, va='bottom', ha='left',
          bbox=dict(boxstyle='round,pad=0.22', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))
cax_c = fig.add_subplot(gs_c[1])
sm_c = ScalarMappable(cmap=cmap_d, norm=norm_d); sm_c.set_array([])
cb_c = fig.colorbar(sm_c, cax=cax_c)
cb_c.ax.tick_params(labelsize=5.3, length=2, pad=1.5)
cb_c.set_label('Edge length (mm)', fontsize=5.8)
plabel(ax_c, 'd', dx=-0.20, dy=1.06)

# --- Panel d: 10 Official Sydnor (2021) S-A Axis Bins ---
gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r3[1], width_ratios=[1.0, 0.055], wspace=0.06)
ax_d = fig.add_subplot(gs_d[0])
cmap_s = plt.cm.coolwarm
norm_s = Normalize(vmin=1, vmax=10)

for _, row in sa_df.iterrows():
    k = int(row['bin'])
    col_s = cmap_s(norm_s(k))
    ax_d.plot(age_g, curves[f'sa{k:02d}_curve'], color=col_s, lw=1.25, alpha=0.92)

ax_d.axhline(0, color='#888888', ls=':', lw=0.6)
ax_d.set_xlim(46, 81)
ax_d.set_xlabel('Age (yr)')
ax_d.set_ylabel('Node competitive $|W^-|$ change\n(s.d. relative to age 50)')
ax_d.set_title('Aging across 10 cortical S–A hierarchy deciles', fontsize=6.8, pad=4)
ax_d.text(0.04, 0.06,
          f"Bin 1 (Sensory): $r={sa_df.iloc[0]['r_base']:+.3f}$\nBin 9–10 (Assoc.): $r={sa_df.iloc[8]['r_base']:+.3f}$",
          transform=ax_d.transAxes, fontsize=5.4, va='bottom', ha='left',
          bbox=dict(boxstyle='round,pad=0.22', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))
cax_d = fig.add_subplot(gs_d[1])
sm_d = ScalarMappable(cmap=cmap_s, norm=norm_s); sm_d.set_array([])
cb_d = fig.colorbar(sm_d, cax=cax_d, ticks=[1, 5, 10])
cb_d.ax.set_yticklabels(['1\n(Sens.)', '5', '10\n(Assoc.)'], fontsize=5.1)
cb_d.ax.tick_params(length=2, pad=1.5)
cb_d.set_label('S–A axis decile', fontsize=5.8)
plabel(ax_d, 'e', dx=-0.22, dy=1.06)

# --- Panel f: Cross-Sectional (N=36,521) vs Exact-Date Longitudinal (N=2,494) ---
rev_new = pd.read_csv('/path/to/Lifespan_GEC/full_cohort_data/review_revisions/Rev11_Longitudinal_ExactDate_Models.csv').set_index(['trait', 'model'])
cross_ci = pd.read_csv('/path/to/Lifespan_GEC/full_cohort_data/review_revisions/Rev12_CrossSectional_CI.csv').set_index('trait')
ax_f = fig.add_subplot(gs_r3[2])
pos = ax_f.get_position()
ax_f.set_position([pos.x0, pos.y0, pos.width, pos.height - 0.015])
show_order = [
    ('Cortex Comp |W-|', 'Cortex_Comp_W', r'Cortex $|W^-|$'),
    ('Inter/Intra', 'Inter_vs_Intra_Comp', 'Inter/Intra'),
    ('FPN–DMN |W-|', 'blk_FPN_DMN_comp_w', 'FPN–DMN'),
    ('DAN–DMN |W-|', 'blk_DAN_DMN_comp_w', 'DAN–DMN'),
    ('Cortex W+ (Comp model)', 'Coop_Control_W', r'$W^+$ (Comp)'),
    ('Cortex W+ (Coop-only)', 'CoopModel_W', r'$W^+$ (Coop)'),
]
y_f = np.arange(len(show_order))
ax_f.axvline(0.0, color='#555555', ls='--', lw=0.75, zorder=1)
for i in range(len(show_order)):
    if i % 2 == 1:
        ax_f.axhspan(i - 0.45, i + 0.45, color='#F4F6F8', zorder=0, lw=0)
ax_f.axhline(2.5, color='#CCCCCC', lw=0.7, ls='-')

for i, (_, metric, _) in enumerate(show_order):
    c = cross_ci.loc[metric]
    ax_f.errorbar(c.beta, i - 0.30, xerr=[[c.beta-c.ci_low], [c.ci_high-c.beta]],
                  fmt='o', ms=3.3, color='#1F5A99', elinewidth=.8, capsize=1,
                  label='CS ($N=36.5$k)' if i == 0 else None, zorder=4)
    for model, offset, color, marker, label in [
        ('unadjusted', -0.10, '#888888', 's', 'Long. unadjusted'),
        ('quality_zero', 0.10, '#C84B31', 's', 'Long. quality'),
        ('quality_plus_fit_sc_zero', 0.30, '#8B538C', 'D', 'Long. + fit/SC'),
    ]:
        v = rev_new.loc[(metric, model)]
        ax_f.errorbar(v.beta, i + offset, xerr=[[v.beta-v.ci_low], [v.ci_high-v.beta]],
                      fmt=marker, color=color, mfc=color if v.q_8_traits < .05 else 'white',
                      mec=color, mew=.75, ms=3.2, elinewidth=.8, capsize=1,
                      label=label if i == 0 else None, zorder=4)

ax_f.set_yticks(y_f)
ax_f.set_yticklabels([x[2] for x in show_order], fontsize=5.8)
ax_f.invert_yaxis()
ax_f.set_xlim(-1.15, 0.35)
ax_f.set_xticks([-1.0, -0.5, 0.0])
ax_f.set_xlabel('SD / decade; 95% CI; filled: long. $q<.05$', fontsize=6.0)
ax_f.set_title('Cross-sectional vs longitudinal', fontsize=6.5, y=1.16, pad=0)
model_handles = [
    Line2D([], [], marker='o', color='#1F5A99', linestyle='none', markersize=3, label='CS'),
    Line2D([], [], marker='s', color='#C84B31', linestyle='none', markersize=3, label='Quality'),
    Line2D([], [], marker='s', color='#888888', linestyle='none', markersize=3, label='Unadjusted'),
    Line2D([], [], marker='D', color='#8B538C', linestyle='none', markersize=3, label='+ fit/SC'),
]
significance_handles = [
    Line2D([], [], marker='s', color='#555555', markerfacecolor='#555555', linestyle='none', markersize=3, label='$q<.05$'),
    Line2D([], [], marker='s', color='#555555', markerfacecolor='white', linestyle='none', markersize=3, label='$q\\geq.05$'),
]
model_legend = ax_f.legend(handles=model_handles, loc='lower left', bbox_to_anchor=(0.0, 1.005),
                            ncol=2, fontsize=4.8, frameon=False, handlelength=.8,
                            columnspacing=.9, handletextpad=.4, borderaxespad=0)
ax_f.add_artist(model_legend)
ax_f.legend(handles=significance_handles, loc='lower right', bbox_to_anchor=(1.0, 1.005),
              ncol=1, fontsize=4.8, frameon=False, handlelength=.8,
              handletextpad=.2, borderaxespad=0)
plabel(ax_f, 'f', dx=-0.34, dy=1.10)

out_base = f'{OUT}/Figure3_Lifespan_Trajectories_Longitudinal'
fig.savefig(out_base + '.pdf', dpi=300)
fig.savefig(out_base + '.svg', dpi=300)
fig.savefig(out_base + '.png', dpi=300)
plt.close(fig)
print(f'Saved Figure 3 to:\n  {out_base}.pdf\n  {out_base}.svg\n  {out_base}.png')
