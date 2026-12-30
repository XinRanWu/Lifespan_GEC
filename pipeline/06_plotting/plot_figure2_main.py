#!/usr/bin/env python3
"""
Generate publication-grade Figure 2: Model Validation, Connectome Architecture & Molecular Decoding.
Full UKB Cohort (Inst2 N = 36,521; Longitudinal Inst2<->Inst3 N = 2,494).
Exports editable PDF (fonttype 42), SVG, and 300-DPI PNG at Nature double-column width (180 mm).
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import ttest_rel, gaussian_kde
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from nilearn import plotting

# Nature typography & vector export contract
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 7.0,
    'axes.titlesize': 7.5,
    'axes.labelsize': 7.0,
    'xtick.labelsize': 6.0,
    'ytick.labelsize': 6.0,
    'legend.fontsize': 6.0,
    'axes.linewidth': 0.7,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

STEP1_DIR = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
OUT_DIR   = '/path/to/Lifespan_GEC/full_cohort_data/fig2_outputs'
SURF_DIR  = '/path/to/UKBiobank/atlas/fsLR32k'
os.makedirs(OUT_DIR, exist_ok=True)

# Unified restrained palette
COL_COMP = '#1F5A99'   # Steel blue (Competitive |W-|)
COL_COOP = '#C85A32'   # Muted terracotta (Cooperative W+)
COL_FC   = '#6E7781'   # Slate grey (Empirical FC)
COL_FBC  = '#2A9D8F'   # Muted teal (Structural FBC)
NET_NAMES = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN', 'Sub']
NET_COLS  = ['#781286', '#4682B4', '#00760E', '#C43AFA', '#C4A000', '#E69422', '#CD3E4E', '#555555']

# 1. Load data
df2 = pd.read_csv(os.path.join(STEP1_DIR, 'ukb_gec_features_inst2.csv'),
                  usecols=['eid', 'r_comp', 'r_coop'])
fp_df = pd.read_csv(os.path.join(STEP1_DIR, 'ukb_gec_longitudinal_fingerprint.csv'))
bfp_df = pd.read_csv(os.path.join(STEP1_DIR, 'ukb_gec_baseline_fc_fingerprint.csv')).set_index('comparison')
gm = np.load(os.path.join(STEP1_DIR, 'ukb_gec_group_matrices.npz'), allow_pickle=True)
nm_df = pd.read_csv(os.path.join(OUT_DIR, 'table_s5_neuromaps_decoding.csv'))

G_pos = gm['GEC_comp_pos'].astype(np.float64)
G_neg = gm['GEC_comp_neg'].astype(np.float64)
yeo7  = gm['yeo7'].astype(int)
net8  = gm['net8'].astype(int)
coords360 = gm['coords360'].astype(np.float64)

# Glasser-360 fsLR-32k surface mapping
hcp = sio.loadmat('/path/to/UKBiobank/atlas/HCPMMP_atlas_info.mat', simplify_cells=True)
g_labels = hcp['glasser2016'].astype(int)
lbl_L, lbl_R = g_labels[:32492], g_labels[32492:]
mesh_L = os.path.join(SURF_DIR, 'tpl-fsLR_den-32k_hemi-L_inflated.surf.gii')
mesh_R = os.path.join(SURF_DIR, 'tpl-fsLR_den-32k_hemi-R_inflated.surf.gii')

def parcel_to_surf(vals360):
    sL = np.full(32492, np.nan, dtype=float)
    sR = np.full(32492, np.nan, dtype=float)
    sL[lbl_L > 0] = vals360[lbl_L[lbl_L > 0] - 1]
    sR[lbl_R > 0] = vals360[lbl_R[lbl_R > 0] - 1]
    return sL, sR

# Build figure: 180 mm x 232 mm (Nature double-column, enlarged Row 3 for 3D brains)
fig = plt.figure(figsize=(7.09, 9.15), dpi=300, facecolor='white')

# Outer 4-row vertical layout with generous whitespace
gs_main = gridspec.GridSpec(
    4, 1, figure=fig,
    height_ratios=[1.12, 1.25, 1.98, 1.38],
    hspace=0.38,
    left=0.075, right=0.955, top=0.965, bottom=0.095
)

def add_panel_label(ax, letter, dx=-0.12, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes,
            fontsize=9.5, fontweight='bold', va='bottom', ha='left', color='black')

# ==============================================================================
# ROW 1: Panel a (Model fit histograms) & Panel b (2.5-yr Fingerprinting)
# ==============================================================================
gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[0], width_ratios=[1.15, 1.0], wspace=0.30)

# --- Panel a: r_comp vs r_coop ---
ax_a = fig.add_subplot(gs_r1[0])
rc = df2['r_comp'].to_numpy(dtype=float)
rp = df2['r_coop'].to_numpy(dtype=float)
t_stat, p_val = ttest_rel(rc, rp)
diff = rc - rp
dz = diff.mean() / diff.std(ddof=1)
win_pct = 100.0 * np.mean(rc > rp)

bins = np.linspace(0.05, 0.92, 55)
ax_a.hist(rp, bins=bins, density=True, color=COL_COOP, alpha=0.28, edgecolor='none')
ax_a.hist(rc, bins=bins, density=True, color=COL_COMP, alpha=0.32, edgecolor='none')
xs = np.linspace(0.05, 0.92, 300)
ax_a.plot(xs, gaussian_kde(rp)(xs), color=COL_COOP, lw=1.3, label=f'Cooperative-only (r = {rp.mean():.3f})')
ax_a.plot(xs, gaussian_kde(rc)(xs), color=COL_COMP, lw=1.4, label=f'Competitive + Coop (r = {rc.mean():.3f})')
ax_a.axvline(rp.mean(), color=COL_COOP, ls='--', lw=0.8, alpha=0.85)
ax_a.axvline(rc.mean(), color=COL_COMP, ls='--', lw=0.8, alpha=0.85)
ax_a.set_xlim(0.08, 0.90)
ax_a.set_xlabel('Empirical–simulated FC correlation (r)')
ax_a.set_ylabel('Density')
ax_a.set_title('Whole-brain model fit (N = 36,521)', pad=4)
ax_a.legend(loc='upper left', handlelength=1.4, borderaxespad=0.3)
ax_a.text(0.03, 0.54, f'Win rate: {win_pct:.1f}%\nPaired $d_z$ = {dz:.2f}\n$p < 10^{{-300}}$',
          transform=ax_a.transAxes, fontsize=6.0, va='top', ha='left',
          bbox=dict(boxstyle='round,pad=0.25', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))
add_panel_label(ax_a, 'a', dx=-0.13, dy=1.04)

# --- Panel b: Baseline Model Fingerprinting (N=36,521) + 2.5-yr Longitudinal (N=2,494) ---
gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r1[1], wspace=0.14)
ax_b1 = fig.add_subplot(gs_b[0])
ax_b2 = fig.add_subplot(gs_b[1])

fp_sub = fp_df.set_index('modality')
b_items = [
    ('FC_sim (Comp)\n→ FC_emp', bfp_df.loc['Baseline_FCsim_comp_to_FCemp_36k', 'top1_acc']*100, bfp_df.loc['Baseline_FCsim_comp_to_FCemp_36k', 'i_diff'], COL_COMP),
    ('FC_sim (Coop)\n→ FC_emp', bfp_df.loc['Baseline_FCsim_coop_to_FCemp_36k', 'top1_acc']*100, bfp_df.loc['Baseline_FCsim_coop_to_FCemp_36k', 'i_diff'], COL_COOP),
    ('FBC (SC)\n2.3-yr',         fp_sub.loc['FBC', 'acc_mean']*100,                             fp_sub.loc['FBC', 'i_diff'],                             COL_FBC),
    ('GEC (Comp)\n2.3-yr',       fp_sub.loc['GEC_comp', 'acc_mean']*100,                        fp_sub.loc['GEC_comp', 'i_diff'],                        COL_COMP),
    ('Static FC\n2.3-yr',        fp_sub.loc['FC_emp', 'acc_mean']*100,                          fp_sub.loc['FC_emp', 'i_diff'],                          COL_FC),
]
# Add a clean gap between Baseline (N=36,521) and Longitudinal (N=2,494)
y_pos = np.array([0.0, 0.92, 2.65, 3.57, 4.49])
labels_m = [x[0] for x in b_items]
accs     = [x[1] for x in b_items]
idiffs   = [x[2] for x in b_items]
cols_m   = [x[3] for x in b_items]

ax_b1.barh(y_pos, accs, height=0.60, color=cols_m, alpha=0.88, edgecolor='none')
for yi, v in zip(y_pos, accs):
    ax_b1.text(v + 1.8, yi, f'{v:.1f}%', va='center', ha='left', fontsize=5.6, color='#222222')
ax_b1.axhline(1.78, color='#BBBBBB', ls=':', lw=0.7)
ax_b1.text(116, 1.66, 'Baseline (N = 36,521)', ha='right', va='bottom', fontsize=5.1, color='#555555', style='italic')
ax_b1.text(116, 1.92, 'Longitudinal (N = 2,494)', ha='right', va='top', fontsize=5.1, color='#555555', style='italic')
ax_b1.set_yticks(y_pos)
ax_b1.set_yticklabels(labels_m, fontsize=5.4)
ax_b1.invert_yaxis()
ax_b1.set_xlim(0, 118)
ax_b1.set_xlabel('Top-1 accuracy (%)')
ax_b1.set_title('Individual fingerprinting', pad=4)

ax_b2.barh(y_pos, idiffs, height=0.60, color=cols_m, alpha=0.88, edgecolor='none')
for yi, v in zip(y_pos, idiffs):
    ax_b2.text(v + 0.7, yi, f'{v:.1f}%', va='center', ha='left', fontsize=5.6, color='#222222')
ax_b2.axhline(1.78, color='#BBBBBB', ls=':', lw=0.7)
ax_b2.set_yticks(y_pos)
ax_b2.set_yticklabels([])
ax_b2.invert_yaxis()
ax_b2.set_xlim(0, 42)
ax_b2.set_xlabel(r'Identifiability ($I_{\mathrm{diff}}$, %)')
ax_b2.set_title('Self vs others margin', pad=4)
add_panel_label(ax_b1, 'b', dx=-0.34, dy=1.04)

# ==============================================================================
# ROW 2: Panel c (Group 376x376 split matrix + 8x8 Coop & Comp matrices)
# ==============================================================================
gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_main[1], width_ratios=[1.15, 1.0, 1.0], wspace=0.28)

# --- c1: Split 376x376 matrix (Upper = Coop W+, Lower = Comp |W-|) ---
ax_c1 = fig.add_subplot(gs_r2[0])
sort_idx = np.argsort(net8, kind='stable')
Gp_s = G_pos[np.ix_(sort_idx, sort_idx)]
Gn_s = G_neg[np.ix_(sort_idx, sort_idx)]
net8_s = net8[sort_idx]

# Normalize each triangle to [0, 1] for crisp dual-colormap rendering
v_p99 = np.percentile(Gp_s[Gp_s > 0], 98.5)
v_n99 = np.percentile(Gn_s[Gn_s > 0], 98.5)
cmap_p = plt.cm.YlOrRd
cmap_n = plt.cm.PuBu

rgb = np.ones((376, 376, 3), dtype=float)
iu = np.triu_indices(376, 1)
il = np.tril_indices(376, -1)
rgb[iu] = cmap_p(np.clip(Gp_s[iu] / v_p99, 0, 1))[:, :3]
rgb[il] = cmap_n(np.clip(Gn_s[il] / v_n99, 0, 1))[:, :3]
np.fill_diagonal(rgb[:, :, 0], 0.92); np.fill_diagonal(rgb[:, :, 1], 0.92); np.fill_diagonal(rgb[:, :, 2], 0.92)

ax_c1.imshow(rgb, aspect='equal', interpolation='nearest')
# Draw crisp Yeo-7 + Sub network module boundaries (dark slate, clearly visible on light background)
bounds = [np.where(net8_s == k)[0][-1] + 0.5 for k in range(8)]
for b in bounds[:-1]:
    ax_c1.axhline(b, color='#444444', lw=0.45, alpha=0.65)
    ax_c1.axvline(b, color='#444444', lw=0.45, alpha=0.65)
# Diagonal separator between Upper (W+) and Lower (|W-|)
ax_c1.plot([-0.5, 375.5], [-0.5, 375.5], color='#333333', lw=0.55, alpha=0.75)
# Color bar strips along top/left edges for immediate Yeo-7 + Sub module identification
starts = [0] + [int(b + 0.5) for b in bounds[:-1]]
ends   = [int(b + 0.5) for b in bounds]
for k, (st, en) in enumerate(zip(starts, ends)):
    ax_c1.plot([st, en], [-6, -6], color=NET_COLS[k], lw=2.2, solid_capstyle='butt', clip_on=False)
    ax_c1.plot([-6, -6], [st, en], color=NET_COLS[k], lw=2.2, solid_capstyle='butt', clip_on=False)
# Strictly lock limits to exact 376x376 matrix bounds (prevents matplotlib auto-padding frame!)
ax_c1.set_xlim(-0.5, 375.5)
ax_c1.set_ylim(375.5, -0.5)
# Network midpoints as ticks
mids = [np.mean(np.where(net8_s == k)[0]) for k in range(8)]
ax_c1.set_xticks(mids); ax_c1.set_xticklabels(NET_NAMES, rotation=45, ha='right', fontsize=5.5)
ax_c1.set_yticks(mids); ax_c1.set_yticklabels(NET_NAMES, fontsize=5.5)
ax_c1.tick_params(axis='both', pad=4)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_c1.spines[sp].set_visible(True); ax_c1.spines[sp].set_linewidth(0.5)
ax_c1.set_title('376×376 GEC (Upper: W+ | Lower: |W−|)', fontsize=6.5, pad=8)
add_panel_label(ax_c1, 'c', dx=-0.22, dy=1.05)

# --- c2 & c3: 8x8 Network-average matrices (Coop W+ vs Comp |W-|) ---
mat8_p = np.zeros((8, 8))
mat8_n = np.zeros((8, 8))
off376 = ~np.eye(376, dtype=bool)
for a in range(8):
    ia = (net8 == a)
    for b in range(8):
        ib = (net8 == b)
        m = np.outer(ia, ib) & off376
        mat8_p[a, b] = G_pos[m].mean() * 1e3
        mat8_n[a, b] = G_neg[m].mean() * 1e3
# Symmetrize for clean display
mat8_p = 0.5 * (mat8_p + mat8_p.T)
mat8_n = 0.5 * (mat8_n + mat8_n.T)

ax_c2 = fig.add_subplot(gs_r2[1])
im2 = ax_c2.imshow(mat8_p, cmap='YlOrRd', aspect='equal', vmin=0, vmax=np.percentile(mat8_p, 98))
ax_c2.set_xticks(range(8)); ax_c2.set_xticklabels(NET_NAMES, rotation=45, ha='right', fontsize=5.5)
ax_c2.set_yticks(range(8)); ax_c2.set_yticklabels(NET_NAMES, fontsize=5.5)
ax_c2.set_title(r'Cooperative $W^+$ ($\times 10^{-3}$)', fontsize=6.8, pad=4, color=COL_COOP, fontweight='bold')
cb2 = fig.colorbar(im2, ax=ax_c2, fraction=0.046, pad=0.04)
cb2.ax.tick_params(labelsize=5.5)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_c2.spines[sp].set_visible(True); ax_c2.spines[sp].set_linewidth(0.5)

ax_c3 = fig.add_subplot(gs_r2[2])
im3 = ax_c3.imshow(mat8_n, cmap='PuBu', aspect='equal', vmin=0, vmax=np.max(mat8_n))
ax_c3.set_xticks(range(8)); ax_c3.set_xticklabels(NET_NAMES, rotation=45, ha='right', fontsize=5.5)
ax_c3.set_yticks(range(8)); ax_c3.set_yticklabels(NET_NAMES, fontsize=5.5)
ax_c3.set_title(r'Competitive $|W^-|$ ($\times 10^{-3}$)', fontsize=6.8, pad=4, color=COL_COMP, fontweight='bold')
cb3 = fig.colorbar(im3, ax=ax_c3, fraction=0.046, pad=0.04)
cb3.ax.tick_params(labelsize=5.5)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_c3.spines[sp].set_visible(True); ax_c3.spines[sp].set_linewidth(0.5)

# ==============================================================================
# ROW 3: Panel d (3D Glass-brain connectomes) & Panel e (3D Cortical surfaces)
# ==============================================================================
gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[2], width_ratios=[0.92, 1.48], wspace=0.08)

# --- Panel d: Top 150 Cooperative vs Top 150 Competitive edges (glass brain) ---
gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_r3[0], hspace=0.16)
ax_d1 = fig.add_subplot(gs_d[0])
ax_d2 = fig.add_subplot(gs_d[1])

Gp_sym = 0.5 * (G_pos[:360, :360] + G_pos[:360, :360].T)
Gn_sym = 0.5 * (G_neg[:360, :360] + G_neg[:360, :360].T)
np.fill_diagonal(Gp_sym, 0.0); np.fill_diagonal(Gn_sym, 0.0)
iu360 = np.triu_indices(360, 1)

def top_k_sub(M, k=150):
    vals = M[iu360]
    thr = np.sort(vals)[-k]
    out = np.where(M >= thr, M, 0.0)
    active = (out.sum(axis=0) > 0)
    return out[np.ix_(active, active)], coords360[active], [NET_COLS[y - 1] for y in yeo7[active]]

def thin_glass_brain(disp, lw=0.55, color='#555555', alpha=0.65):
    for cut_ax in disp.axes.values():
        ax = cut_ax.ax
        for p in ax.patches:
            p.set_linewidth(lw)
            p.set_edgecolor(color)
            p.set_alpha(alpha)
        for col in ax.collections:
            # Nilearn glass-brain outlines may be LineCollections/PathCollections
            if hasattr(col, 'get_linewidths') and len(col.get_edgecolors()) > 0:
                ec = col.get_edgecolors()
                if np.all(ec[:, :3] < 0.35):
                    col.set_linewidth(lw)
                    col.set_edgecolor(color)
                    col.set_alpha(alpha)
        for line in ax.lines:
            c = line.get_color()
            if c in ('k', 'black', '#000000', (0.0, 0.0, 0.0, 1.0), '0.5', '#555555'):
                line.set_linewidth(lw)
                line.set_color(color)
                line.set_alpha(alpha)

mp_sub, cp_sub, col_p_sub = top_k_sub(Gp_sym, 150)
mn_sub, cn_sub, col_n_sub = top_k_sub(Gn_sym, 150)

disp1 = plotting.plot_connectome(
    mp_sub, cp_sub, node_color=col_p_sub, node_size=3.5,
    edge_cmap='YlOrRd', display_mode='lzr', colorbar=False, axes=ax_d1,
    edge_kwargs={'linewidth': 0.95, 'alpha': 0.85}
)
thin_glass_brain(disp1)
ax_d1.set_title(r'Top 150 Cooperative edges ($W^+$)', fontsize=6.6, color=COL_COOP, fontweight='bold', pad=2)
add_panel_label(ax_d1, 'd', dx=-0.06, dy=1.05)

disp2 = plotting.plot_connectome(
    mn_sub, cn_sub, node_color=col_n_sub, node_size=3.5,
    edge_cmap='PuBu', display_mode='lzr', colorbar=False, axes=ax_d2,
    edge_kwargs={'linewidth': 0.95, 'alpha': 0.85}
)
thin_glass_brain(disp2)
ax_d2.set_title(r'Top 150 Competitive edges ($|W^-|$)', fontsize=6.6, color=COL_COMP, fontweight='bold', pad=2)

# --- Panel e: 3D Cortical surface enrichment (enlarged 2 rows x 4 views + spacer + dedicated colorbars) ---
gs_e = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=gs_r3[1],
                                        width_ratios=[1, 1, 1, 1, 0.24, 0.08], hspace=0.06, wspace=-0.10)
comp_node = 0.5 * (G_neg[:360, :360].sum(axis=0) + G_neg[:360, :360].sum(axis=1)) / 359.0 * 1e3
coop_node = 0.5 * (G_pos[:360, :360].sum(axis=0) + G_pos[:360, :360].sum(axis=1)) / 359.0 * 1e3

surf_specs = [
    (coop_node, r'Cooperative node enrichment ($\times 10^{-3}$)', 'YlOrRd', COL_COOP,
     float(np.percentile(coop_node, 5)), float(np.percentile(coop_node, 98))),
    (comp_node, r'Competitive node enrichment ($\times 10^{-3}$)', 'PuBu', COL_COMP,
     float(np.percentile(comp_node, 5)), float(np.percentile(comp_node, 98))),
]
views = [('left', mesh_L, 'lateral'), ('left', mesh_L, 'medial'),
         ('right', mesh_R, 'lateral'), ('right', mesh_R, 'medial')]

for r_i, (vals, title_s, cmap_s, col_s, vmin_s, vmax_s) in enumerate(surf_specs):
    sL, sR = parcel_to_surf(vals)
    row_axes = []
    for c_i, (hemi, mesh_fp, view_s) in enumerate(views):
        ax_s = fig.add_subplot(gs_e[r_i, c_i], projection='3d')
        ax_s.set_facecolor('none')
        sdata = sL if hemi == 'left' else sR
        plotting.plot_surf_stat_map(
            mesh_fp, sdata, hemi=hemi, view=view_s, cmap=cmap_s,
            vmin=vmin_s, vmax=vmax_s, colorbar=False, axes=ax_s,
            bg_map=None, darkness=0.55
        )
        ax_s.set_facecolor('none')
        ax_s.dist = 5.0
        row_axes.append(ax_s)
        if r_i == 0 and c_i == 0:
            ax_s.text2D(-0.04, 1.05, 'e', transform=ax_s.transAxes,
                        fontsize=9.5, fontweight='bold', color='black', zorder=20)
    # Place crisp unclipped row title centered above the 4 surface panels
    bb0 = row_axes[0].get_position()
    bb3 = row_axes[3].get_position()
    xc = 0.5 * (bb0.x0 + bb3.x1)
    yt = bb0.y1 + 0.002
    fig.text(xc, yt, title_s, fontsize=6.5, fontweight='bold', color=col_s, ha='center', va='bottom')
    # Dedicated colorbar axis (column 5 after explicit spacer column 4 -> zero overlap!)
    cax = fig.add_subplot(gs_e[r_i, 5])
    sm = ScalarMappable(cmap=cmap_s, norm=Normalize(vmin=vmin_s, vmax=vmax_s))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=5.5, length=2, pad=1.5)
    cb.outline.set_linewidth(0.5)

# ==============================================================================
# ROW 4: Panel f (Neuromaps spatial decoding, 5,000 spins, BH-FDR)
# ==============================================================================
ax_f = fig.add_subplot(gs_main[3])
# Pull Panel f slightly inward horizontally so it balances cleanly under Rows 1-3
bbf = ax_f.get_position()
ax_f.set_position([bbf.x0 + 0.032, bbf.y0, bbf.width - 0.042, bbf.height])

# Select top 18 maps (sorted by r_comp descending) for clean, readable horizontal dumbbell/bar comparison
# Show all 22 maps or top 16 most informative? 18 fits cleanly horizontally with vertical bars or horizontal dumbbell!
# Actually vertical grouped lollipop across 20 maps fits full 180 mm width beautifully!
plot_nm = nm_df.copy().sort_values('r_comp', ascending=False).reset_index(drop=True)
x_idx = np.arange(len(plot_nm))

# Subtle connecting stems showing Comp vs Coop divergence
for i, r in plot_nm.iterrows():
    ax_f.plot([i, i], [r['r_coop'], r['r_comp']], color='#C5CDD5', lw=1.0, zorder=1)

# Plot Cooperative (squares) and Competitive (circles)
sig_c_fdr = plot_nm['q_spin_comp'] < 0.05
sig_c_nom = (plot_nm['p_spin_comp'] < 0.05) & (~sig_c_fdr)
sig_p_fdr = plot_nm['q_spin_coop'] < 0.05

ax_f.axhline(0, color='#444444', lw=0.7, ls='--', zorder=0)

# Cooperative points
ax_f.scatter(x_idx[~sig_p_fdr], plot_nm.loc[~sig_p_fdr, 'r_coop'], s=20, marker='s',
             facecolors='white', edgecolors=COL_COOP, linewidths=0.9, zorder=3, label=r'Coop $W^+$ (n.s.)')
ax_f.scatter(x_idx[sig_p_fdr], plot_nm.loc[sig_p_fdr, 'r_coop'], s=24, marker='s',
             facecolors=COL_COOP, edgecolors=COL_COOP, linewidths=0.7, zorder=4, label=r'Coop $W^+$ ($q_{\mathrm{spin}}<0.05$)')

# Competitive points
ax_f.scatter(x_idx[~sig_c_fdr], plot_nm.loc[~sig_c_fdr, 'r_comp'], s=22, marker='o',
             facecolors='white', edgecolors=COL_COMP, linewidths=1.0, zorder=3, label=r'Comp $|W^-|$ (n.s.)')
ax_f.scatter(x_idx[sig_c_fdr], plot_nm.loc[sig_c_fdr, 'r_comp'], s=28, marker='o',
             facecolors=COL_COMP, edgecolors=COL_COMP, linewidths=0.7, zorder=5, label=r'Comp $|W^-|$ ($q_{\mathrm{spin}}<0.05$)')

# Mark nominal p_spin < 0.05 for Competitive with subtle open dot marker/star
for i, r in plot_nm.iterrows():
    if r['q_spin_comp'] < 0.05:
        y_off = 0.065 if r['r_comp'] >= 0 else -0.075
        ax_f.text(i, r['r_comp'] + y_off, '*', ha='center', va='center', fontsize=8.5, fontweight='bold', color=COL_COMP)
    elif r['p_spin_comp'] < 0.05:
        y_off = 0.065 if r['r_comp'] >= 0 else -0.075
        ax_f.text(i, r['r_comp'] + y_off, '°', ha='center', va='center', fontsize=8.0, color=COL_COMP)

short_labels = [s.replace(' (Metabolism)', '').replace(' (Blood Flow)', '').replace(' (Synaptic Dens.)', '')
                 .replace(' (Noradrenaline)', '').replace(' (Opioid)', '').replace(' (nAChR)', '').replace(' (ACh)', '')
                for s in plot_nm['map_label']]
ax_f.set_xticks(x_idx)
ax_f.set_xticklabels(short_labels, rotation=40, ha='right', fontsize=5.8)
ax_f.set_ylim(-0.62, 0.56)
ax_f.set_ylabel('Spatial correlation ($r$)')
ax_f.set_title(r'Biological & neurotransmitter spatial decoding (neuromaps, 5,000 spins; * $q_{\mathrm{spin}}<0.05$, ° $p_{\mathrm{spin}}<0.05$)', pad=14)
ax_f.legend(loc='lower center', bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=5.6, columnspacing=1.1, handletextpad=0.3)
add_panel_label(ax_f, 'f', dx=-0.085, dy=1.08)

# Export editable PDF, SVG, and 300-DPI PNG
out_base = os.path.join(OUT_DIR, 'Figure2_ModelValidation_Architecture_Decoding')
fig.savefig(out_base + '.pdf', dpi=300)
fig.savefig(out_base + '.svg', dpi=300)
fig.savefig(out_base + '.png', dpi=300)
plt.close(fig)
print(f'Saved Figure 2 to:\n  {out_base}.pdf\n  {out_base}.svg\n  {out_base}.png')
