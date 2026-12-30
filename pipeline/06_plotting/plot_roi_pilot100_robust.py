#!/usr/bin/env python3
"""
Supplementary Figure S15: Robust N = 100 Exploratory 360-ROI Perturbation Diagnostics.
Narrowed Nature full-width layout (180 mm x 145 mm) with canonical Yeo-7 (2011) colors.
"""
import os, glob, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
import scipy.io as sio
from scipy.stats import spearmanr
from nilearn import plotting

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 7.5,
    'axes.titlesize': 8.0,
    'axes.labelsize': 7.3,
    'xtick.labelsize': 6.3,
    'ytick.labelsize': 6.3,
    'axes.linewidth': 0.7,
    'axes.spines.right': False,
    'axes.spines.top': False,
})

root = Path('/path/to/Lifespan_GEC/full_cohort_data/virtual_roi_pilot20')
f8_dir = Path('/path/to/Lifespan_GEC/full_cohort_data/fig8_outputs')
meta = np.load('/path/to/Lifespan_GEC/full_cohort_pipeline/atlas_meta_376.npz', allow_pickle=True)
roi_names = [str(x) for x in meta['roi_names'][:360]]
yeo7 = meta['yeo7'][:360]
net_names = {1: 'Vis', 2: 'SMN', 3: 'DAN', 4: 'SN', 5: 'Lim', 6: 'FPN', 7: 'DMN'}

# Canonical Yeo et al. (2011) 7-network color palette
YEO_COLS = {
    'Vis': '#781286',  # Purple
    'SMN': '#4682B4',  # Steel blue
    'DAN': '#00760E',  # Green
    'SN':  '#C43AFA',  # Violet / Magenta
    'Lim': '#D4E157',  # Pale lime (slightly darkened from #DCF8A4 for white-bg legibility)
    'FPN': '#E69422',  # Orange
    'DMN': '#CD3E4E',  # Red
}
YEO_EDGE = {k: ('#7E8A22' if k == 'Lim' else 'white') for k in YEO_COLS}

files = sorted(glob.glob(str(root / 'results' / '*.csv')))
all_df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
ok_df = all_df[all_df['status'] == 'ok'].copy()

g = ok_df.groupby(['eid', 'roi_index'], as_index=False).agg(
    delta=('delta_seg_assoc', 'mean'),
    delta_all=('delta_seg_all', 'mean'),
    delta_fc=('delta_fc_corr', 'mean'),
    capacity=('capacity', 'mean'),
)
g['roi_name'] = [roi_names[i] for i in g['roi_index']]
g['net'] = [net_names.get(int(yeo7[i]), str(yeo7[i])) for i in g['roi_index']]

g['z_rob'] = np.nan
for eid, idx in g.groupby('eid').groups.items():
    vals = g.loc[idx, 'delta'].to_numpy(float)
    ok = np.isfinite(vals)
    if ok.sum() > 20:
        med = np.median(vals[ok])
        mad = max(np.median(np.abs(vals[ok] - med)) * 1.4826, 1e-12)
        g.loc[idx, 'z_rob'] = np.clip((vals - med) / mad, -4.0, 4.0)

s = g.groupby(['roi_index', 'roi_name', 'net'], as_index=False).agg(
    n=('delta', 'count'),
    med_delta=('delta', 'median'),
    med_z=('z_rob', 'median'),
    pct_pos=('delta', lambda x: (x.dropna() > 0).mean() * 100.0),
    med_fc=('delta_fc', 'median'),
    med_cap=('capacity', 'median'),
)
s75 = s[s['n'] >= 75].copy()

eids = sorted(g['eid'].unique())
h1_z = g[g['eid'].isin(eids[:50])].groupby('roi_index')['z_rob'].median()
h2_z = g[g['eid'].isin(eids[50:])].groupby('roi_index')['z_rob'].median()
okh = h1_z.notna() & h2_z.notna()
r_sh = float(np.corrcoef(h1_z[okh], h2_z[okh])[0, 1])

rho_cap_gain = spearmanr(s75['med_cap'], s75['med_z'])

# Narrowed Nature full-width layout: 180 mm x 145 mm (7.09 x 5.71 in)
fig = plt.figure(figsize=(180 / 25.4, 145 / 25.4), dpi=300, facecolor='white')
gs_top = gridspec.GridSpec(1, 4, figure=fig, left=0.015, right=0.985, top=0.92, bottom=0.61, wspace=0.01)
gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.075, right=0.975, top=0.49, bottom=0.145,
                           width_ratios=[1.25, 1.00], wspace=0.30)

# Panel a: 4 cortical surface views
lab = sio.loadmat('/path/to/UKBiobank/atlas/HCPMMP_atlas_info.mat', simplify_cells=True)['glasser2016'].astype(int)
labels = {'left': lab[:32492], 'right': lab[32492:]}
surf = Path('/path/to/UKBiobank/atlas/fsLR32k')
v = np.full(360, np.nan)
v[s['roi_index']] = s['med_z']
v[s.loc[s['n'] < 75, 'roi_index']] = np.nan
lim = float(np.nanpercentile(np.abs(v), 98))

for i, (h, view) in enumerate([('left', 'lateral'), ('left', 'medial'), ('right', 'medial'), ('right', 'lateral')]):
    ax = fig.add_subplot(gs_top[0, i], projection='3d')
    a = np.full(32492, np.nan)
    m = labels[h] > 0
    a[m] = v[labels[h][m] - 1]
    plotting.plot_surf_stat_map(
        str(surf / f'tpl-fsLR_den-32k_hemi-{h[0].upper()}_inflated.surf.gii'),
        a, hemi=h, view=view, cmap='RdBu_r', vmin=-lim, vmax=lim,
        colorbar=False, axes=ax, darkness=None
    )
    ax.set_title(f'{h.title()} {view}', fontsize=7.6, pad=-2)

fig.text(0.018, 0.945, 'a', fontsize=10.5, fontweight='bold', va='top', ha='left')
cax = fig.add_axes([0.28, 0.575, 0.44, 0.017])
cb = fig.colorbar(cm.ScalarMappable(norm=plt.Normalize(-lim, lim), cmap='RdBu_r'),
                  cax=cax, orientation='horizontal')
cb.set_label(f'Group median within-subject robust z (ΔSim_Seg_Assoc; 50v50 split-half r = {r_sh:.2f})', fontsize=6.8)
cb.ax.tick_params(labelsize=6.2)

# Panel b: 100 subjects x Top 20 ROIs heatmap (cleaner & less cramped when narrowed!)
ax_hm = fig.add_subplot(gs_bot[0, 0])
top20 = s75.sort_values('med_z', ascending=False).head(20)
piv = g[g['roi_index'].isin(top20['roi_index'])].pivot(index='eid', columns='roi_index', values='z_rob').reindex(columns=top20['roi_index'])
piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]

cmap_h = plt.cm.RdBu_r.copy()
cmap_h.set_bad('#F1F5F9')
im = ax_hm.imshow(piv.to_numpy(), aspect='auto', cmap=cmap_h, vmin=-2.8, vmax=2.8)
ax_hm.set_xticks(range(len(top20)))
ax_hm.set_xticklabels([f"{r['roi_name'].replace('_ROI','')} ({r['net']})" for _, r in top20.iterrows()],
                      rotation=60, ha='right', fontsize=5.6)
ax_hm.set_yticks([0, 24, 49, 74, 99])
ax_hm.set_yticklabels(['S01', 'S25', 'S50', 'S75', 'S100'], fontsize=6.0)
ax_hm.set_ylabel('100 older adults (sorted)', fontsize=7.2)
ax_hm.set_title('Individual consistency: top 20 ROIs', fontsize=7.8, fontweight='bold', pad=5)
ax_hm.text(-0.18, 1.09, 'b', transform=ax_hm.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')
cb2 = fig.colorbar(im, ax=ax_hm, fraction=0.036, pad=0.02)
cb2.set_label('Within-subject z', fontsize=6.4)
cb2.ax.tick_params(labelsize=5.8)

# Panel c: Baseline Competitive Capacity vs Perturbation Gain (Canonical Yeo-7 Colors!)
ax_sc = fig.add_subplot(gs_bot[0, 1])
ax_sc.axhline(0.0, color='#888888', ls=':', lw=0.75)
for net_k in ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN']:
    sub_n = s75[s75['net'] == net_k]
    ax_sc.scatter(sub_n['med_cap'], sub_n['med_z'], s=18, color=YEO_COLS[net_k],
                  alpha=0.85, edgecolors=YEO_EDGE[net_k], lw=0.35, label=net_k, zorder=3)
ax_sc.set_xscale('log')
ax_sc.set_xlabel('Baseline ROI competitive capacity (log)', fontsize=7.2)
ax_sc.set_ylabel('Median within-subject robust z', fontsize=7.2)
ax_sc.set_title(f'Capacity dependence (ρ = {rho_cap_gain.statistic:+.2f}, p = {rho_cap_gain.pvalue:.1e})',
                fontsize=7.6, fontweight='bold', pad=5)
ax_sc.text(-0.22, 1.09, 'c', transform=ax_sc.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')
ax_sc.legend(loc='upper left', ncol=2, fontsize=5.8, frameon=True, facecolor='white', edgecolor='#E0E0E0',
             handletextpad=0.2, columnspacing=0.5, borderpad=0.3)

for out_base in [f8_dir / 'FigureS15_Virtual_ROI100_Diagnostics', root / 'pilot100_roi_sensitivity_robust']:
    fig.savefig(f'{out_base}.png', dpi=300)
    fig.savefig(f'{out_base}.pdf')
    fig.savefig(f'{out_base}.svg')
plt.close(fig)
print('Saved narrowed FigureS15_Virtual_ROI100_Diagnostics.{png,pdf,svg} with canonical Yeo-7 colors!')
