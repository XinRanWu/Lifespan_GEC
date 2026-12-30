#!/usr/bin/env python3
"""
Redesigned Main Figure 5 (per user design feedback):
  - 5a: Multi-metric Blood & Urine Biomarkers Volcano (65 traits x 6 GEC metrics, colored by GEC metric matching Fig 4c).
  - 5b: Multi-metric Olink Plasma Proteomics Volcano (2,920 proteins x 6 GEC metrics, colored by GEC metric matching Fig 4c).
  - 5c: Concentric Polar Ring Heatmap (环图) of 10 Brain Structural Markers x 6 Core GEC Metrics (N = 36,521).
  - 5d: Formal Aging Mediation (Age -> Structure/WMH -> Competitive GEC Decline) for Cortex |W-| & FPN-DMN |W-| (0-55% clean scale;
        Inter/Intra full-mediation / suppression effect noted cleanly without awkward >100% bar).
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

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 9.2,
    'axes.titlesize': 9.4,
    'axes.labelsize': 8.8,
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.2,
    'axes.linewidth': 0.8,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

OUT = '/path/to/Lifespan_GEC/full_cohort_data/fig5_outputs'

# Exact metric color palette aligned with Figure 4c!
METRIC_SPECS = [
    ('Cortex Comp |W-|', r'Cortex $|W^-|$',  '#1F4E79', 'o'),
    ('FPN–DMN |W-|',     r'FPN–DMN $|W^-|$', '#C84B31', 's'),
    ('Inter/Intra',      r'Inter/Intra',     '#2A9D8F', 'D'),
    ('Cortex W+',        r'Cortex $W^+$',    '#7F8C8D', 'P'),
]
METRIC_COL = {k: c for k, _, c, _ in METRIC_SPECS}
# Slightly darker text color for yellow/grey so colored annotations remain super crisp on white
TEXT_COL = {
    'Cortex Comp |W-|': '#1F4E79',
    'FPN–DMN |W-|':     '#C84B31',
    'Inter/Intra':      '#1E7E73',
    'Comp/Coop':        '#B87A00',
    'Comp Asym.':       '#7D3C98',
    'Cortex W+':        '#4D565B',
}
METRIC_LBL = {k: l for k, l, _, _ in METRIC_SPECS}

def _bh_fdr(pvals):
    p = np.asarray(pvals, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0.0, 1.0); return out

bio_df  = pd.read_csv(f'{OUT}/TableS8c_BloodUrine_65_Assoc.csv')
prot_raw = pd.read_csv(f'{OUT}/TableS8a_Proteomics_2920_Assoc.csv')
# Strict Olink QC: exclude proteins with >20% missingness (retains 1,460 high-coverage proteins, N >= 3,826)
prot_df = prot_raw[prot_raw['N'] >= int(4783 * 0.80)].copy()
for tlbl in prot_df['gec_trait'].unique():
    m = prot_df['gec_trait'] == tlbl
    prot_df.loc[m, 'q_fdr'] = _bh_fdr(prot_df.loc[m, 'p'].to_numpy())
prot_df.to_csv(f'{OUT}/TableS8a_Proteomics_1460_QC_Assoc.csv', index=False)
st_df   = pd.read_csv(f'{OUT}/TableS8d_Structure_NODDI_GEC_Assoc.csv')
med_df  = pd.read_csv(f'{OUT}/TableS8e_Aging_Mediation_NODDI_Clean.csv')

bio_df['neglog10p']  = -np.log10(np.maximum(bio_df['p'], 1e-300))
prot_df['neglog10p'] = -np.log10(np.maximum(prot_df['p'], 1e-300))

fig = plt.figure(figsize=(8.8, 10.0), dpi=300, facecolor='white')
gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.09, right=0.975, top=0.945, bottom=0.555, wspace=0.26)
gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.03, right=0.975, top=0.455, bottom=0.075, width_ratios=[1.10, 1.0], wspace=0.44)

def plabel(ax, ch, dx=-0.13, dy=1.05):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=12.5, fontweight='bold', va='bottom', ha='left')

# ==============================================================================
# Panel a: Multi-Metric Blood & Urine Biomarkers Volcano (65 traits x 6 metrics)
# ==============================================================================
ax_a = fig.add_subplot(gs_top[0, 0])
ax_a.axvline(0.0, color='#CCCCCC', lw=0.7, zorder=0)

# Plot non-significant background first, then significant colored by GEC metric
ns_b = bio_df[bio_df['q_fdr'] >= 0.05]
ax_a.scatter(ns_b['r'], ns_b['neglog10p'], s=10, color='#D0D5DC', alpha=0.45, edgecolors='none', zorder=1)

# Approximate median FDR q=0.05 p-threshold line across the 6 metrics
fdr_b_p = bio_df[bio_df['q_fdr'] < 0.05]['p'].max()
ax_a.axhline(-np.log10(fdr_b_p), color='#888888', ls=':', lw=0.8, zorder=1)
ax_a.text(-0.048, -np.log10(fdr_b_p) + 0.25, 'BH-FDR $q<0.05$', fontsize=6.8, color='#666666', ha='left')

for tlbl, short_t, col_t, mk in METRIC_SPECS:
    sub = bio_df[(bio_df['gec_trait'] == tlbl) & (bio_df['q_fdr'] < 0.05)]
    ax_a.scatter(sub['r'], sub['neglog10p'], s=26, color=col_t, marker=mk,
                 alpha=0.90, edgecolors='white', lw=0.35, label=short_t, zorder=3)

# Clean, hand-curated non-overlapping annotations for the standout physiological axes
bio_annots = [
    ('FPN–DMN |W-|',     'Haemoglobin concentration',        'Haemoglobin',        (-7,  5, 'right')),
    ('Cortex Comp |W-|', 'Haematocrit percentage',           'Haematocrit %',      (-7, -9, 'right')),
    ('Cortex Comp |W-|', 'Red blood cell erythrocyte count', 'RBC count',          (-7, -2, 'right')),
    ('Inter/Intra',      'Glycated haemoglobin HbA1c',       'HbA1c',              ( 6,  4, 'left')),
    ('Inter/Intra',      'Monocyte count',                   'Monocytes',          (-6,  6, 'right')),
    ('Inter/Intra',      'Immature reticulocyte fraction',   'Immature retic.',    (-6, -9, 'right')),
    ('Cortex Comp |W-|', 'Creatinine enzymatic in urine',    'Urine creatinine',   (-6,  9, 'right')),
    ('Cortex W+',        'Urate',                            'Serum urate',        ( 6,  5, 'left')),
    ('Cortex Comp |W-|', 'Sodium in urine',                  'Urine sodium',       ( 6, -9, 'left')),
]
for tlbl, braw, disp, (dx, dy, ha) in bio_annots:
    hit = bio_df[(bio_df['gec_trait'] == tlbl) & (bio_df['biomarker'] == braw)]
    if len(hit):
        r0 = hit.iloc[0]
        ax_a.annotate(disp, (r0['r'], r0['neglog10p']), xytext=(dx, dy), textcoords='offset points',
                      fontsize=7.0, color=TEXT_COL[tlbl], fontweight='bold', ha=ha, va='center',
                      arrowprops=dict(arrowstyle='-', color=TEXT_COL[tlbl], lw=0.55, alpha=0.65))

ax_a.set_xlim(-0.050, 0.054)
ax_a.set_ylim(0, 19.2)
ax_a.set_xlabel('Partial $r$ (Base + Age + $\\Delta$Age)', fontsize=8.6)
ax_a.set_ylabel(r'$-\log_{10}(p)$', fontsize=8.6)
ax_a.set_title('Blood & urine biomarkers (65 assays; $N\\approx34$k)', fontsize=9.2, pad=6)
ax_a.legend(loc='upper left', fontsize=6.7, ncol=2, frameon=True, facecolor='white', edgecolor='#E0E0E0',
            handletextpad=0.3, columnspacing=0.6, labelspacing=0.28)
plabel(ax_a, 'a', dx=-0.14, dy=1.05)

# ==============================================================================
# Panel b: Multi-Metric Olink Plasma Proteomics Volcano (2,920 proteins x 6 metrics)
# ==============================================================================
ax_b = fig.add_subplot(gs_top[0, 1])
ax_b.axvline(0.0, color='#CCCCCC', lw=0.7, zorder=0)

# Subsample dense null cloud cleanly (keep all p<0.02 + 20% random of p>=0.02 so SVG/PDF stays light & crisp)
rng = np.random.default_rng(42)
null_p = prot_df[prot_df['p'] >= 1e-3]
keep_null = (null_p['p'] < 0.02) | (rng.random(len(null_p)) < 0.25)
ax_b.scatter(null_p.loc[keep_null, 'r'], null_p.loc[keep_null, 'neglog10p'],
             s=6, color='#D0D5DC', alpha=0.40, edgecolors='none', zorder=1)

ax_b.axhline(3.0, color='#999999', ls=':', lw=0.75, zorder=1)
ax_b.text(0.079, 3.06, '$p=10^{-3}$', fontsize=6.5, color='#777777', ha='right')
# FDR line for Cortex W+ (30 FDR) & Inter/Intra (1 FDR)
fdr_w_p = prot_df[(prot_df['gec_trait'] == 'Cortex W+') & (prot_df['q_fdr'] < 0.05)]['p'].max()
ax_b.axhline(-np.log10(fdr_w_p), color='#7F8C8D', ls='--', lw=0.7, alpha=0.75, zorder=1)

# Plot p < 1e-3 points colored by GEC metric (bigger & bold outline for proteome-wide FDR q<0.05)
for tlbl, short_t, col_t, mk in METRIC_SPECS:
    sub_nom = prot_df[(prot_df['gec_trait'] == tlbl) & (prot_df['p'] < 1e-3) & (prot_df['q_fdr'] >= 0.05)]
    sub_fdr = prot_df[(prot_df['gec_trait'] == tlbl) & (prot_df['q_fdr'] < 0.05)]
    if len(sub_nom):
        ax_b.scatter(sub_nom['r'], sub_nom['neglog10p'], s=22, color=col_t, marker=mk,
                     alpha=0.75, edgecolors='white', lw=0.3, zorder=3)
    if len(sub_fdr):
        ax_b.scatter(sub_fdr['r'], sub_fdr['neglog10p'], s=34, color=col_t, marker=mk,
                     alpha=0.96, edgecolors='#111111', lw=0.5, zorder=4)
    ax_b.scatter([], [], s=24, color=col_t, marker=mk, label=short_t)

prot_annots = [
    ('Cortex W+',        'CC2D1A', 'CC2D1A',  (-9,  7, 'right')),
    ('Cortex W+',        'BIRC2',  'BIRC2',   ( 7,  6, 'left')),
    ('Cortex W+',        'CDKN1A', 'CDKN1A',  ( 8, -2, 'left')),
    ('Cortex W+',        'NUCB2',  'NUCB2',   ( 8, -12, 'left')),
    ('FPN–DMN |W-|',     'FES',    'FES',     ( 6,  7, 'left')),
    ('FPN–DMN |W-|',     'DDX58',  'DDX58',   (-7,  5, 'right')),
    ('Inter/Intra',      'CCL8',   'CCL8',    (-7,  5, 'right')),
    ('Inter/Intra',      'SPARC',  'SPARC',   (-7, -8, 'right')),
    ('Inter/Intra',      'GDF15',  'GDF15',   ( 7, -8, 'left')),
    ('Cortex Comp |W-|', 'CRX',    'CRX',     (-7,  6, 'right')),
]
for tlbl, gname, disp, (dx, dy, ha) in prot_annots:
    hit = prot_df[(prot_df['gec_trait'] == tlbl) & (prot_df['protein'] == gname)]
    if len(hit):
        r0 = hit.iloc[0]
        ax_b.annotate(disp, (r0['r'], r0['neglog10p']), xytext=(dx, dy), textcoords='offset points',
                      fontsize=6.8, color=TEXT_COL[tlbl], fontweight='bold', ha=ha, va='center',
                      arrowprops=dict(arrowstyle='-', color=TEXT_COL[tlbl], lw=0.55, alpha=0.65))

ax_b.set_xlim(-0.078, 0.082)
ax_b.set_ylim(0, 5.15)
ax_b.set_xlabel('Partial $r$ (Olink batch + fasting + $\\Delta$Age adj.)', fontsize=8.5)
ax_b.set_ylabel(r'$-\log_{10}(p)$', fontsize=8.6)
ax_b.set_title('Olink plasma proteomics (1,460 QC proteins; $N=4,783$)', fontsize=9.1, pad=6)
ax_b.text(0.97, 0.96, 'Black border = FDR $q<0.05$\n(112 Cortex $W^+$ proteins)',
          transform=ax_b.transAxes, ha='right', va='top', fontsize=6.6, color='#333333',
          bbox=dict(boxstyle='round,pad=0.24', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))
plabel(ax_b, 'b', dx=-0.14, dy=1.05)

# ==============================================================================
# Panel c: Concentric Polar Ring Heatmap (环图) — 12 Non-Circular Brain Structures
#          (T1w Macro + GWC + FLAIR WMH + DTI + NODDI; ZERO FBC/sc_nnz circularity!)
# ==============================================================================
ax_c = fig.add_subplot(gs_bot[0, 0], projection='polar')
ST_ORDER = [
    ('Total GM volume',       'Total GM'),
    ('Cortical thickness',    'Thickness'),
    ('Cortical surface area', 'Surface area'),
    ('Gray–white contrast',   'GWC'),
    ('Total WM volume',       'Total WM'),
    ('DTI FA',                'DTI FA'),
    ('NODDI ICVF',            'NODDI ICVF'),
    ('NODDI OD',              'NODDI OD'),
    ('NODDI ISOVF',           'NODDI ISOVF'),
    ('DTI MD',                'DTI MD'),
    ('Log WMH volume',        'Log WMH'),
    ('Log ventricles',        'Ventricles'),
]
RING_ORDER = [
    ('Cortex Comp |W-|', r'Cortex $|W^-|$'),
    ('FPN–DMN |W-|',     r'FPN–DMN $|W^-|$'),
    ('Inter/Intra',      r'Inter/Intra'),
    ('Cortex W+',        r'Cortex $W^+$'),
]

n_sec = len(ST_ORDER)
n_rng = len(RING_ORDER)
gap_rad = np.deg2rad(46.0)
usable_rad = 2.0 * np.pi - gap_rad
dtheta = usable_rad / n_sec
ax_c.set_theta_zero_location('N')
ax_c.set_theta_direction(-1)
start_angle = gap_rad / 2.0

r_inner = 1.65
dr = 0.68
cmap_c = plt.cm.RdBu_r
norm_c = Normalize(vmin=-0.16, vmax=0.16)

for j_r, (tlbl, rshort) in enumerate(RING_ORDER):
    sub = st_df[st_df['gec_trait'] == tlbl].set_index('structure')
    rad0 = r_inner + j_r * dr
    for i_s, (sraw, sshort) in enumerate(ST_ORDER):
        th_c = start_angle + (i_s + 0.5) * dtheta
        rv = float(sub.loc[sraw, 'r']) if sraw in sub.index else 0.0
        col_cell = cmap_c(norm_c(rv))
        ax_c.bar(th_c, dr * 0.94, width=dtheta * 0.94, bottom=rad0,
                 color=col_cell, edgecolor='white', linewidth=0.75, zorder=2)
        if abs(rv) >= 0.055:
            tc = 'white' if abs(rv) > 0.10 else '#111111'
            ax_c.text(th_c, rad0 + dr * 0.47, f'{rv:+.2f}'.replace('0.', '.'),
                      ha='center', va='center', fontsize=5.2, color=tc,
                      fontweight='bold' if abs(rv) >= 0.08 else 'normal', zorder=4)
    ax_c.text(0.0, rad0 + dr * 0.47, rshort, ha='center', va='center',
              fontsize=5.8, fontweight='bold', color=TEXT_COL[tlbl], zorder=5)

r_outer = r_inner + n_rng * dr
for i_s, (_, sshort) in enumerate(ST_ORDER):
    th_c = start_angle + (i_s + 0.5) * dtheta
    deg = np.rad2deg(th_c) % 360
    ha = 'left' if 10 < deg < 170 else ('right' if 190 < deg < 350 else 'center')
    va = 'bottom' if (deg < 50 or deg > 310) else ('top' if 130 < deg < 230 else 'center')
    ax_c.text(th_c, r_outer + 0.25, sshort, ha=ha, va=va, fontsize=7.0, color='#111111', fontweight='bold')

ax_c.text(0, 0, 'T1w, WMH,\nDTI & NODDI\n($N=36,521$)', ha='center', va='center',
          fontsize=7.2, fontweight='bold', color='#222222')

ax_c.set_ylim(0, r_outer + 0.98)
ax_c.set_xticks([]); ax_c.set_yticks([])
ax_c.spines['polar'].set_visible(False)
ax_c.set_title('Macrostructure, WMH, DTI & NODDI (partial $r$, Base+Age)', fontsize=8.8, pad=10)

sm_c = ScalarMappable(norm=norm_c, cmap=cmap_c)
cax_c = fig.add_axes([0.11, 0.055, 0.27, 0.012])
cb_c = fig.colorbar(sm_c, cax=cax_c, orientation='horizontal')
cb_c.set_ticks([-0.15, -0.08, 0.0, 0.08, 0.15])
cb_c.ax.tick_params(labelsize=6.8)
cb_c.set_label('Partial $r$ (Base + Age)', fontsize=7.4)
ax_c.text(0.01, 1.06, 'c', transform=ax_c.transAxes, fontsize=12.5, fontweight='bold', va='bottom', ha='left')

# ==============================================================================
# Panel d: Non-Circular Aging Mediation (Age -> T1w/WMH/DTI/NODDI -> Comp. GEC)
# ==============================================================================
ax_d = fig.add_subplot(gs_bot[0, 1])

med_rows_disp = [
    ('All 12 markers (joint)', 'All 12 markers (joint)'),
    ('Log ventricles',         'Log ventricles'),
    ('Log WMH volume',         'Log WMH volume'),
    ('Total GM volume',        'Total GM volume'),
    ('Total WM volume',        'Total WM volume'),
    ('Cortical thickness',     'Cortical thickness'),
    ('DTI MD',                 'DTI MD'),
    ('NODDI ICVF',             'NODDI ICVF'),
    ('DTI FA',                 'DTI FA'),
]
med_4traits = [
    ('Cortex Comp |W-|', r'Cortex $|W^-|$',  '#1F4E79', -0.24),
    ('FPN–DMN |W-|',     r'FPN–DMN $|W^-|$', '#C84B31',  0.00),
    ('Inter/Intra',      r'Inter/Intra',     '#2A9D8F', +0.24),
]

y_idx = np.arange(len(med_rows_disp))
bar_h = 0.23

for tlbl, short_t, col_t, dy in med_4traits:
    sub_m = med_df[med_df['gec_trait'] == tlbl].set_index('mediator')
    vals_ab = [-float(sub_m.loc[mkey, 'indirect_ab']) for mkey, _ in med_rows_disp]
    pct_joint = float(sub_m.loc['All 12 markers (joint)', 'prop_mediated_pct'])
    ax_d.barh(y_idx + dy, vals_ab, height=bar_h * 0.92, color=col_t, alpha=0.90, label=short_t, edgecolor='none')
    lbl_pct = 'Full*' if pct_joint > 95 else f'{pct_joint:.0f}%'
    ax_d.text(vals_ab[0] + 0.003, y_idx[0] + dy, lbl_pct, va='center', ha='left',
              fontsize=6.3, color=col_t, fontweight='bold')

ax_d.axhline(0.5, color='#333333', ls='--', lw=0.8)
ax_d.set_yticks(y_idx)
ax_d.set_yticklabels([x[1] for x in med_rows_disp], fontsize=7.5)
ax_d.invert_yaxis()
ax_d.set_xlim(0, 0.215)
ax_d.set_xlabel(r'Cross-sectional age-slope attenuation ($-a\times b$, s.d. / s.d. age)', fontsize=7.9)
ax_d.set_title(r'Age-slope attenuation by Structure & NODDI ($N=36,468$)', fontsize=8.6, pad=8)
ax_d.legend(loc='lower right', fontsize=6.8, frameon=True, facecolor='white', edgecolor='#DDDDDD')
ax_d.text(0.97, 0.30, '*Inter/Intra: $c=-0.13\\to c\'=+0.06$\n(cross-sectional sign-flip suppression)',
          transform=ax_d.transAxes, ha='right', va='bottom', fontsize=6.0, color='#444444',
          bbox=dict(boxstyle='round,pad=0.22', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))
plabel(ax_d, 'd', dx=-0.34, dy=1.06)

f5_base = f'{OUT}/Figure5_Physiological_Molecular_Structural_Basis'
fig.savefig(f5_base + '.pdf', dpi=300)
fig.savefig(f5_base + '.svg', dpi=300)
fig.savefig(f5_base + '.png', dpi=300)
plt.close(fig)
print(f'Saved redesigned Figure 5: {f5_base}.png')
