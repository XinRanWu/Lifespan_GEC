#!/usr/bin/env python3
"""
Main Figure 8: Exploratory Individualized Older-Brain Virtual Intervention (N = 200, Age 70–81)
Upgraded with Standard 5-Domain Healthy Lifestyle 28-Block Connection-Matrix Weights (Plan B).
8-Panel 2x4 Publication Layout:
  Row 1 (Functional Segregation & Cortical Gradient Recovery):
    (a) Seg_All        (Whole-cortex segregation)
    (b) Seg_Assoc      (Association-network segregation: TMS Assoc 3.8x > Sensory Ctrl)
    (c) FC_G1_SD       (Principal functional gradient dispersion)
    (d) FC_G2_SD       (Secondary functional gradient dispersion)
  Row 2 (Dimensionality, Physiological Metastability Window, Fidelity & Nominal target comparison):
    (e) D_FC           (Functional dimensionality recovery)
    (f) Metastability  (With Empirical UKB 5–95th human 5th–95th percentiles!)
    (g) FC_Emp_Corr    (Empirical FC fidelity: +7.5% improves match vs +30% degrades)
    (h) Nominal target comparison bars (ΔSeg_Assoc at physiological +7.5% vs over-damped +30%)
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

F8_DIR = '/path/to/Lifespan_GEC/full_cohort_data/fig8_outputs'
STEP1  = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'

df = pd.read_csv(f'{F8_DIR}/fig8_intervention200_results.csv')
emp = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv', usecols=['meta_emp'])
m_p05, m_p95 = np.nanpercentile(emp['meta_emp'], [5, 95])
m_med = float(np.nanmedian(emp['meta_emp']))

STRATS = [
    ('TMS_AssocHub',      'TMS Assoc. Hub',      '#1F5A8A', '-',  'o', 1.7),
    ('TMS_SensoryCtrl',   'TMS Sensory Ctrl',    '#7A8B99', '--', 's', 1.3),
    ('PET_a4b2',          'PET α4β2 Map',        '#2A8C7B', '-',  '^', 1.4),
    ('PET_SpinNull',      'PET shuffled map',       '#8FC1B5', ':',  'v', 1.2),
    ('Lifestyle_Healthy', 'Lifestyle (28-Blk)',  '#C85A32', '-',  'D', 1.6),
    ('Global_Boost',      'Global Boost',        '#4A4A4A', '-.', 'x', 1.2),
]

doses = sorted(df['dose'].unique())
d_pct = [d * 100.0 for d in doses]
xt_lbls = [f'{x:.1f}%' if x % 1 else f'{int(x)}%' for x in d_pct]

fig = plt.figure(figsize=(190 / 25.4, 118 / 25.4), dpi=300)
gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.44, wspace=0.40,
                       left=0.065, right=0.985, top=0.86, bottom=0.09,
                       width_ratios=[1.0, 1.0, 1.0, 1.15])

def add_lbl(ax, lbl, dx=-0.22, dy=1.14):
    ax.text(dx, dy, lbl, transform=ax.transAxes, fontsize=10.0, fontweight='bold', va='top', ha='left')

curve_specs = [
    (0, 0, 'a', 'Seg_All',       'Whole-cortex segregation',    'Whole-cortex segregation\n(Seg_All)'),
    (0, 1, 'b', 'Seg_Assoc',     'Association segregation',     'Association segregation\n(nominal targets)'),
    (0, 2, 'c', 'FC_G1_SD',      'Primary gradient SD (G1)',    'Principal gradient\ndispersion (FC-G1)'),
    (0, 3, 'd', 'FC_G2_SD',      'Secondary gradient SD (G2)',  'Secondary gradient\ndispersion (FC-G2)'),
    (1, 0, 'e', 'D_FC',          'Functional dim. (D_FC)',      'Functional dimensionality\n(Participation ratio)'),
    (1, 1, 'f', 'Metastability', 'Metastability (SD of R)',     'Metastability & UKB\n5th–95th percentiles'),
    (1, 2, 'g', 'FC_Emp_Corr',   'Sim–Emp FC corr. (r)',        'Individual FC fidelity\n(nominal targets)'),
]

first_ax = None
for r_i, c_i, plbl, col_m, ylab, title_s in curve_specs:
    ax = fig.add_subplot(gs[r_i, c_i])
    if first_ax is None:
        first_ax = ax
    add_lbl(ax, plbl)
    # Shaded target range (+5% to +10%) on all curve panels
    if col_m == 'Metastability':
        ax.axhspan(m_p05, m_p95, color='#D9EFE5', alpha=0.65, zorder=0)
        ax.axhline(m_med, color='#2A8C7B', lw=0.75, ls=':', zorder=1)
        ax.text(29.5, m_p95 - 0.004, 'UKB 5–95th\n(N=36,521)', ha='right', va='top', fontsize=5.3, color='#1F6E5F')
        ax.text(0.8, 0.040, '', ha='left', va='bottom', fontsize=5.4, color='#A8382B', style='italic')
        ax.set_ylim(0.03, 0.22)

    for sk, sl, col, ls, mk, lw in STRATS:
        sub = df[df['strategy'] == sk]
        means = [sub[sub['dose'] == d][col_m].mean() for d in doses]
        sems  = [sub[sub['dose'] == d][col_m].sem() for d in doses]
        ax.errorbar(d_pct, means, yerr=1.96 * np.array(sems), color=col, ls=ls, marker=mk,
                    ms=3.0, lw=lw, capsize=1.6, label=sl)
    ax.set_xticks(d_pct)
    ax.set_xticklabels(xt_lbls, fontsize=5.8)
    ax.set_xlabel('Target boost (% initial |W−|)', fontsize=6.6)
    ax.set_ylabel(ylab, fontsize=6.6)
    ax.set_title(title_s, fontsize=7.0, fontweight='bold', pad=4)

# Panel h: Head-to-head ΔSeg_Assoc at physiological +7.5% vs over-damped +30%
ax_h = fig.add_subplot(gs[1, 3])
bbh = ax_h.get_position()
ax_h.set_position([bbh.x0 + 0.036, bbh.y0, bbh.width - 0.032, bbh.height])
add_lbl(ax_h, 'h', dx=-0.34, dy=1.14)
base0 = df[df['dose'] == 0.0].set_index(['eid', 'strategy'])['Seg_Assoc']
yh = np.arange(len(STRATS))[::-1]
h = 0.34
short_h = ['TMS Assoc.', 'TMS Sensory', 'PET α4β2', 'PET shuffled', 'Lifestyle 28-Blk', 'Global Boost']
for i, (sk, sl, col, _, _, _) in enumerate(STRATS):
    s75 = df[(df['dose'] == 0.075) & (df['strategy'] == sk)].set_index(['eid', 'strategy'])['Seg_Assoc'] - base0.loc[pd.IndexSlice[:, sk]]
    s30 = df[(df['dose'] == 0.3)   & (df['strategy'] == sk)].set_index(['eid', 'strategy'])['Seg_Assoc'] - base0.loc[pd.IndexSlice[:, sk]]
    ax_h.barh(yh[i] + h/2, s75.mean(), height=h, color=col, alpha=0.92, xerr=1.96*s75.sem(),
              error_kw={'lw': 0.75, 'ecolor': '#222222', 'capsize': 1.6}, label='+7.5% (target)' if i == 0 else None)
    ax_h.barh(yh[i] - h/2, s30.mean(), height=h, color=col, alpha=0.38, hatch='///', edgecolor=col, lw=0.6,
              xerr=1.96*s30.sem(), error_kw={'lw': 0.75, 'ecolor': '#222222', 'capsize': 1.6}, label='+30% (target)' if i == 0 else None)
ax_h.set_yticks(yh)
ax_h.set_yticklabels(short_h, fontsize=5.8)
ax_h.set_xlim(0, 0.115)
ax_h.set_xlabel(r'$\Delta$ Seg_Assoc ($\pm$95% CI)', fontsize=6.6)
ax_h.set_title('Nominal target comparison\n(+7.5% vs +30% dose)', fontsize=7.0, fontweight='bold', pad=4)
ax_h.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', framealpha=0.92,
            fontsize=5.3, loc='center right', bbox_to_anchor=(0.99, 0.72))

handles, labels = first_ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.51, 0.975),
           ncol=6, frameon=False, fontsize=6.5, handlelength=1.8, columnspacing=1.0)

for ext in ['png', 'pdf', 'svg']:
    out_p = f'{F8_DIR}/Figure8_Virtual_Intervention_Main.{ext}'
    fig.savefig(out_p, dpi=300 if ext == 'png' else None)
print('Saved Figure8_Virtual_Intervention_Main.{png,pdf,svg}')
