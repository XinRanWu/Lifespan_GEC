#!/usr/bin/env python3
"""
Split Figure 8 & Figure S13 strictly per MANUSCRIPT_FIGURE_METRIC_MATRIX_ZH.xlsx (Row 12 & S13):
  - Main Figure 8 (4-panel streamlined): Sim_Seg_All, Sim_Seg_Assoc (TMS Assoc 3.8x > Sensory),
    Metastability (UKB 5-95th corridor), and FC_Emp_Corr (nominal targets) for core strategies.
  - Figure S13 (8-panel extended): All 6 strategies (incl. PET α4β2 vs SpinNull) & all 7 readouts
    (Seg_All, Seg_Assoc, FC-G1, FC-G2, D_FC, Metastability, FC_Emp_Corr) + Nominal target comparison bars.
"""
import os, shutil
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

F8_DIR = '/path/to/Lifespan_GEC/full_cohort_data/fig8_outputs'
STEP1  = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'

# Preserve the full 8-panel figure directly as FigureS13_Virtual_Intervention_Extended
for ext in ['png', 'pdf', 'svg']:
    src = f'{F8_DIR}/Figure8_Virtual_Intervention_Main.{ext}'
    dst = f'{F8_DIR}/FigureS13_Virtual_Intervention_Extended.{ext}'
    if os.path.exists(src):
        shutil.copy(src, dst)
print('Copied 8-panel full figure to FigureS13_Virtual_Intervention_Extended.{png,pdf,svg}')

df = pd.read_csv(f'{F8_DIR}/fig8_intervention200_results.csv')
emp = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv', usecols=['meta_emp'])
m_p05, m_p95 = np.nanpercentile(emp['meta_emp'], [5, 95])
m_med = float(np.nanmedian(emp['meta_emp']))

# Streamlined Main Figure 8: 4 core strategies (TMS AssocHub vs TMS SensoryCtrl, Lifestyle 28-Blk, Global Boost)
CORE_STRATS = [
    ('TMS_AssocHub',      'TMS Assoc. Hub',     '#1F5A8A', '-',  'o', 1.8),
    ('TMS_SensoryCtrl',   'TMS Sensory Ctrl',   '#7A8B99', '--', 's', 1.4),
    ('Lifestyle_Healthy', 'Lifestyle (28-Blk)', '#C85A32', '-',  'D', 1.6),
    ('Global_Boost',      'Global Boost',       '#4A4A4A', '-.', 'x', 1.3),
]

doses = sorted(df['dose'].unique())
d_pct = [d * 100.0 for d in doses]
xt_lbls = [f'{x:.1f}%' if x % 1 else f'{int(x)}%' for x in d_pct]

fig = plt.figure(figsize=(190 / 25.4, 68 / 25.4), dpi=300)
gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.40, left=0.065, right=0.985, top=0.77, bottom=0.18)

def add_lbl(ax, lbl, dx=-0.22, dy=1.16):
    ax.text(dx, dy, lbl, transform=ax.transAxes, fontsize=10.2, fontweight='bold', va='top', ha='left')

specs = [
    (0, 'a', 'Seg_All',       'Sim_Seg_All',              'Whole-cortex segregation\n(Sim_Seg_All)'),
    (1, 'b', 'Seg_Assoc',     'Sim_Seg_Assoc',            'Association segregation\n(nominal targets)'),
    (2, 'c', 'Metastability', 'Metastability (SD of R)',  'Metastability & UKB\n5th–95th percentiles'),
    (3, 'd', 'FC_Emp_Corr',   'FC_Emp_Corr (r)',          'Empirical FC fidelity\n(nominal targets)'),
]

first_ax = None
for ci, plbl, col_m, ylab, title_s in specs:
    ax = fig.add_subplot(gs[0, ci])
    if first_ax is None: first_ax = ax
    add_lbl(ax, plbl)
    if col_m == 'Metastability':
        ax.axhspan(m_p05, m_p95, color='#D9EFE5', alpha=0.65, zorder=0)
        ax.axhline(m_med, color='#2A8C7B', lw=0.75, ls=':', zorder=1)
        ax.text(29.5, m_p95 - 0.004, 'UKB 5–95th\n(N=36,521)', ha='right', va='top', fontsize=5.4, color='#1F6E5F')
        ax.text(0.8, 0.040, '', ha='left', va='bottom', fontsize=5.5, color='#A8382B', style='italic')
        ax.set_ylim(0.03, 0.22)
    for sk, sl, col, ls, mk, lw in CORE_STRATS:
        sub = df[df['strategy'] == sk]
        means = [sub[sub['dose'] == d][col_m].mean() for d in doses]
        sems  = [sub[sub['dose'] == d][col_m].sem() for d in doses]
        ax.errorbar(d_pct, means, yerr=1.96 * np.array(sems), color=col, ls=ls, marker=mk,
                    ms=3.2, lw=lw, capsize=1.7, label=sl)
    ax.set_xticks(d_pct)
    ax.set_xticklabels(xt_lbls, fontsize=6.0)
    ax.set_xlabel('Target boost (% initial |W−|)', fontsize=6.8)
    ax.set_ylabel(ylab, fontsize=6.8)
    ax.set_title(title_s, fontsize=7.2, fontweight='bold', pad=5)

handles, labels = first_ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.51, 0.98),
           ncol=4, frameon=False, fontsize=6.8, handlelength=2.0, columnspacing=1.5)

for ext in ['png', 'pdf', 'svg']:
    fig.savefig(f'{F8_DIR}/Figure8_Virtual_Intervention_Main.{ext}', dpi=300 if ext == 'png' else None)
print('Saved streamlined 4-panel Figure8_Virtual_Intervention_Main.{png,pdf,svg}')
