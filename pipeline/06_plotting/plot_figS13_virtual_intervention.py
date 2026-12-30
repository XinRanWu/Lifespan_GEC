#!/usr/bin/env python3
"""
Figure S13: Exploratory Older-Brain Virtual Intervention (N = 200, Age 70–81)
Highlighting the Physiological Metastability Corridor (+7.5% vs +30% over-damping).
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

F8_DIR = '/path/to/Lifespan_GEC/full_cohort_data/fig8_outputs'
STEP1  = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
df = pd.read_csv(f'{F8_DIR}/fig8_intervention200_results.csv')
emp = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv', usecols=['meta_emp'])
m_p05, m_p95 = np.nanpercentile(emp['meta_emp'], [5, 95])
m_med = float(np.nanmedian(emp['meta_emp']))

STRATS = [
    ('TMS_AssocHub',      'TMS Assoc. Hub',      '#1F5A8A', '-',  'o', 1.8),
    ('TMS_SensoryCtrl',   'TMS Sensory Ctrl',    '#7A8B99', '--', 's', 1.4),
    ('PET_a4b2',          'PET α4β2 Map',        '#2A8C7B', '-',  '^', 1.5),
    ('PET_SpinNull',      'PET shuffled map',       '#8FC1B5', ':',  'v', 1.3),
    ('Lifestyle_Healthy', 'Lifestyle Profile',   '#C85A32', '-',  'D', 1.5),
    ('Global_Boost',      'Global Uniform Boost','#4A4A4A', '-.', 'x', 1.3),
]

doses = sorted(df['dose'].unique())
d_pct = [d * 100.0 for d in doses]

fig = plt.figure(figsize=(195 / 25.4, 78 / 25.4), dpi=300)
gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.05], wspace=0.52,
                       left=0.07, right=0.98, top=0.78, bottom=0.17)

def add_panel_label(ax, lbl, dx=-0.18, dy=1.14):
    ax.text(dx, dy, lbl, transform=ax.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left')

# Panel a: Association-network segregation recovery
ax_a = fig.add_subplot(gs[0, 0])
add_panel_label(ax_a, 'a')
for sk, sl, col, ls, mk, lw in STRATS:
    sub = df[df['strategy'] == sk]
    means = [sub[sub['dose'] == d]['Seg_Assoc'].mean() for d in doses]
    sems  = [sub[sub['dose'] == d]['Seg_Assoc'].sem() for d in doses]
    ax_a.errorbar(d_pct, means, yerr=1.96 * np.array(sems), color=col, ls=ls, marker=mk,
                  ms=3.6, lw=lw, capsize=2.0, label=sl)
ax_a.set_xlabel('Target boost (% initial |W−|)', fontsize=7.5)
ax_a.set_ylabel('Association segregation (Seg_Assoc)', fontsize=7.5)
ax_a.set_title('Association segregation\n(nominal targets)', fontsize=7.6, fontweight='bold', pad=5)
ax_a.set_xticks(d_pct)
ax_a.set_xticklabels([f'{x:.1f}%' if x % 1 else f'{int(x)}%' for x in d_pct], fontsize=6.5)

# Panel b: Metastability vs Empirical UKB Human Physiological Range
ax_b = fig.add_subplot(gs[0, 1])
add_panel_label(ax_b, 'b')
ax_b.axhspan(m_p05, m_p95, color='#E6F2EC', alpha=0.80, zorder=0)
ax_b.axhline(m_med, color='#2A8C7B', lw=0.8, ls=':', zorder=1)
ax_b.text(29.5, m_p95 - 0.004, 'Empirical UKB 5–95th\n(N = 36,521)', ha='right', va='top', fontsize=5.8, color='#1F6E5F')
ax_b.text(0.5, 0.042, '\n(sub-target)', ha='left', va='bottom', fontsize=5.8, color='#A8382B', style='italic')

for sk, sl, col, ls, mk, lw in STRATS:
    sub = df[df['strategy'] == sk]
    means = [sub[sub['dose'] == d]['Metastability'].mean() for d in doses]
    sems  = [sub[sub['dose'] == d]['Metastability'].sem() for d in doses]
    ax_b.errorbar(d_pct, means, yerr=1.96 * np.array(sems), color=col, ls=ls, marker=mk,
                  ms=3.6, lw=lw, capsize=2.0)
ax_b.set_xlabel('Target boost (% initial |W−|)', fontsize=7.5)
ax_b.set_ylabel('Whole-brain metastability (SD of R)', fontsize=7.5)
ax_b.set_title('Metastability dose–response\n(nominal targets)', fontsize=7.6, fontweight='bold', pad=5)
ax_b.set_xticks(d_pct)
ax_b.set_xticklabels([f'{x:.1f}%' if x % 1 else f'{int(x)}%' for x in d_pct], fontsize=6.5)
ax_b.set_ylim(0.03, 0.22)

# Panel c: Head-to-head delta Seg_Assoc at physiological +7.5% vs +30%
ax_c = fig.add_subplot(gs[0, 2])
add_panel_label(ax_c, 'c')
base0 = df[df['dose'] == 0.0].set_index(['eid', 'strategy'])['Seg_Assoc']
y_c = np.arange(len(STRATS))[::-1]
h = 0.34
for i, (sk, sl, col, _, _, _) in enumerate(STRATS):
    s75 = df[(df['dose'] == 0.075) & (df['strategy'] == sk)].set_index(['eid', 'strategy'])['Seg_Assoc'] - base0.loc[pd.IndexSlice[:, sk]]
    s30 = df[(df['dose'] == 0.3)   & (df['strategy'] == sk)].set_index(['eid', 'strategy'])['Seg_Assoc'] - base0.loc[pd.IndexSlice[:, sk]]
    ax_c.barh(y_c[i] + h/2, s75.mean(), height=h, color=col, alpha=0.90, xerr=1.96*s75.sem(),
              error_kw={'lw': 0.8, 'ecolor': '#222222', 'capsize': 1.8}, label='+7.5% (target)' if i == 0 else None)
    ax_c.barh(y_c[i] - h/2, s30.mean(), height=h, color=col, alpha=0.40, hatch='///', edgecolor=col, lw=0.6,
              xerr=1.96*s30.sem(), error_kw={'lw': 0.8, 'ecolor': '#222222', 'capsize': 1.8}, label='+30% (target)' if i == 0 else None)
ax_c.set_yticks(y_c)
ax_c.set_yticklabels([s[1] for s in STRATS], fontsize=6.5)
ax_c.set_xlabel(r'$\Delta$ Seg_Assoc vs baseline ($\pm$95% CI)', fontsize=7.5)
ax_c.set_title('Nominal target comparison\n(nominal targets)', fontsize=7.6, fontweight='bold', pad=5)
ax_c.set_xlim(0, 0.112)
ax_c.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', framealpha=0.92, fontsize=5.8, loc='center right', bbox_to_anchor=(0.99, 0.72))

# Shared legend under panel a/b
handles, labels = ax_a.get_legend_handles_labels()
fig.legend(handles[1:], labels[1:], loc='upper center', bbox_to_anchor=(0.50, 0.99),
           ncol=6, frameon=False, fontsize=6.2, handlelength=1.8, columnspacing=1.0)

for ext in ['png', 'pdf', 'svg']:
    out_p = f'{F8_DIR}/FigureS13_Virtual_Intervention_Physiological_Window.{ext}'
    fig.savefig(out_p, dpi=300 if ext == 'png' else None)
print('Saved FigureS13_Virtual_Intervention_Physiological_Window.{png,pdf,svg}')
