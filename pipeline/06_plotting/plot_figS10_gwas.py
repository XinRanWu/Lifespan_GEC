#!/usr/bin/env python3
"""
Supplementary Figure S10: Extended GWAS Discovery, Full 9-Trait Q-Q Plots, and Complete SNP Heritability.
  - S10a: Remaining 4 secondary & benchmark GWAS Manhattan plot.
  - S10b: Q-Q plots: 5 main-figure phenotypes (all 8.6M SNPs) with lambda_GC & LDSC intercept.
  - S10c: Q-Q plots: 4 secondary & benchmark phenotypes (all 8.6M SNPs) with lambda_GC & LDSC intercept.
  - S10d: Complete 9-phenotype LDSC SNP heritability & intercept calibration.
(LDSC r_g matrix moved to Supplementary Figure S14b for dedicated downstream functional genomics.)
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 8.0,
    'axes.titlesize': 8.4,
    'axes.labelsize': 7.6,
    'xtick.labelsize': 6.6,
    'ytick.labelsize': 6.6,
    'legend.fontsize': 6.0,
    'axes.linewidth': 0.75,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

GWAS  = '/path/to/Lifespan_GEC/full_cohort_data/gwas_results'
PDATA = f'{GWAS}/plot_data/per_trait'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/supp_figs_step3'
os.makedirs(OUT, exist_ok=True)

CORE_TRAITS = [
    ('Inter_vs_Intra_Comp', r'Inter/Intra',      '#2A9D8F', 'D'),
    ('Cortex_Comp_W',       r'Cortex $|W^-|$',   '#1F4E79', 'o'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$',  '#C84B31', 's'),
    ('Coop_Control_W',      r'Cortex $W^+$',     '#7F8C8D', 'P'),
    ('CoopModel_W',         r'Coop-only $W^+$',  '#B85D3B', 'X'),
]
SEC_TRAITS = [
    ('Comp_Coop_Balance',  r'Comp/Coop',          '#D49A2A', '^'),
    ('blk_DAN_DMN_comp_w', r'DAN–DMN $|W^-|$',    '#4A7CB5', 'p'),
    ('Comp_Asymmetry',     r'Comp Asym.',         '#8E44AD', 'v'),
    ('Emp_Seg_All',        r'Emp_Seg_All (ref.)', '#525C65', 'h'),
]

summ_df = pd.read_csv(f'{GWAS}/TableS9c_GWAS_Summary_by_Trait.csv').set_index('trait')
h2_df   = pd.read_csv(f'{GWAS}/raw/heritability.tsv', sep='\t').set_index('trait')
rg_df   = pd.read_csv(f'{GWAS}/gwas_ldsc/results/TableS9h_LDSC_Genetic_Correlation_9x14.csv')

man_dfs = {}
chr_max = {c: 0 for c in range(1, 23)}
for tr, _, _, _ in SEC_TRAITS:
    d = pd.read_csv(f'{PDATA}/manhattan_{tr}.tsv.gz', sep='\t', usecols=['CHR', 'POS', 'SNP', 'P', 'layer'])
    d['neglog10p'] = -np.log10(np.maximum(d['P'].to_numpy(float), 1e-300))
    man_dfs[tr] = d
    for c, mx in d.groupby('CHR')['POS'].max().items():
        if int(c) in chr_max and mx > chr_max[int(c)]:
            chr_max[int(c)] = int(mx)

GAP = 2.8e7
chr_off, chr_mid = {}, {}
cur = 0.0
for c in range(1, 23):
    chr_off[c] = cur
    chr_mid[c] = cur + chr_max[c] / 2.0
    cur += chr_max[c] + GAP
total_len = cur - GAP

fig = plt.figure(figsize=(9.6, 8.8), dpi=300, facecolor='white')
gs1 = gridspec.GridSpec(1, 1, figure=fig, left=0.075, right=0.975, top=0.940, bottom=0.665)
gs2 = gridspec.GridSpec(1, 2, figure=fig, left=0.075, right=0.975, top=0.580, bottom=0.335, wspace=0.22)
gs3 = gridspec.GridSpec(1, 1, figure=fig, left=0.145, right=0.955, top=0.255, bottom=0.065)

def plabel(ax, ch, dx=-0.065, dy=1.06):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')

# Panel a: Remaining 4 Secondary/Benchmark Manhattan
ax_a = fig.add_subplot(gs1[0, 0])
bg = man_dfs['Comp_Coop_Balance']
bg = bg[bg['layer'] == 'background']
bg_x = bg['CHR'].map(chr_off).to_numpy(float) + bg['POS'].to_numpy(float)
bg_y = bg['neglog10p'].to_numpy(float)
odd_m = (bg['CHR'].to_numpy(int) % 2) == 1
ax_a.scatter(bg_x[odd_m],  bg_y[odd_m],  s=2.2, color='#C9D0D8', alpha=0.55, edgecolors='none', rasterized=True, zorder=1)
ax_a.scatter(bg_x[~odd_m], bg_y[~odd_m], s=2.2, color='#DFE4EA', alpha=0.55, edgecolors='none', rasterized=True, zorder=1)

draw_sec = [
    ('Comp_Asymmetry',     r'Comp Asym.',         '#8E44AD', 'v', 2),
    ('Emp_Seg_All',        r'Emp_Seg_All (ref.)', '#525C65', 'h', 3),
    ('blk_DAN_DMN_comp_w', r'DAN–DMN $|W^-|$',    '#4A7CB5', 'p', 4),
    ('Comp_Coop_Balance',  r'Comp/Coop',          '#D49A2A', '^', 5),
]
for tr, lbl, col, mk, zo in draw_sec:
    sig = man_dfs[tr]
    sig = sig[sig['layer'] == 'signal']
    sx = sig['CHR'].map(chr_off).to_numpy(float) + sig['POS'].to_numpy(float)
    sy = sig['neglog10p'].to_numpy(float)
    sub_lo = sy < 7.30103
    sub_hi = ~sub_lo
    ax_a.scatter(sx[sub_lo], sy[sub_lo], s=6.5, color=col, marker=mk, alpha=0.45,
                 edgecolors='none', rasterized=True, zorder=zo)
    if sub_hi.any():
        ax_a.scatter(sx[sub_hi], sy[sub_hi], s=19, color=col, marker=mk, alpha=0.92,
                     edgecolors='white', lw=0.30, zorder=zo + 4)

for tr, lbl, col, mk in SEC_TRAITS:
    ax_a.scatter([], [], s=24, color=col, marker=mk, edgecolors='white', lw=0.3, label=lbl)

ax_a.axhline(-np.log10(5e-8), color='#B02A2A', ls='--', lw=0.85, zorder=10)
ax_a.axhline(-np.log10(5e-6), color='#777777', ls=':',  lw=0.75, zorder=10)
ax_a.text(total_len * 0.995, -np.log10(5e-8) + 0.22, r'$P=5\times10^{-8}$',
          fontsize=6.0, color='#B02A2A', ha='right', va='bottom')

sec_annots = [
    (17, 19178179,   9.494, '17p11.2 (EPN2)\nComp/Coop (& Emp_Seg)', '#B87A00', (14, 6, 'left')),
    (10, 134276428,  6.641, '10q26.3 (INPP5A)\nDAN–DMN (sugg.)',     '#4A7CB5', (14, 24, 'left')),
]
for c, pos, yv, txt, col, (dx, dy, ha) in sec_annots:
    xp = chr_off[c] + pos
    ax_a.annotate(txt, (xp, yv), xytext=(dx, dy), textcoords='offset points',
                  fontsize=6.0, fontweight='bold', color=col, ha=ha, va='center',
                  arrowprops=dict(arrowstyle='-', color=col, lw=0.6, alpha=0.8), zorder=12)

xt_chrs = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,20,22]
ax_a.set_xticks([chr_mid[c] for c in xt_chrs])
ax_a.set_xticklabels([str(c) for c in xt_chrs], fontsize=6.5)
ax_a.set_xlim(-GAP * 0.4, total_len + GAP * 0.4)
ax_a.set_ylim(0, 11.5)
ax_a.set_xlabel('Chromosome', fontsize=7.6)
ax_a.set_ylabel(r'$-\log_{10}(P)$', fontsize=7.8)
ax_a.set_title(r'Remaining secondary & benchmark GWAS (PLINK2; $N=25,490$ EUR, 8.6M SNPs)', fontsize=8.4, pad=15)
ax_a.legend(loc='lower center', bbox_to_anchor=(0.48, 1.005), ncol=4, fontsize=6.2,
            columnspacing=0.9, handletextpad=0.25)
plabel(ax_a, 'a', dx=-0.065, dy=1.08)

# Panels b & c: Exact Q-Q Plots
def plot_qq_group(ax, trait_list, title_s, ch):
    ax.plot([0, 7.4], [0, 7.4], color='#B02A2A', ls='--', lw=0.85, zorder=1)
    ymax = 8.0
    for tr, lbl, col, mk in trait_list:
        qd = pd.read_csv(f'{PDATA}/qq_{tr}.tsv.gz', sep='\t')
        ex = qd['expected_neglog10P'].to_numpy(float)
        ob = qd['observed_neglog10P'].to_numpy(float)
        ymax = max(ymax, float(ob.max()))
        lam = float(summ_df.loc[tr, 'lambda_gc'])
        icp = float(h2_df.loc[tr, 'intercept'])
        ax.scatter(ex, ob, s=6.5, color=col, marker=mk, alpha=0.80, edgecolors='none',
                   rasterized=True, zorder=3,
                   label=f'{lbl} ($\\lambda$={lam:.3f}, int={icp:.3f})')
    ax.set_xlim(0, 7.5); ax.set_ylim(0, ymax + 1.0)
    ax.set_xlabel(r'Expected $-\log_{10}(P)$', fontsize=7.5)
    ax.set_ylabel(r'Observed $-\log_{10}(P)$', fontsize=7.5)
    ax.set_title(title_s, fontsize=8.2, pad=5)
    ax.legend(loc='upper left', fontsize=5.5, frameon=True, facecolor='white', edgecolor='#E0E0E0',
              markerscale=1.35, handletextpad=0.22, labelspacing=0.20)
    plabel(ax, ch, dx=-0.14, dy=1.05)

plot_qq_group(fig.add_subplot(gs2[0, 0]), CORE_TRAITS, 'Q-Q plots: 5 main-figure phenotypes (all 8.6M SNPs)', 'b')
plot_qq_group(fig.add_subplot(gs2[0, 1]), SEC_TRAITS,  'Q-Q plots: 4 secondary & benchmark phenotypes', 'c')

# Panel d: Complete 9-Trait LDSC SNP h^2 (clean full-width barplot)
ax_d = fig.add_subplot(gs3[0, 0])
all9 = [
    ('Inter_vs_Intra_Comp', r'Inter/Intra',        '#2A9D8F'),
    ('Cortex_Comp_W',       r'Cortex $|W^-|$',     '#1F4E79'),
    ('CoopModel_W',         r'Coop-only $W^+$',    '#B85D3B'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$',    '#C84B31'),
    ('blk_DAN_DMN_comp_w',  r'DAN–DMN $|W^-|$',    '#4A7CB5'),
    ('Emp_Seg_All',         r'Emp_Seg_All (ref.)', '#525C65'),
    ('Coop_Control_W',      r'Cortex $W^+$',       '#7F8C8D'),
    ('Comp_Coop_Balance',   r'Comp/Coop',          '#D49A2A'),
    ('Comp_Asymmetry',      r'Comp Asym.',         '#8E44AD'),
]
xd = np.arange(len(all9))
ax_d.axhline(0, color='#555555', lw=0.75, ls='--')
for i, (tr, lbl, col) in enumerate(all9):
    row = h2_df.loc[tr]
    hv = float(row['SNP_h2_INT_scale']) * 100.0
    se = float(row['SE']) * 100.0
    icp = float(row['intercept'])
    ax_d.bar(i, hv, width=0.58, color=col, alpha=0.88, edgecolor='none', zorder=2)
    ax_d.errorbar(i, hv, yerr=1.96 * se, fmt='none', ecolor='#222222', elinewidth=0.95, capsize=2.4, zorder=3)
    ax_d.text(i, hv + 1.96 * se + 0.65, f'{hv:.1f}%\n(int={icp:.2f})', va='bottom', ha='center',
              fontsize=5.6, color='#222222')

ax_d.set_xticks(xd)
ax_d.set_xticklabels([x[1] for x in all9], fontsize=6.8, rotation=16, ha='right')
ax_d.set_ylim(-3.5, 27.0)
ax_d.set_yticks([0, 5, 10, 15, 20])
ax_d.set_ylabel(r'LDSC SNP $h^2$ (%, 95% CI)', fontsize=7.5)
ax_d.set_title(r'Complete 9-phenotype LDSC SNP heritability & intercept calibration ($N = 25,490$ EUR)', fontsize=8.2, pad=5)
plabel(ax_d, 'd', dx=-0.10, dy=1.06)

base = f'{OUT}/FigureS10_GWAS_Extended_Manhattan_QQ'
fig.savefig(base + '.pdf', dpi=300)
fig.savefig(base + '.svg', dpi=300)
fig.savefig(base + '.png', dpi=300)
plt.close(fig)
print(f'Saved clean 4-panel Figure S10: {base}.png')
