#!/usr/bin/env python3
"""
Main Figure 6 (GWAS, Heritability & Enrichment, Gene PPI Network, PRS, Modifiable Exposome & Variance):
  Row 1 (GWAS Discovery, Heritability & Cross-Trait Gene Enrichment):
    - 6a: Multi-trait GWAS Manhattan plot of the 4 core phenotypes + Coop-only W+ contrast (N = 25,490 EUR, 8.6M SNPs).
    - 6b: Top: LDSC SNP heritability (h^2 +/- 95% CI, 5 core traits); Bottom: STRING / GWAS-Catalog enrichment (-log10 FDR, neutral slate palette).
  Row 2 (Gene-Level PPI Network & Polygenic Risk):
    - 6c: Competitive-GEC STRING v12 Circos radial module-arc PPI chord diagram (23 MAGMA FDR < 0.05 genes; PPI P = 0.028).
    - 6d: Multi-metric Forest/Dot Plot of all 11 FDR-significant UKB Standard PRS (36 PRS scanned; N = 36,504).
  Row 3 (Modifiable Exposome & Gene-vs-Environment Variance):
    - 6e: Multi-metric Modifiable Lifestyle & Exposome Volcano (128 factors x 4 core metrics; marker size ~ |r|).
    - 6f: Strict Leak-Free In-Fold 5-Fold CV Unique Variance Partitioning (Delta R^2, 95% bootstrap CI).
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
    'font.size': 9.6,
    'axes.titlesize': 10.0,
    'axes.labelsize': 9.0,
    'xtick.labelsize': 8.0,
    'ytick.labelsize': 8.0,
    'legend.fontsize': 7.2,
    'axes.linewidth': 0.85,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

OUT   = '/path/to/Lifespan_GEC/full_cohort_data/fig6_outputs'
GWAS  = '/path/to/Lifespan_GEC/full_cohort_data/gwas_results'
MAGMA = f'{GWAS}/magma_results'
PDATA = f'{GWAS}/plot_data/per_trait'

METRIC_SPECS = [
    ('Cortex Comp |W-|', r'Cortex $|W^-|$',  '#1F4E79', 'o', -0.27),
    ('FPN–DMN |W-|',     r'FPN–DMN $|W^-|$', '#C84B31', 's', -0.09),
    ('Inter/Intra',      r'Inter/Intra',     '#2A9D8F', 'D', +0.09),
    ('Cortex W+',        r'Cortex $W^+$',    '#7F8C8D', 'P', +0.27),
]
GWAS_CORE = [
    ('Cortex_Comp_W',       r'Cortex $|W^-|$',   '#1F4E79', 'o'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$',  '#C84B31', 's'),
    ('Inter_vs_Intra_Comp', r'Inter/Intra',      '#2A9D8F', 'D'),
    ('Coop_Control_W',      r'Cortex $W^+$',     '#7F8C8D', 'P'),
    ('CoopModel_W',         r'Coop-only $W^+$',  '#B85D3B', 'X'),
]
TEXT_COL = {
    'Cortex Comp |W-|': '#1F4E79',
    'FPN–DMN |W-|':     '#C84B31',
    'Inter/Intra':      '#1E7E73',
    'Cortex W+':        '#4D565B',
}

prs_df = pd.read_csv(f'{OUT}/TableS10a_UKB_36PRS_Assoc.csv')
exp_df = pd.read_csv(f'{OUT}/TableS10b_Exposome_Lifestyle_Assoc.csv')
h2_df  = pd.read_csv(f'{GWAS}/raw/heritability.tsv', sep='\t').set_index('trait')
str_df = pd.read_csv(f'{MAGMA}/STRING_MAGMA_FDR05_Enrichment.csv').set_index('term')
edg_df = pd.read_csv(f'{MAGMA}/STRING_MAGMA_FDR05_Edges.tsv', sep='\t')
mag_df = pd.read_csv(f'{MAGMA}/TableS9j_MAGMA_GeneBased_Top50.csv')

exp_df['factor_clean'] = exp_df['factor'].astype(str).str.strip().str.rstrip('.')
exp_df = exp_df.sort_values('p').drop_duplicates(subset=['gec_trait', 'factor_clean']).reset_index(drop=True)
exp_df['neglog10p'] = -np.log10(np.maximum(exp_df['p'], 1e-300))

man_dfs = {}
chr_max = {c: 0 for c in range(1, 23)}
for tr, _, _, _ in GWAS_CORE:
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

fig = plt.figure(figsize=(10.6, 12.9), dpi=300, facecolor='white')
gs_row1 = gridspec.GridSpec(1, 2, figure=fig, left=0.072, right=0.978, top=0.952, bottom=0.692,
                            width_ratios=[1.82, 1.08], wspace=0.40)
gs_row2 = gridspec.GridSpec(1, 2, figure=fig, left=0.068, right=0.978, top=0.614, bottom=0.350,
                            width_ratios=[1.20, 1.02], wspace=0.40)
gs_row3 = gridspec.GridSpec(1, 2, figure=fig, left=0.072, right=0.978, top=0.275, bottom=0.058,
                            width_ratios=[1.14, 1.06], wspace=0.29)

def plabel(ax, ch, dx=-0.12, dy=1.05):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=14.0, fontweight='bold', va='bottom', ha='left')

# ==============================================================================
# Panel a: Multi-Trait Core GWAS Manhattan Plot (N = 25,490 EUR, 8.6M SNPs)
# ==============================================================================
ax_m = fig.add_subplot(gs_row1[0, 0])
bg = man_dfs['Inter_vs_Intra_Comp']
bg = bg[bg['layer'] == 'background']
bg_x = bg['CHR'].map(chr_off).to_numpy(float) + bg['POS'].to_numpy(float)
bg_y = bg['neglog10p'].to_numpy(float)
odd_m = (bg['CHR'].to_numpy(int) % 2) == 1
ax_m.scatter(bg_x[odd_m],  bg_y[odd_m],  s=2.4, color='#C9D0D8', alpha=0.55, edgecolors='none', rasterized=True, zorder=1)
ax_m.scatter(bg_x[~odd_m], bg_y[~odd_m], s=2.4, color='#DFE4EA', alpha=0.55, edgecolors='none', rasterized=True, zorder=1)

draw_order = [
    ('Coop_Control_W',      r'Cortex $W^+$',    '#7F8C8D', 'P', 2),
    ('CoopModel_W',         r'Coop-only $W^+$', '#B85D3B', 'X', 3),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$', '#C84B31', 's', 4),
    ('Cortex_Comp_W',       r'Cortex $|W^-|$',  '#1F4E79', 'o', 5),
    ('Inter_vs_Intra_Comp', r'Inter/Intra',     '#2A9D8F', 'D', 6),
]
for tr, lbl, col, mk, zo in draw_order:
    sig = man_dfs[tr]
    sig = sig[sig['layer'] == 'signal']
    sx = sig['CHR'].map(chr_off).to_numpy(float) + sig['POS'].to_numpy(float)
    sy = sig['neglog10p'].to_numpy(float)
    sub_lo = sy < 7.30103
    sub_hi = ~sub_lo
    ax_m.scatter(sx[sub_lo], sy[sub_lo], s=7.0, color=col, marker=mk, alpha=0.42,
                 edgecolors='none', rasterized=True, zorder=zo)
    if sub_hi.any():
        ax_m.scatter(sx[sub_hi], sy[sub_hi], s=24, color=col, marker=mk, alpha=0.92,
                     edgecolors='white', lw=0.35, zorder=zo + 4)

for tr, lbl, col, mk in GWAS_CORE:
    ax_m.scatter([], [], s=32, color=col, marker=mk, edgecolors='white', lw=0.3, label=lbl)

ax_m.axhline(-np.log10(5e-8), color='#B02A2A', ls='--', lw=0.95, zorder=10)
ax_m.axhline(-np.log10(5e-6), color='#777777', ls=':',  lw=0.80, zorder=10)
ax_m.text(total_len * 0.995, -np.log10(5e-8) + 0.25, r'$P=5\times10^{-8}$',
          fontsize=7.0, color='#B02A2A', ha='right', va='bottom')

loci_annots = [
    (2,  114079248, 11.836, '2q14.1 (PAX8/IL1RN)\nCoop-only W+', '#B85D3B', ( 10,  2, 'left')),
    (16, 87225139,  14.587, '16q24.2\n(C16orf95)',           '#1E7E73', (-10,  0, 'right')),
    (10, 134276428,  9.172, '10q26.3\n(INPP5A)',             '#1F4E79', ( 16, 16, 'left')),
    (10, 21820453,   7.941, '10p12.31\n(MLLT10)',            '#1E7E73', (-16, 16, 'right')),
    (10, 96009182,   7.896, '10q23.33 (PLCE1)\nShared',      '#1F4E79', (-10, 38, 'right')),
    (17, 19178179,   7.491, '17p11.2 (EPN2)\nFPN–DMN & |W-|','#C84B31', ( 14, 18, 'left')),
]
for c, pos, yv, txt, col, (dx, dy, ha) in loci_annots:
    xp = chr_off[c] + pos
    ax_m.annotate(txt, (xp, yv), xytext=(dx, dy), textcoords='offset points',
                  fontsize=6.9, fontweight='bold', color=col, ha=ha, va='center',
                  arrowprops=dict(arrowstyle='-', color=col, lw=0.65, alpha=0.8), zorder=12)

xt_chrs = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,20,22]
ax_m.set_xticks([chr_mid[c] for c in xt_chrs])
ax_m.set_xticklabels([str(c) for c in xt_chrs], fontsize=7.4)
ax_m.set_xlim(-GAP * 0.4, total_len + GAP * 0.4)
ax_m.set_ylim(0, 16.4)
ax_m.set_xlabel('Chromosome', fontsize=9.0)
ax_m.set_ylabel(r'$-\log_{10}(P)$', fontsize=9.2)
ax_m.set_title(r'Core-phenotype GWAS (PLINK2; $N=25,490$ EUR, 8.6M SNPs)', fontsize=9.8, pad=20)
ax_m.legend(loc='lower center', bbox_to_anchor=(0.48, 1.005), ncol=5, fontsize=6.9,
            columnspacing=0.65, handletextpad=0.20)
plabel(ax_m, 'a', dx=-0.10, dy=1.08)

# ==============================================================================
# Panel b (stacked): Top = LDSC SNP h^2; Bottom = Pooled 23-Gene Enrichment (neutral slate)
# ==============================================================================
gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_row1[0, 1],
                                        height_ratios=[1.05, 1.00], hspace=0.68)
ax_h2 = fig.add_subplot(gs_b[0, 0])
ax_en = fig.add_subplot(gs_b[1, 0])

# Top of b: SNP Heritability (phenotype-colored)
h2_items = [
    ('Inter_vs_Intra_Comp', r'Inter/Intra',      '#2A9D8F'),
    ('Cortex_Comp_W',       r'Cortex $|W^-|$',   '#1F4E79'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$',  '#C84B31'),
    ('CoopModel_W',         r'Coop-only $W^+$',  '#B85D3B'),
    ('Coop_Control_W',      r'Cortex $W^+$',     '#7F8C8D'),
]
yh = np.arange(len(h2_items))
for i, (tr, lbl, col) in enumerate(h2_items):
    row = h2_df.loc[tr]
    hv = float(row['SNP_h2_INT_scale']) * 100.0
    se = float(row['SE']) * 100.0
    ax_h2.barh(i, hv, height=0.62, color=col, alpha=0.88, edgecolor='none', zorder=2)
    ax_h2.errorbar(hv, i, xerr=1.96 * se, fmt='none', ecolor='#222222',
                   elinewidth=0.95, capsize=2.0, zorder=3)
    ax_h2.text(hv + 1.96 * se + 0.55, i, f'{hv:.1f}%', va='center', ha='left',
               fontsize=7.1, fontweight='bold', color='#222222')

ax_h2.axhline(2.5, color='#CCCCCC', ls=':', lw=0.80)
ax_h2.set_yticks(yh)
ax_h2.set_yticklabels([x[1] for x in h2_items], fontsize=7.5)
ax_h2.invert_yaxis()
ax_h2.set_xlim(0, 29.0)
ax_h2.set_xticks([0, 5, 10, 15, 20])
ax_h2.tick_params(axis='x', labelsize=7.4)
ax_h2.set_xlabel(r'LDSC SNP $h^2$ (%, 95% CI)', fontsize=8.0, labelpad=2)
ax_h2.set_title(r'SNP heritability ($h^2_{\rm SNP}$)', fontsize=9.4, pad=5)
plabel(ax_h2, 'b', dx=-0.42, dy=1.10)

# Bottom of b: Pooled 23-gene enrichment (neutral slate palette — distinct from GEC trait colors!)
enrich_specs = [
    ('OBA:2045295',   'Brain connectivity',       '#3B4D61', 7),
    ('EFO:0007001',   'DHEA-S aging steroid',     '#5A6B7C', 4),
    ('PMID:35076988', 'Resting-state networks',   '#5A6B7C', 4),
    ('EFO:0006527',   'Smoking status',           '#7A8B9C', 7),
    ('EFO:0004318',   'Smoking behavior',         '#7A8B9C', 5),
]
ye = np.arange(len(enrich_specs))
vals_e = [-np.log10(float(str_df.loc[t, 'fdr'])) for t, _, _, _ in enrich_specs]
ax_en.axvline(-np.log10(0.05), color='#888888', ls=':', lw=0.85, zorder=1)
ax_en.barh(ye, vals_e, height=0.60, color=[x[2] for x in enrich_specs], alpha=0.90, edgecolor='none', zorder=2)
for i, (t, lbl, col, n_g) in enumerate(enrich_specs):
    fv = float(str_df.loc[t, 'fdr'])
    fstr = f'{fv:.1e}' if fv < 1e-3 else f'{fv:.3f}'
    ax_en.text(vals_e[i] + 0.08, i, f'q={fstr} (n={n_g})', va='center', ha='left', fontsize=6.5, color='#222222')

ax_en.set_yticks(ye)
ax_en.set_yticklabels([x[1] for x in enrich_specs], fontsize=7.3)
ax_en.invert_yaxis()
ax_en.set_xlim(0, 6.8)
ax_en.set_xticks([0, 1, 2, 3, 4])
ax_en.tick_params(axis='x', labelsize=7.4)
ax_en.set_xlabel(r'23 Comp. genes $-\log_{10}(\mathrm{FDR})$', fontsize=8.0, labelpad=2)
ax_en.set_title('Competitive-GEC gene enrichment', fontsize=9.0, pad=4)

# ==============================================================================
# Panel c: FUMA + MAGMA Multi-Evidence Gene Prioritization Matrix
# ==============================================================================
ax_pri = fig.add_subplot(gs_row2[0, 0])

# (gene, lead_trait, pos, eqtl, hic, magma_lvl[0=none,1=nom,2=fdr,3=bonf], prior_gwas, role_tag)
# Verified directly from TableS9l_FUMA_RiskLoci_MappedGenes.csv, TableS9j, & STRING_MAGMA_FDR05_Enrichment.csv
PRI_GENES = [
    ('MLLT10',   'Inter_vs_Intra_Comp', 1, 1, 1, 3, 1, 'Cortical dev. (10p12)'),
    ('SKIDA1',   'Inter_vs_Intra_Comp', 1, 0, 1, 3, 1, 'Cortical dev. (10p12)'),
    ('CASC10',   'Inter_vs_Intra_Comp', 1, 1, 1, 1, 0, 'Cerebellar eQTL (10p12)'),
    ('C16orf95', 'Inter_vs_Intra_Comp', 1, 0, 0, 1, 0, 'Lead 16q24.2 locus'),
    ('INPP5A',   'Cortex_Comp_W',       0, 1, 1, 0, 0, r'Synaptic IP$_3$/Ca$^{2+}$'),
    ('LGI1',     'Cortex_Comp_W',       0, 0, 1, 0, 0, 'Synaptic AMPA / Kv1'),
    ('EPN2',     'blk_FPN_DMN_comp_w',  1, 0, 0, 3, 1, 'Synaptic endocytosis'),
    ('B9D1',     'blk_FPN_DMN_comp_w',  1, 1, 0, 2, 1, 'Ciliary / RS-fMRI'),
    ('RNF112',   'blk_FPN_DMN_comp_w',  0, 1, 1, 0, 0, 'Neurodevelopment'),
    ('MAPK7',    'blk_FPN_DMN_comp_w',  1, 0, 0, 2, 1, 'ERK5 / RS-fMRI'),
    ('MFAP4',    'blk_FPN_DMN_comp_w',  1, 0, 1, 2, 0, 'Vascular matrix'),
    ('NDUFC1',   'Inter_vs_Intra_Comp', 0, 0, 0, 3, 0, 'Mito. Complex I'),
    ('NAA15',    'Inter_vs_Intra_Comp', 0, 0, 0, 3, 0, 'Neurodev. / N-acetyl.'),
    ('FOXO3',    'blk_FPN_DMN_comp_w',  0, 0, 0, 2, 1, 'Longevity / Brain conn.'),
    ('PLCE1',    'Cortex_Comp_W',       1, 1, 0, 1, 0, 'Shared WMH (Comp+Coop)'),
    ('IL1RN',    'CoopModel_W',         0, 0, 1, 0, 0, 'Coop-only 2q14 (IL-1)'),
]

TRAIT_STYLE = {
    'Inter_vs_Intra_Comp': ('#2A9D8F', 'D'),
    'Cortex_Comp_W':       ('#1F4E79', 'o'),
    'blk_FPN_DMN_comp_w':  ('#C84B31', 's'),
    'CoopModel_W':         ('#B85D3B', 'X'),
}
EVID_COLS = ['#1F4E79', '#2A9D8F', '#6C5CE7', '#C84B31', '#D49A2A']
EVID_LBLS = ['Pos.', 'Brain\neQTL', '3D\nHi-C', 'MAGMA', 'Prior\nGWAS']

n_g = len(PRI_GENES)
ax_pri.set_xlim(-0.85, 8.65)
ax_pri.set_ylim(n_g - 0.35, -0.85)

# Alternating subtle row shading & group separators
for gi in range(n_g):
    if gi % 2 == 1:
        ax_pri.axhspan(gi - 0.48, gi + 0.48, color='#F6F8FA', zorder=0, lw=0)
for sep_y, ls_s, lw_s, col_s in [(3.5, ':', 0.7, '#CBD5E1'), (5.5, ':', 0.7, '#CBD5E1'),
                                  (10.5, ':', 0.7, '#CBD5E1'), (13.5, '-', 0.85, '#94A3B8'),
                                  (14.5, '--', 0.9, '#B85D3B')]:
    ax_pri.axhline(sep_y, color=col_s, ls=ls_s, lw=lw_s, zorder=1)

# Plot evidence grid + lead trait marker + biological role tag
for gi, (gsym, tr, pos, eqtl, hic, mag_l, pgwas, role) in enumerate(PRI_GENES):
    tcol, tmk = TRAIT_STYLE[tr]
    # Lead trait icon at x = -0.45
    ax_pri.scatter(-0.45, gi, s=26, color=tcol, marker=tmk, edgecolors='white', lw=0.35, zorder=4)
    # 5 evidence columns at x = 0, 1, 2, 3, 4
    flags = [pos, eqtl, hic, mag_l, pgwas]
    for ci, val in enumerate(flags):
        if val == 0:
            ax_pri.scatter(ci, gi, s=11, color='#E2E8F0', marker='o', edgecolors='none', zorder=2)
        elif ci == 3:
            # MAGMA: 3=Bonf (filled dark square + star), 2=FDR (filled coral square), 1=nom (hollow)
            if val == 3:
                ax_pri.scatter(ci, gi, s=68, color='#B02A2A', marker='s', edgecolors='white', lw=0.45, zorder=4)
                ax_pri.text(ci, gi + 0.04, '*', color='white', fontsize=8.0, fontweight='bold',
                            ha='center', va='center', zorder=5)
            elif val == 2:
                ax_pri.scatter(ci, gi, s=56, color='#E07A5F', marker='s', edgecolors='white', lw=0.45, zorder=4)
            else:
                ax_pri.scatter(ci, gi, s=30, facecolors='white', edgecolors='#E07A5F', marker='s', lw=0.9, zorder=4)
        else:
            ax_pri.scatter(ci, gi, s=58, color=EVID_COLS[ci], marker='s', edgecolors='white', lw=0.45, zorder=4)
    # Biological role tag on the right
    rcol = '#A64B2A' if tr == 'CoopModel_W' else '#334155'
    ax_pri.text(4.62, gi, role, fontsize=6.7, color=rcol, va='center', ha='left',
                fontstyle='italic' if tr == 'CoopModel_W' else 'normal', zorder=4)

ax_pri.set_yticks(range(n_g))
ax_pri.set_yticklabels([g[0] for g in PRI_GENES], fontsize=7.4, fontweight='bold')
ax_pri.set_xticks([0, 1, 2, 3, 4])
ax_pri.set_xticklabels(EVID_LBLS, fontsize=7.1)
ax_pri.xaxis.tick_top()
ax_pri.tick_params(axis='x', length=0, pad=2)
ax_pri.tick_params(axis='y', length=0, pad=3)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_pri.spines[sp].set_visible(False)

ax_pri.set_title('Multi-evidence gene prioritization (FUMA + MAGMA)', fontsize=9.4, pad=24)
ax_pri.text(-0.80, n_g + 0.10,
            'Left marker = lead GEC trait (as in a)  ·  MAGMA: * Bonf., filled = FDR < 0.05, open = P < 1e-4',
            fontsize=6.1, color='#555555', ha='left', va='top')
plabel(ax_pri, 'c', dx=-0.16, dy=1.08)

# ==============================================================================
# Panel d: 36 UKB Standard PRS Forest/Dot Plot (all 11 FDR-significant PRS)
# ==============================================================================
ax_prs = fig.add_subplot(gs_row2[0, 1])
sig_prs_names = sorted(prs_df[prs_df['q_fdr'] < 0.05]['prs_name'].unique())
dom_rank = {'Neuro/Psych': 0, 'Cardiometabolic': 1, 'Sensory/Immune': 2, 'Anthropometric': 3}
prs_meta = prs_df[['prs_name', 'domain']].drop_duplicates().set_index('prs_name')
min_p_map = prs_df.groupby('prs_name')['p'].min().to_dict()
prs_order = sorted(sig_prs_names, key=lambda x: (dom_rank.get(prs_meta.loc[x, 'domain'], 9), min_p_map[x]))

for i in range(len(prs_order)):
    if i % 2 == 1:
        ax_prs.axhspan(i - 0.48, i + 0.48, color='#F4F6F8', zorder=0, lw=0)
ax_prs.axvline(0.0, color='#555555', ls='--', lw=0.85, zorder=1)

for tlbl, short_t, col_t, mk, dy in METRIC_SPECS:
    sub = prs_df[prs_df['gec_trait'] == tlbl].set_index('prs_name')
    for i, pname in enumerate(prs_order):
        r = sub.loc[pname]
        rv, pv, qv, nv = float(r['r']), float(r['p']), float(r['q_fdr']), float(r['N'])
        se = np.sqrt((1.0 - rv*rv) / max(nv - 25, 1))
        ci = 1.96 * se
        sf = 2 if qv < 0.05 else (1 if pv < 0.05 else 0)
        alpha_pt = 0.98 if sf == 2 else (0.72 if sf == 1 else 0.35)
        mfc_pt   = col_t if sf == 2 else 'white'
        ax_prs.errorbar(rv, i + dy, xerr=ci, fmt=mk, color=col_t, mfc=mfc_pt, mec=col_t, mew=0.70,
                        ms=3.6 if sf == 2 else 2.5, elinewidth=1.0 if sf >= 1 else 0.55, capsize=0,
                        alpha=alpha_pt, zorder=4 if sf == 2 else 2)
    ax_prs.plot([], [], marker=mk, ls='-', color=col_t, lw=0.95, ms=3.6, label=short_t)

ax_prs.axhline(2.5, color='#CCCCCC', lw=0.80, ls='-')
ax_prs.axhline(6.5, color='#CCCCCC', lw=0.80, ls='-')

short_prs = [p.replace('Primary open-angle glauc.', 'Glaucoma (POAG)').replace('Age-related macular deg.', 'Macular degen.')
             for p in prs_order]
ax_prs.set_yticks(range(len(prs_order)))
ax_prs.set_yticklabels(short_prs, fontsize=7.8)
ax_prs.invert_yaxis()
ax_prs.set_ylim(len(prs_order) - 0.42, -0.55)
ax_prs.set_xlim(-0.039, 0.033)
ax_prs.set_xticks([-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03])
ax_prs.set_xlabel('Partial $r$ (95% CI; Base+Age+PC1–10)', fontsize=8.8)
ax_prs.set_title('UKB Standard PRS (filled = FDR $q<0.05$; $N=36.5$k)', fontsize=9.4, pad=20)
ax_prs.legend(loc='lower center', bbox_to_anchor=(0.48, 1.005), fontsize=6.8, ncol=4, frameon=False,
              handlelength=1.0, columnspacing=0.55, handletextpad=0.20)
plabel(ax_prs, 'd', dx=-0.42, dy=1.08)

# ==============================================================================
# Panel e: Multi-Metric Lifestyle & Exposome Volcano (128 factors x 4 core metrics)
# ==============================================================================
ax_vol = fig.add_subplot(gs_row3[0, 0])
ax_vol.axvline(0.0, color='#CCCCCC', lw=0.75, zorder=0)

ns_e = exp_df[exp_df['q_fdr'] >= 0.05]
ns_sz = 7.0 + 420.0 * np.abs(ns_e['r'].to_numpy(float))
ax_vol.scatter(ns_e['r'], ns_e['neglog10p'], s=ns_sz, color='#D0D5DC', alpha=0.42, edgecolors='none', zorder=1)
fdr_e_p = exp_df[exp_df['q_fdr'] < 0.05]['p'].max()
ax_vol.axhline(-np.log10(fdr_e_p), color='#888888', ls=':', lw=0.85, zorder=1)
ax_vol.text(-0.050, -np.log10(fdr_e_p) + 0.24, 'BH-FDR $q<0.05$', fontsize=7.0, color='#555555', ha='left')

for tlbl, short_t, col_t, mk, _ in METRIC_SPECS:
    sub = exp_df[(exp_df['gec_trait'] == tlbl) & (exp_df['q_fdr'] < 0.05)]
    sz_sub = 12.0 + 1050.0 * np.abs(sub['r'].to_numpy(float))
    ax_vol.scatter(sub['r'], sub['neglog10p'], s=sz_sub, color=col_t, marker=mk,
                   alpha=0.88, edgecolors='white', lw=0.38, label=short_t, zorder=3)

exp_annots = [
    ('Inter/Intra',      'Nap during day',                             'Nap during day',    ( 6,  4, 'left')),
    ('Inter/Intra',      'Risk taking',                                'Risk taking',       (-6,  8, 'right')),
    ('FPN–DMN |W-|',     'Daytime dozing / sleeping (narcolepsy)',     'Daytime dozing',    ( 6,  2, 'left')),
    ('FPN–DMN |W-|',     'Alcohol intake frequency',                   'Alcohol freq.',     ( 6,  6, 'left')),
    ('Cortex Comp |W-|', 'Alcohol intake frequency',                   'Alcohol freq.',     ( 6, -8, 'left')),
    ('Inter/Intra',      'Usual walking pace',                         'Walking pace',      (-6,  9, 'right')),
    ('Cortex Comp |W-|', 'Usual walking pace',                         'Walking pace',      (-6, -2, 'right')),
    ('Inter/Intra',      'Townsend deprivation index',                 'Deprivation (TDI)', ( 6, -2, 'left')),
    ('FPN–DMN |W-|',     'Pack years of smoking',                      'Smoking pack-yr',   (-4, 12, 'center')),
    ('Inter/Intra',      'Cheese intake',                              'Cheese intake',     (-8, -15, 'right')),
]
for tlbl, fac, disp, (dx, dy, ha) in exp_annots:
    hit = exp_df[(exp_df['gec_trait'] == tlbl) & (exp_df['factor_clean'] == fac)]
    if len(hit):
        r0 = hit.iloc[0]
        ax_vol.annotate(disp, (r0['r'], r0['neglog10p']), xytext=(dx, dy), textcoords='offset points',
                        fontsize=7.3, color=TEXT_COL[tlbl], fontweight='bold', ha=ha, va='center',
                        arrowprops=dict(arrowstyle='-', color=TEXT_COL[tlbl], lw=0.60, alpha=0.65))

ax_vol.set_xlim(-0.053, 0.041)
ax_vol.set_ylim(0, 13.2)
ax_vol.set_xlabel(r'Partial $r$ (Base + Age [+ $\Delta$Age])', fontsize=8.8)
ax_vol.set_ylabel(r'$-\log_{10}(p)$', fontsize=9.0)
ax_vol.set_title(r'Modifiable lifestyle & exposome (128 factors; $N\approx36$k; size $\propto |r|$)', fontsize=9.2, pad=7)
ax_vol.legend(loc='upper right', fontsize=7.0, frameon=True, facecolor='white', edgecolor='#E0E0E0',
              handletextpad=0.3, labelspacing=0.28)
plabel(ax_vol, 'e', dx=-0.125, dy=1.05)

# ==============================================================================
# Panel f: Strict Leak-Free In-Fold 5-Fold CV Unique Variance Partitioning
# ==============================================================================
ax_vp = fig.add_subplot(gs_row3[0, 1])
vp_rev = pd.read_csv('/path/to/Lifespan_GEC/full_cohort_data/review_revisions/Rev2_LeakFree_Variance_Partitioning.csv')
vp_order = ['Cortex |W-|', 'FPN–DMN |W-|', 'Inter/Intra', 'Cortex W+']
vp_short = [r'Cortex $|W^-|$', r'FPN–DMN $|W^-|$', 'Inter/Intra', r'Cortex $W^+$']
vp_idx = vp_rev.set_index('trait').loc[vp_order]

x_d = np.arange(len(vp_order))
w_d = 0.20
blocks = [
    ('PRS36',     'Genetics (36 PRS)',       '#7B4EA3', -1.5*w_d),
    ('Lifestyle', 'Modifiable lifestyle',    '#2A9D8F', -0.5*w_d),
    ('EnvSocio',  'Socioecon. & env.',       '#E69F00', +0.5*w_d),
    ('VascMetab', 'Vascular & metabolic',    '#C84B31', +1.5*w_d),
]
ax_vp.axhline(0.0, color='#555555', lw=0.80, ls='-', zorder=1)
for bkey, blbl, bcol_hex, dx in blocks:
    vals = vp_idx[f'{bkey}_uniq_dR2_pct'].to_numpy(float)
    lo   = vals - vp_idx[f'{bkey}_uniq_CI_lo'].to_numpy(float)
    hi   = vp_idx[f'{bkey}_uniq_CI_hi'].to_numpy(float) - vals
    ax_vp.bar(x_d + dx, vals, width=w_d * 0.90, color=bcol_hex, alpha=0.88, label=blbl, edgecolor='none', zorder=2)
    ax_vp.errorbar(x_d + dx, vals, yerr=[np.maximum(lo, 0), np.maximum(hi, 0)],
                   fmt='none', ecolor='#222222', elinewidth=0.80, capsize=1.4, zorder=3)

ax_vp.axvline(2.5, color='#333333', ls='--', lw=0.80)
ax_vp.set_xticks(x_d)
ax_vp.set_xticklabels(vp_short, rotation=22, ha='right', fontsize=8.0)
y_lo_d = min(vp_idx[[f'{b[0]}_uniq_CI_lo' for b in blocks]].min().min() - 0.025, -0.08)
y_hi_d = max(vp_idx[[f'{b[0]}_uniq_CI_hi' for b in blocks]].max().max() + 0.055, 0.46)
ax_vp.set_ylim(y_lo_d, y_hi_d)
ax_vp.set_ylabel(r'Leak-free in-fold unique $\Delta R^2$ (%)', fontsize=8.8)
ax_vp.set_title('Unique variance (Drop-one-block CV; 95% CI)', fontsize=9.4, pad=7)
ax_vp.legend(loc='upper right', fontsize=6.9, frameon=True, facecolor='white', edgecolor='#DDDDDD')
ax_vp.text(0.03, 0.95, 'Common baseline:\nAge + Confounds +\nPC1–10 + Array',
           transform=ax_vp.transAxes, ha='left', va='top', fontsize=6.8, color='#444444',
           bbox=dict(boxstyle='round,pad=0.22', fc='#F6F8FA', ec='#D0D7DE', lw=0.55))
plabel(ax_vp, 'f', dx=-0.16, dy=1.05)

f6_base = f'{OUT}/Figure6_Genetics_PRS_Exposome_Variance'
fig.savefig(f6_base + '.pdf', dpi=300)
fig.savefig(f6_base + '.svg', dpi=300)
fig.savefig(f6_base + '.png', dpi=300)
plt.close(fig)
print(f'Saved enlarged & color-corrected 6-panel Figure 6: {f6_base}.png')
