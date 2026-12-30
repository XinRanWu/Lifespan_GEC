#!/usr/bin/env python3
"""
Supplementary Figure S14: Downstream Functional Genomics, APOE Decomposition, and Cross-Disorder LDSC r_g.
  - S14a: MAGMA v1.10 gene-based association (18,127 genes x 5 traits): Competitive GEC hits vs Coop-only W+ control.
  - S14b: Individual-level APOE e4/e2 conditional decomposition of AD PRS & APOE4 x Age interaction (N = 25,490).
  - S14c: Full LDSC genetic correlation (r_g) matrix (8 GEC traits x 14 external GWAS; white = n.s.).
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
    'font.size': 9.2,
    'axes.titlesize': 9.6,
    'axes.labelsize': 8.8,
    'xtick.labelsize': 7.8,
    'ytick.labelsize': 7.8,
    'legend.fontsize': 7.2,
    'axes.linewidth': 0.85,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

GWAS  = '/path/to/Lifespan_GEC/full_cohort_data/gwas_results'
MAGMA = f'{GWAS}/magma_results'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/supp_figs_step3'
os.makedirs(OUT, exist_ok=True)

mag_df = pd.read_csv(f'{MAGMA}/TableS9j_MAGMA_GeneBased_Top50.csv')
rg_df  = pd.read_csv(f'{GWAS}/gwas_ldsc/results/TableS9h_LDSC_Genetic_Correlation_9x14.csv')
ap_df  = pd.read_csv(f'{GWAS}/TableS9i_APOE4_AD_PRS_Decomposition.csv').set_index('trait')

full_mag = {}
for tr in ['Inter_vs_Intra_Comp', 'Cortex_Comp_W', 'blk_FPN_DMN_comp_w', 'Comp_Coop_Balance', 'CoopModel_W']:
    d = pd.read_csv(f'{MAGMA}/magma_{tr}.genes.out', sep=r'\s+')
    p = d['P'].to_numpy(float)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    d['q_fdr'] = 1.0
    d.iloc[order, d.columns.get_loc('q_fdr')] = np.clip(adjusted, 0.0, 1.0)
    full_mag[tr] = d.set_index('GENE')

fig = plt.figure(figsize=(10.8, 11.8), dpi=300, facecolor='white')
gs1 = gridspec.GridSpec(1, 2, figure=fig, left=0.145, right=0.975, top=0.945, bottom=0.630,
                        width_ratios=[1.52, 0.96], wspace=0.35)
gs2 = gridspec.GridSpec(1, 2, figure=fig, left=0.145, right=0.975, top=0.535, bottom=0.345,
                        width_ratios=[1.08, 1.00], wspace=0.36)
gs3 = gridspec.GridSpec(1, 1, figure=fig, left=0.125, right=0.955, top=0.265, bottom=0.055)

def plabel(ax, ch, dx=-0.16, dy=1.06):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=13.5, fontweight='bold', va='bottom', ha='left')

# ==============================================================================
# Panel a (left & right): MAGMA v1.10 Gene-Based Association (18,127 genes)
# ==============================================================================
ax_a1 = fig.add_subplot(gs1[0, 0])
ax_a2 = fig.add_subplot(gs1[0, 1])

COMP_GENES = [
    ('EPN2',    '17p11.2'),
    ('SKIDA1',  '10p12.3'),
    ('MFAP4',   '17p11.2'),
    ('MAPK7',   '17p11.2'),
    ('MLLT10',  '10p12.3'),
    ('B9D1',    '17p11.2'),
    ('NAA15',   '4q31.1'),
    ('NDUFC1',  '4q31.1'),
    ('RAB33B',  '4q31.1'),
    ('DNAJC1',  '10p12.3'),
    ('MGARP',   '4q31.1'),
    ('SOX7',    '8p23.1'),
    ('ATP5J2',  '7q22.1'),
    ('CPSF4',   '7q22.1'),
    ('FOXO3',   '6q21'),
]
sym_to_id = mag_df[['SYMBOL', 'GENE']].drop_duplicates('SYMBOL').set_index('SYMBOL')['GENE'].to_dict()

COMP_SPECS = [
    ('Inter_vs_Intra_Comp', r'Inter/Intra',      '#2A9D8F', 'D'),
    ('Cortex_Comp_W',       r'Cortex $|W^-|$',   '#1F4E79', 'o'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$',  '#C84B31', 's'),
    ('Comp_Coop_Balance',   r'Comp/Coop',        '#D49A2A', '^'),
]

bonf_y = -np.log10(0.05 / 18127.0)  # 5.559
ax_a1.axvline(bonf_y, color='#B02A2A', ls='--', lw=0.95, zorder=1)
ax_a1.text(bonf_y + 0.08, 14.3, 'Bonf.\n(2.8e-6)', fontsize=6.4, color='#B02A2A', ha='left', va='bottom', linespacing=1.05)

y_g = np.arange(len(COMP_GENES))
for gi, (gsym, gloc) in enumerate(COMP_GENES):
    gid = sym_to_id[gsym]
    vals_row = []
    for tr, lbl, col, mk in COMP_SPECS:
        if gid in full_mag[tr].index:
            pv = float(full_mag[tr].loc[gid, 'P'])
            nlp = -np.log10(max(pv, 1e-300))
            vals_row.append((nlp, col, mk, float(full_mag[tr].loc[gid, 'q_fdr']) < 0.05))
    if vals_row:
        mx = max(v[0] for v in vals_row)
        ax_a1.hlines(gi, 0, mx, color='#D8DEE6', lw=1.1, zorder=1)
        for nlp, col, mk, significant in vals_row:
            if nlp >= 1.3:
                ax_a1.scatter(nlp, gi, s=34 if significant else 16, color=col, marker=mk,
                              alpha=0.92 if significant else 0.45,
                              edgecolors='white' if significant else 'none', lw=0.40, zorder=3)

for tr, lbl, col, mk in COMP_SPECS:
    ax_a1.scatter([], [], s=32, color=col, marker=mk, edgecolors='white', lw=0.35, label=lbl)

ax_a1.set_yticks(y_g)
ax_a1.set_yticklabels([f'{g} ({loc})' for g, loc in COMP_GENES], fontsize=7.8)
ax_a1.invert_yaxis()
ax_a1.set_xlim(0, 9.3)
ax_a1.set_xlabel(r'MAGMA gene-based $-\log_{10}(P)$ (18,127 genes)', fontsize=8.8)
ax_a1.set_title('Competitive-GEC MAGMA top genes (large: within-trait FDR < 0.05)', fontsize=9.0, pad=7)
ax_a1.legend(loc='lower right', fontsize=7.2, frameon=True, facecolor='white', edgecolor='#E0E0E0',
             handletextpad=0.25, labelspacing=0.25)
plabel(ax_a1, 'a', dx=-0.27, dy=1.04)

# Right sub-panel of a: Coop-only W+ control top 10 genes
coop_top = mag_df[mag_df['trait'] == 'CoopModel_W'].head(10).reset_index(drop=True)
y_c2 = np.arange(len(coop_top))
nlp_c2 = -np.log10(np.maximum(coop_top['P'].to_numpy(float), 1e-300))

ax_a2.axvline(bonf_y, color='#B02A2A', ls='--', lw=0.95, zorder=1)
ax_a2.hlines(y_c2, 0, nlp_c2, color='#E8CFC6', lw=1.3, zorder=2)
ax_a2.scatter(nlp_c2, y_c2, s=34, color='#B85D3B', marker='X', edgecolors='white', lw=0.35, zorder=3)

for i, r0 in coop_top.iterrows():
    if r0['SYMBOL'] in ('APOC1', 'TOMM40', 'APOE'):
        ax_a2.text(bonf_y + 0.16, i, 'chr19 APOE', fontsize=6.8, color='#8C3B1E',
                   va='center', ha='left', style='italic')

ax_a2.set_yticks(y_c2)
ax_a2.set_yticklabels([f"{r0['SYMBOL']} (chr{int(r0['CHR'])})" for _, r0 in coop_top.iterrows()], fontsize=7.8)
ax_a2.invert_yaxis()
ax_a2.set_xlim(0, 8.2)
ax_a2.set_xlabel(r'MAGMA $-\log_{10}(P)$ (0 Bonf., 0 FDR)', fontsize=8.8)
ax_a2.set_title(r'Control: Coop-only $W^+$ top 10 genes', fontsize=9.5, pad=7)
ax_a2.text(0.96, 0.05, '0 genes pass\nFDR < 0.05', transform=ax_a2.transAxes,
           ha='right', va='bottom', fontsize=7.2, color='#555555',
           bbox=dict(boxstyle='round,pad=0.26', fc='#FAF6F4', ec='#DFC7BE', lw=0.65))

# ==============================================================================
# Panel b (left & right): Individual-Level APOE e4/e2 Decomposition (N = 25,490)
# ==============================================================================
ax_b1 = fig.add_subplot(gs2[0, 0])
ax_b2 = fig.add_subplot(gs2[0, 1])

AP_TRAITS = [
    ('Inter_vs_Intra_Comp', r'Inter/Intra'),
    ('Cortex_Comp_W',       r'Cortex $|W^-|$'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$'),
    ('Coop_Control_W',      r'Cortex $W^+$'),
    ('CoopModel_W',         r'Coop-only $W^+$'),
    ('Emp_Seg_All',         r'Emp_Seg_All (ref.)'),
]
yc = np.arange(len(AP_TRAITS))
bh = 0.35

def p_star(p):
    if p < 1e-4: return '***'
    if p < 1e-2: return '**'
    if p < 0.05: return '*'
    return 'n.s.'

# Left of b: AD PRS effect before vs after adjusting for APOE e4 + e2
ax_b1.axvline(0.0, color='#555555', ls='--', lw=0.85)
b_alone = [float(ap_df.loc[t, 'AD_PRS_alone_beta'])   for t, _ in AP_TRAITS]
p_alone = [float(ap_df.loc[t, 'AD_PRS_alone_p'])      for t, _ in AP_TRAITS]
b_adj   = [float(ap_df.loc[t, 'AD_PRS_adjAPOE_beta']) for t, _ in AP_TRAITS]
p_adj   = [float(ap_df.loc[t, 'AD_PRS_adjAPOE_p'])    for t, _ in AP_TRAITS]

ax_b1.barh(yc - bh/2, b_alone, height=bh*0.92, color='#1F4E79', alpha=0.88, label='AD PRS alone')
ax_b1.barh(yc + bh/2, b_adj,   height=bh*0.92, color='#9BB7D4', alpha=0.90, label=r'AD PRS + APOE ($\varepsilon4,\varepsilon2$)')

for i in range(len(AP_TRAITS)):
    s1 = p_star(p_alone[i])
    s2 = p_star(p_adj[i])
    x1 = b_alone[i] - 0.0012 if b_alone[i] < 0 else b_alone[i] + 0.0012
    ax_b1.text(x1, yc[i] - bh/2, s1, va='center', ha='right' if b_alone[i] < 0 else 'left',
               fontsize=7.0, color='#1F4E79' if s1 != 'n.s.' else '#777777',
               fontweight='bold' if s1 != 'n.s.' else 'normal')
    x2 = b_adj[i] - 0.0012 if b_adj[i] < 0 else b_adj[i] + 0.0012
    ax_b1.text(x2, yc[i] + bh/2, s2, va='center', ha='right' if b_adj[i] < 0 else 'left',
               fontsize=7.0, color='#3A5F85' if s2 != 'n.s.' else '#777777',
               fontweight='bold' if s2 != 'n.s.' else 'normal')

ax_b1.axhline(2.5, color='#CCCCCC', lw=0.75, ls=':')
ax_b1.set_yticks(yc); ax_b1.set_yticklabels([x[1] for x in AP_TRAITS], fontsize=8.0)
ax_b1.invert_yaxis()
ax_b1.set_xlim(-0.036, 0.012)
ax_b1.set_xlabel(r'Standardized AD PRS $\beta$ ($N = 25,490$ EUR)', fontsize=8.6)
ax_b1.set_title(r'AD PRS decomposition: APOE $\varepsilon4/\varepsilon2$ mediation', fontsize=9.4, pad=20)
ax_b1.legend(loc='lower center', bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=7.2,
             frameon=False, columnspacing=0.9, handletextpad=0.35)
plabel(ax_b1, 'b', dx=-0.34, dy=1.12)

# Right of b: Direct APOE e4 dose effect vs APOE e4 x Age interaction
ax_b2.axvline(0.0, color='#555555', ls='--', lw=0.85)
e4_b = [float(ap_df.loc[t, 'APOE4_beta'])     for t, _ in AP_TRAITS]
e4_p = [float(ap_df.loc[t, 'APOE4_p'])        for t, _ in AP_TRAITS]
ix_b = [float(ap_df.loc[t, 'APOE4xAge_beta']) for t, _ in AP_TRAITS]
ix_p = [float(ap_df.loc[t, 'APOE4xAge_p'])    for t, _ in AP_TRAITS]

ax_b2.barh(yc - bh/2, e4_b, height=bh*0.92, color='#C84B31', alpha=0.88, label=r'APOE $\varepsilon4$ main effect')
ax_b2.barh(yc + bh/2, ix_b, height=bh*0.92, color='#E69F00', alpha=0.85, label=r'APOE $\varepsilon4 \times$ Age')
for i in range(len(AP_TRAITS)):
    s1 = p_star(e4_p[i])
    s2 = p_star(ix_p[i])
    x1 = e4_b[i] - 0.002 if e4_b[i] < 0 else e4_b[i] + 0.002
    ax_b2.text(x1, yc[i] - bh/2, s1, va='center', ha='right' if e4_b[i] < 0 else 'left',
               fontsize=7.0, color='#C84B31' if s1 != 'n.s.' else '#777777',
               fontweight='bold' if s1 != 'n.s.' else 'normal')
    x2 = ix_b[i] - 0.002 if ix_b[i] < 0 else ix_b[i] + 0.002
    ax_b2.text(x2, yc[i] + bh/2, s2, va='center', ha='right' if ix_b[i] < 0 else 'left',
               fontsize=7.0, color='#B87A00' if s2 != 'n.s.' else '#777777',
               fontweight='bold' if s2 != 'n.s.' else 'normal')

ax_b2.axhline(2.5, color='#CCCCCC', lw=0.75, ls=':')
ax_b2.set_yticks(yc); ax_b2.set_yticklabels([x[1] for x in AP_TRAITS], fontsize=8.0)
ax_b2.invert_yaxis()
ax_b2.set_xlim(-0.078, 0.022)
ax_b2.set_xlabel(r'Standardized $\beta$ per $\varepsilon4$ allele ($N = 25,490$)', fontsize=8.6)
ax_b2.set_title(r'Direct APOE $\varepsilon4$ & APOE $\varepsilon4 \times$ Age effects', fontsize=9.4, pad=20)
ax_b2.legend(loc='lower center', bbox_to_anchor=(0.48, 1.005), ncol=2, fontsize=7.2,
             frameon=False, columnspacing=0.9, handletextpad=0.35)

# ==============================================================================
# Panel c: Full 8 x 14 LDSC Genetic Correlation Matrix (r_g)
# ==============================================================================
ax_c = fig.add_subplot(gs3[0, 0])
gec8 = [
    ('Inter_vs_Intra_Comp', 'Inter/Intra'),
    ('Cortex_Comp_W',       r'Cortex $|W^-|$'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$'),
    ('blk_DAN_DMN_comp_w',  r'DAN–DMN $|W^-|$'),
    ('Comp_Coop_Balance',   'Comp/Coop'),
    ('CoopModel_W',         r'Coop-only $W^+$'),
    ('Coop_Control_W',      r'Cortex $W^+$'),
    ('Emp_Seg_All',         'Emp_Seg_All'),
]
ext14 = [
    ('Savage2018_Intelligence_GCST006250',      'Intel.\n2018'),
    ('Bellenguez2022_AD_GCST90027158',          'AD\n2022'),
    ('Kunkle_etal_Stage1_results',              'AD\n2019'),
    ('daner_PGC_SCZ_w3_90_0418b_ukbbdedupe',    'SCZ\n2022'),
    ('daner_bip_pgc3_nm_noukbiobank',           'BIP\n2021'),
    ('daner_pgc_mdd_meta_w2_no23andMe_rmUKBB',  'MDD\n2018'),
    ('ADHD2022_iPSYCH_deCODE_PGC',              'ADHD\n2023'),
    ('iPSYCH-PGC_ASD_Nov2017',                  'ASD\n2019'),
    ('Hatoum2023AddictionEuropean',             'Addict.\n2023'),
    ('anxiety.meta.full.fs.tbl',                'Anx.fs\n2016'),
    ('anxiety.meta.full.cc.tbl',                'Anx.cc\n2016'),
    ('TS_Oct2018',                              'TS\n2019'),
    ('ocs2024obsessive-compulsive_symptoms_daner_STR_NTR_SfS_TwinsUK_strometal.gz', 'OCS\n2024'),
    ('ocd_aug2017.gz',                          'OCD\n2018'),
]
M_c = np.zeros((len(gec8), len(ext14)))
P_c = np.ones((len(gec8), len(ext14)))
Q_c = np.ones((len(gec8), len(ext14)))
rg_idx = rg_df.set_index(['gec_trait', 'ext_trait'])
for ri, (gk, _) in enumerate(gec8):
    for ci, (ek, _) in enumerate(ext14):
        row = rg_idx.loc[(gk, ek)]
        M_c[ri, ci] = float(row['rg'])
        P_c[ri, ci] = float(row['p'])
        Q_c[ri, ci] = float(row['q_fdr_all'])

cmap_c = plt.cm.RdBu_r.copy(); cmap_c.set_bad('white')
M_c_plot = np.where(P_c < 0.05, np.clip(M_c, -0.42, 0.42), np.nan)
im_c = ax_c.imshow(M_c_plot, cmap=cmap_c, vmin=-0.42, vmax=0.42, aspect='auto')
for i in range(M_c.shape[0]):
    for j in range(M_c.shape[1]):
        rv, pv, qv = M_c[i, j], P_c[i, j], Q_c[i, j]
        if pv >= 0.05:
            ax_c.add_patch(mpl.patches.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                                 facecolor='white', edgecolor='#E2E6EC', lw=0.5))
        else:
            star = '**' if qv < 0.05 else '*'
            tc = 'white' if abs(rv) > 0.27 else '#111111'
            txt = f'{rv:+.2f}'.replace('0.', '.') + star
            ax_c.text(j, i, txt, ha='center', va='center', fontsize=7.2,
                      color=tc, fontweight='bold')

ax_c.axhline(4.5, color='#222222', lw=0.95)
ax_c.axhline(6.5, color='#666666', lw=0.75, ls=':')
ax_c.set_yticks(range(len(gec8))); ax_c.set_yticklabels([x[1] for x in gec8], fontsize=8.0)
ax_c.set_xticks(range(len(ext14))); ax_c.set_xticklabels([x[1] for x in ext14], fontsize=7.4)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_c.spines[sp].set_visible(True); ax_c.spines[sp].set_linewidth(0.6)
cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.022, pad=0.015)
cb_c.ax.tick_params(labelsize=7.4); cb_c.set_label(r'LDSC $r_g$ (white = n.s.)', fontsize=8.0)
ax_c.set_title(r'Full LDSC genetic correlation matrix (8 traits × 14 GWAS; *$p<0.05$, **$q_{\mathrm{FDR}}<0.05$; excl. APOE rs429358)',
               fontsize=9.2, pad=7)
plabel(ax_c, 'c', dx=-0.125, dy=1.06)

base = f'{OUT}/FigureS14_MAGMA_LDSC_APOE_Downstream'
fig.savefig(base + '.pdf', dpi=300)
fig.savefig(base + '.svg', dpi=300)
fig.savefig(base + '.png', dpi=300)
plt.close(fig)
print(f'Saved enlarged & reordered Figure S14: {base}.png')
