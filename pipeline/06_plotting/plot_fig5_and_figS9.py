#!/usr/bin/env python3
"""
Step 5 Plotting:
  - Main Figure 5 (Physiological, Molecular & Structural Basis of Competitive GEC Aging):
      a: FDR-significant Blood Hematology, Glycemia, Inflammation & Urine Biomarkers (N ~ 34k, Base+Age+dAge).
      b: Targeted Plasma Proteomics (N = 4,783, Base+Age+dAge+OlinkBatch+Fasting+ProteinNum):
         Significant AD/Aging proteins (GDF15, NPTX2, BCAN, NEFL, etc.) + proteome-wide FDR leads (IGDCC4, CDKN1A/p21).
      c: Brain Structural Atrophy, Cerebral Small-Vessel Disease (WMH) & WM Microstructure (N = 36,521, Base+Age).
      d: Formal Aging Mediation (Age -> Structure/WMH -> Competitive GEC Decline) including Joint Multi-Mediator Total %.
  - Supplementary Figure S9:
      a-d: Full 2,920-protein Olink Volcanos (Cortex |W-|, FPN-DMN |W-|, Inter/Intra, Cortex W+).
      e:   10-Organ OrganPAC (Nature Aging 2025) x 6 Core GEC Metrics heatmap.
      f:   Full 20-Protein Cell 2025 AD Proteomic Panel x 6 Core GEC Metrics heatmap.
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
    'font.size': 8.2,
    'axes.titlesize': 8.2,
    'axes.labelsize': 7.6,
    'xtick.labelsize': 6.8,
    'ytick.labelsize': 6.8,
    'legend.fontsize': 6.4,
    'axes.linewidth': 0.75,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
SMRI  = '/path/to/UKBiobank/sMRI'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/fig5_outputs'

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

def bh_fdr(pvals):
    p = np.asarray(pvals, float); n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0.0, 1.0)
    return out

# ------------------------------------------------------------------------------
# 1. Compute Joint Multi-Mediator Total % (All Structure + WMH + WM together)
# ------------------------------------------------------------------------------
CORE_ORDER = ['Cortex Comp |W-|', 'Comp Asym.', 'Comp/Coop', 'Inter/Intra', 'Cortex W+', 'FPN–DMN |W-|']
CORE_SHORT = [r'Cortex $|W^-|$', 'Comp Asym.', 'Comp/Coop', 'Inter/Intra', r'Cortex $W^+$', r'FPN–DMN $|W^-|$']

df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv',
                  usecols=['eid', 'Cortex_Comp_W', 'blk_FPN_DMN_comp_w', 'Inter_vs_Intra_Comp', 'sc_max', 'r_comp', 'sc_nnz', 'Emp_FBC_Cortex_Mean'])
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
aseg = pd.read_csv(f'{SMRI}/UKB_FSASEG_2_0_volume.csv',
                   usecols=['eid', 'Vol_M_TG_2_0', 'Vol_M_SCG_2_0', 'Vol_L_LV_2_0', 'Vol_R_LV_2_0', 'Vol_L_Hipp_2_0', 'Vol_R_Hipp_2_0'])
with open(f'{TBL}/UKB_BrainImagingVars.csv') as f:
    bi_hdr = [c.strip().strip('"') for c in f.readline().strip().split(',')]
fa_cols = [c for c in bi_hdr if c.startswith('FA_') and c.endswith('_2_0')]
md_cols = [c for c in bi_hdr if c.startswith('MD_') and c.endswith('_2_0')]
bi_df = pd.read_csv(f'{TBL}/UKB_BrainImagingVars.csv', usecols=['eid', 'WMHyperInt_WB_Total_2_0'] + fa_cols + md_cols)
gt = pd.read_csv(f'{SMRI}/UKB_Glasser360_thickness_2_0.txt', sep=r'\s+', skiprows=1, header=None)
gt_mean = pd.DataFrame({'eid': pd.to_numeric(gt.iloc[:, 0], errors='coerce').astype('Int64'),
                        'Mean_Cortical_Thick': gt.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').mean(axis=1)})

sm = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                    'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']], on='eid')
sm = sm.merge(aseg, on='eid', how='left').merge(bi_df, on='eid', how='left').merge(gt_mean, on='eid', how='left')
for c in ['BMI', 't1_vol_eTIV_2_0']: sm[c] = sm[c].fillna(sm[c].median())
sm['Total_GM_Vol']      = sm['Vol_M_TG_2_0']
sm['Lat_Ventricle_Vol'] = np.log1p(np.maximum(sm['Vol_L_LV_2_0'] + sm['Vol_R_LV_2_0'], 0))
sm['Hippocampus_Vol']   = sm['Vol_L_Hipp_2_0'] + sm['Vol_R_Hipp_2_0']
sm['Log_WMH_Vol']       = np.log1p(np.maximum(sm['WMHyperInt_WB_Total_2_0'], 0))
sm['Global_WM_FA']      = sm[fa_cols].apply(pd.to_numeric, errors='coerce').mean(axis=1)
sm['Global_WM_MD']      = sm[md_cols].apply(pd.to_numeric, errors='coerce').mean(axis=1)

site_mat = pd.get_dummies(sm['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)
C_noage = np.column_stack([np.ones(len(sm))] +
                          [zcol(sm[c]) for c in ['Sex_0_0', 'BMI', 't1_vol_eTIV_2_0',
                                                 'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0',
                                                 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']] +
                          [site_mat])
joint_cols = ['Log_WMH_Vol', 'Total_GM_Vol', 'Mean_Cortical_Thick', 'Lat_Ventricle_Vol',
              'Hippocampus_Vol', 'Global_WM_FA', 'Global_WM_MD', 'sc_nnz']
ok_j = np.all(np.isfinite(sm[joint_cols].to_numpy(float)), axis=1) & np.isfinite(sm['AgeAttend_2_0'])
CC_j = C_noage[ok_j]
Q_j, _ = np.linalg.qr(CC_j, mode='reduced')
xa_j = zcol(sm.loc[ok_j, 'AgeAttend_2_0'])
xa_j = xa_j - Q_j @ (Q_j.T @ xa_j); xa_j /= np.std(xa_j)
XM_j = np.column_stack([zcol(sm.loc[ok_j, c]) for c in joint_cols])
XM_j = XM_j - Q_j @ (Q_j.T @ XM_j)

joint_prop = {}
for tcol, tlbl in [('Cortex_Comp_W', 'Cortex Comp |W-|'), ('blk_FPN_DMN_comp_w', 'FPN–DMN |W-|'), ('Inter_vs_Intra_Comp', 'Inter/Intra')]:
    yy = zcol(sm.loc[ok_j, tcol])
    yy = yy - Q_j @ (Q_j.T @ yy); yy /= np.std(yy)
    c_tot = float(np.dot(xa_j, yy) / len(xa_j))
    X_full = np.column_stack([xa_j, XM_j])
    beta_f = np.linalg.lstsq(X_full, yy, rcond=None)[0]
    c_dir = float(beta_f[0])
    prop_all = (1.0 - c_dir / c_tot) * 100.0
    joint_prop[tlbl] = prop_all
    print(f"  Joint 8-Structure Mediation -> {tlbl:18s}: {prop_all:.2f}% (c_total={c_tot:+.4f} -> c_direct={c_dir:+.4f}, N={int(ok_j.sum())})")

# ------------------------------------------------------------------------------
# 2. Load Tables for Figure 5 & Figure S9
# ------------------------------------------------------------------------------
bio_df   = pd.read_csv(f'{OUT}/TableS8c_BloodUrine_65_Assoc.csv')
prot_df  = pd.read_csv(f'{OUT}/TableS8a_Proteomics_2920_Assoc.csv')
organ_df = pd.read_csv(f'{OUT}/TableS8b_OrganPAC_10Organs_Assoc.csv')
st_df    = pd.read_csv(f'{OUT}/TableS8d_Structure_GEC_Assoc.csv')
med_df   = pd.read_csv(f'{OUT}/TableS8e_Aging_Mediation_Structure.csv')

# Select crisp, non-redundant top FDR-significant Blood & Urine biomarkers grouped by physiology
BIO_SELECT = [
    ('Haemoglobin concentration',             'Haemoglobin',       'Oxygen & RBC'),
    ('Haematocrit percentage',                'Haematocrit %',     'Oxygen & RBC'),
    ('Red blood cell erythrocyte count',      'RBC count',         'Oxygen & RBC'),
    ('Mean corpuscular volume',               'MCV',               'Oxygen & RBC'),
    ('Immature reticulocyte fraction',        'Immature retic.',   'Oxygen & RBC'),
    ('Glycated haemoglobin HbA1c',            'HbA1c',             'Glycemia & Inflamm.'),
    ('Glucose',                               'Glucose',           'Glycemia & Inflamm.'),
    ('Monocyte count',                        'Monocytes',         'Glycemia & Inflamm.'),
    ('White blood cell leukocyte count',      'WBC count',         'Glycemia & Inflamm.'),
    ('Lymphocyte count',                      'Lymphocytes',       'Glycemia & Inflamm.'),
    ('Cholesterol',                           'Total cholesterol', 'Lipids & Liver'),
    ('LDL direct',                            'LDL cholesterol',   'Lipids & Liver'),
    ('Triglycerides',                         'Triglycerides',     'Lipids & Liver'),
    ('Alkaline phosphatase',                  'ALP',               'Lipids & Liver'),
    ('Creatinine enzymatic in urine',         'Urine creatinine',  'Urine & Renal'),
    ('Sodium in urine',                       'Urine sodium',      'Urine & Renal'),
    ('Potassium in urine',                    'Urine potassium',   'Urine & Renal'),
    ('Urate',                                 'Serum urate',       'Urine & Renal'),
]
M_bio = np.zeros((len(BIO_SELECT), len(CORE_ORDER)))
Q_bio = np.ones((len(BIO_SELECT), len(CORE_ORDER)))
for j, tlbl in enumerate(CORE_ORDER):
    sub = bio_df[bio_df['gec_trait'] == tlbl].set_index('biomarker')
    for i, (braw, _, _) in enumerate(BIO_SELECT):
        if braw in sub.index:
            M_bio[i, j] = sub.loc[braw, 'r']; Q_bio[i, j] = sub.loc[braw, 'q_fdr']

# Targeted Proteomics panel for Fig 5b:
# Top proteome-wide FDR leads (IGDCC4, CDKN1A, CC2D1A, BIRC2) + significant Cell 2025 AD/Aging proteins (GDF15, NPTX2, BCAN, NEFL, IL1RL1, LTBP2, MENT)
PROT_SELECT = [
    ('IGDCC4', 'IGDCC4 (Inter/Intra FDR*)'),
    ('CDKN1A', 'CDKN1A / p21 (W+ FDR*)'),
    ('CC2D1A', 'CC2D1A (W+ FDR*)'),
    ('BIRC2',  'BIRC2 (W+ FDR*)'),
    ('GDF15',  'GDF15 (AD/Aging)'),
    ('NPTX2',  'NPTX2 (Synaptic)'),
    ('BCAN',   'BCAN (ECM / PNN)'),
    ('NEFL',   'NEFL (Axonal injury)'),
    ('IL1RL1', 'IL1RL1 (Inflamm.)'),
    ('LTBP2',  'LTBP2 (Vascular ECM)'),
    ('MENT',   'MENT (Chromatin)'),
]
M_pr = np.zeros((len(PROT_SELECT), len(CORE_ORDER)))
P_pr = np.ones((len(PROT_SELECT), len(CORE_ORDER)))
Q_pr = np.ones((len(PROT_SELECT), len(CORE_ORDER)))
for j, tlbl in enumerate(CORE_ORDER):
    sub = prot_df[prot_df['gec_trait'] == tlbl].set_index('protein')
    for i, (gname, _) in enumerate(PROT_SELECT):
        if gname in sub.index:
            M_pr[i, j] = sub.loc[gname, 'r']
            P_pr[i, j] = sub.loc[gname, 'p']
            Q_pr[i, j] = sub.loc[gname, 'q_fdr']

# Structure heatmap for Fig 5c
ST_ORDER = [
    'Structural Edge Density', 'Mean Cortical FBC',
    'Log WMH Volume', 'Log Lateral Ventricles',
    'Total GM Volume', 'Mean Cortical Thickness',
    'Subcortical GM Volume', 'Hippocampus Volume',
    'Global WM FA', 'Global WM MD',
]
ST_SHORT = [
    'Structural edge density', 'Mean cortical FBC',
    'Log WMH volume', 'Log lateral ventricles',
    'Total GM volume', 'Mean cortical thickness',
    'Subcortical GM volume', 'Hippocampus volume',
    'Global WM FA', 'Global WM MD',
]
M_st = np.zeros((len(ST_ORDER), len(CORE_ORDER)))
Q_st = np.ones((len(ST_ORDER), len(CORE_ORDER)))
for j, tlbl in enumerate(CORE_ORDER):
    sub = st_df[st_df['gec_trait'] == tlbl].set_index('structure')
    for i, sname in enumerate(ST_ORDER):
        if sname in sub.index:
            M_st[i, j] = sub.loc[sname, 'r']; Q_st[i, j] = sub.loc[sname, 'q_fdr']

# ------------------------------------------------------------------------------
# 3. RENDER MAIN FIGURE 5 (8.2 in x 9.6 in, large crisp fonts)
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(8.2, 9.6), dpi=300, facecolor='white')
gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.22, 1.0], width_ratios=[1.05, 1.0],
                       hspace=0.42, wspace=0.58, left=0.175, right=0.955, top=0.95, bottom=0.08)

def plabel(ax, ch, dx=-0.34, dy=1.04):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')

# --- Panel a: Blood & Urine Biomarkers (FDR-significant core panel, N ~ 34k) ---
ax_a = fig.add_subplot(gs[0, 0])
im_a = ax_a.imshow(M_bio, cmap='RdBu_r', vmin=-0.048, vmax=0.048, aspect='auto')
for i in range(len(BIO_SELECT)):
    for j in range(len(CORE_ORDER)):
        rv, qv = M_bio[i, j], Q_bio[i, j]
        star = '***' if qv < 1e-3 else ('**' if qv < 1e-2 else ('*' if qv < 0.05 else ''))
        tc = 'white' if abs(rv) > 0.031 else '#111111'
        txt = (f'{rv:+.2f}'.replace('0.', '.') + star) if star else ''
        if txt:
            ax_a.text(j, i, txt, ha='center', va='center', fontsize=5.2, color=tc,
                      fontweight='bold' if qv < 1e-2 else 'normal')
# Domain dividers
for sep_y in [4.5, 9.5, 13.5]:
    ax_a.axhline(sep_y, color='#222222', lw=0.75)
ax_a.axvline(4.5, color='#222222', lw=0.75)
ax_a.set_yticks(range(len(BIO_SELECT)))
ax_a.set_yticklabels([x[1] for x in BIO_SELECT], fontsize=6.5)
ax_a.set_xticks(range(len(CORE_SHORT)))
ax_a.set_xticklabels(CORE_SHORT, rotation=32, ha='right', fontsize=6.4)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_a.spines[sp].set_visible(True); ax_a.spines[sp].set_linewidth(0.55)
ax_a.set_title('Blood & urine biomarkers (FDR $q<0.05$; $N\\approx34$k)', fontsize=7.8, pad=5)
cb_a = fig.colorbar(im_a, ax=ax_a, fraction=0.042, pad=0.025)
cb_a.ax.tick_params(labelsize=6.2); cb_a.set_label('Partial $r$ (Base+Age+$\\Delta$Age)', fontsize=6.6)
plabel(ax_a, 'a', dx=-0.42, dy=1.03)

# --- Panel b: Targeted Plasma Proteomics (N = 4,783, strict Olink covariates) ---
ax_b = fig.add_subplot(gs[0, 1])
im_b = ax_b.imshow(M_pr, cmap='RdBu_r', vmin=-0.078, vmax=0.078, aspect='auto')
for i in range(len(PROT_SELECT)):
    for j in range(len(CORE_ORDER)):
        rv, pv, qv = M_pr[i, j], P_pr[i, j], Q_pr[i, j]
        # '#' for proteome-wide FDR q<0.05, '*' for nominal p<0.05
        mark = '†' if qv < 0.05 else ('**' if pv < 0.005 else ('*' if pv < 0.05 else ''))
        tc = 'white' if abs(rv) > 0.050 else '#111111'
        if mark:
            txt = f'{rv:+.2f}'.replace('0.', '.') + mark
            ax_b.text(j, i, txt, ha='center', va='center', fontsize=5.3, color=tc,
                      fontweight='bold' if qv < 0.05 or pv < 0.005 else 'normal')
ax_b.axhline(3.5, color='#222222', lw=0.85)  # separate proteome-wide FDR leads vs Cell 2025 AD panel
ax_b.axvline(4.5, color='#222222', lw=0.75)
ax_b.set_yticks(range(len(PROT_SELECT)))
ax_b.set_yticklabels([x[1] for x in PROT_SELECT], fontsize=6.5)
ax_b.set_xticks(range(len(CORE_SHORT)))
ax_b.set_xticklabels(CORE_SHORT, rotation=32, ha='right', fontsize=6.4)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_b.spines[sp].set_visible(True); ax_b.spines[sp].set_linewidth(0.55)
ax_b.set_title('Plasma proteomics ($N=4,783$; †FDR, *$p<0.05$)', fontsize=7.6, pad=5)
cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.044, pad=0.025)
cb_b.ax.tick_params(labelsize=6.2); cb_b.set_label('Partial $r$ (Olink-adj.)', fontsize=6.6)
plabel(ax_b, 'b', dx=-0.50, dy=1.03)

# --- Panel c: Brain Structural Atrophy, WMH & WM Microstructure (N = 36,521) ---
ax_c = fig.add_subplot(gs[1, 0])
im_c = ax_c.imshow(M_st, cmap='RdBu_r', vmin=-0.28, vmax=0.28, aspect='auto')
for i in range(len(ST_ORDER)):
    for j in range(len(CORE_ORDER)):
        rv, qv = M_st[i, j], Q_st[i, j]
        star = '***' if qv < 1e-3 else ('**' if qv < 1e-2 else ('*' if qv < 0.05 else ''))
        tc = 'white' if abs(rv) > 0.16 else '#111111'
        txt = (f'{rv:+.2f}'.replace('0.', '.') + star) if abs(rv) >= 0.01 else ''
        if txt:
            ax_c.text(j, i, txt, ha='center', va='center', fontsize=5.2, color=tc,
                      fontweight='bold' if abs(rv) >= 0.07 else 'normal')
ax_c.axhline(1.5, color='#222222', lw=0.75)  # separate dMRI SC vs macro atrophy/WMH
ax_c.axvline(4.5, color='#222222', lw=0.75)
ax_c.set_yticks(range(len(ST_SHORT)))
ax_c.set_yticklabels(ST_SHORT, fontsize=6.5)
ax_c.set_xticks(range(len(CORE_SHORT)))
ax_c.set_xticklabels(CORE_SHORT, rotation=32, ha='right', fontsize=6.4)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_c.spines[sp].set_visible(True); ax_c.spines[sp].set_linewidth(0.55)
ax_c.set_title('Brain atrophy, WMH & WM integrity ($N=36,521$)', fontsize=7.8, pad=5)
cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.042, pad=0.025)
cb_c.ax.tick_params(labelsize=6.2); cb_c.set_label('Partial $r$ (Base+Age)', fontsize=6.6)
plabel(ax_c, 'c', dx=-0.42, dy=1.04)

# --- Panel d: Formal Aging Mediation (Age -> Structure -> Competitive GEC) ---
ax_d = fig.add_subplot(gs[1, 1])
med_order = [
    ('All 8 structures (joint)', None),
    ('Log WMH Volume',           'Log WMH volume'),
    ('Structural Edge Density',  'Structural edge density'),
    ('Total GM Volume',          'Total GM volume'),
    ('Log Lateral Ventricles',   'Log lateral ventricles'),
    ('Mean Cortical Thickness',  'Mean cortical thickness'),
    ('Global WM MD',             'Global WM MD'),
    ('Hippocampus Volume',       'Hippocampus volume'),
]
y_idx = np.arange(len(med_order))
bar_h = 0.26
med_traits = [
    ('Cortex Comp |W-|', r'Cortex $|W^-|$',  '#1F4E79', -bar_h),
    ('FPN–DMN |W-|',     r'FPN–DMN $|W^-|$', '#C84B31',  0.0),
    ('Inter/Intra',      r'Inter/Intra',     '#2A9D8F', +bar_h),
]
for tlbl, short_t, col_t, dy in med_traits:
    sub_m = med_df[med_df['gec_trait'] == tlbl].set_index('mediator')
    vals = []
    for m_raw, _ in med_order:
        if m_raw == 'All 8 structures (joint)':
            vals.append(min(joint_prop[tlbl], 100.0))  # cap display at 100% if full mediation >100%, annotate exact!
        else:
            vals.append(min(float(sub_m.loc[m_raw, 'prop_mediated_pct']), 100.0))
    bars = ax_d.barh(y_idx + dy, vals, height=bar_h * 0.92, color=col_t, alpha=0.88, label=short_t, edgecolor='none')
    # Annotate exact % on the Joint bar and Cortex |W-| bars
    for k_b, v_b in enumerate(vals):
        if k_b == 0:
            exact_v = joint_prop[tlbl]
            ax_d.text(v_b + 1.5, y_idx[k_b] + dy, f'{exact_v:.0f}%', va='center', ha='left', fontsize=5.3, color=col_t, fontweight='bold')
        elif tlbl == 'Cortex Comp |W-|':
            exact_v = float(sub_m.loc[med_order[k_b][0], 'prop_mediated_pct'])
            ax_d.text(v_b + 1.5, y_idx[k_b] + dy, f'{exact_v:.1f}%', va='center', ha='left', fontsize=5.1, color=col_t)

ax_d.axhline(0.5, color='#333333', ls='--', lw=0.75)
ax_d.set_yticks(y_idx)
ax_d.set_yticklabels([x[1] if x[1] else x[0] for x in med_order], fontsize=6.5)
ax_d.invert_yaxis()
ax_d.set_xlim(0, 118)
ax_d.set_xlabel('Aging effect mediated (%)', fontsize=7.4)
ax_d.set_title(r'Mediation: Age $\rightarrow$ Structure $\rightarrow$ Comp. GEC', fontsize=7.6, pad=5)
ax_d.legend(loc='lower right', fontsize=6.0, frameon=True, facecolor='white', edgecolor='#DDDDDD')
plabel(ax_d, 'd', dx=-0.50, dy=1.04)

f5_base = f'{OUT}/Figure5_Physiological_Molecular_Structural_Basis'
fig.savefig(f5_base + '.pdf', dpi=300)
fig.savefig(f5_base + '.svg', dpi=300)
fig.savefig(f5_base + '.png', dpi=300)
plt.close(fig)
print(f'Saved Figure 5: {f5_base}.png')

# ------------------------------------------------------------------------------
# 4. RENDER SUPPLEMENTARY FIGURE S9 (Full Proteomics Volcanos + OrganPAC + 20-AD Panel)
# ------------------------------------------------------------------------------
fig_s = plt.figure(figsize=(8.2, 10.0), dpi=300, facecolor='white')
gs_s = gridspec.GridSpec(3, 2, figure=fig_s, height_ratios=[1.0, 1.0, 1.35],
                         hspace=0.46, wspace=0.42, left=0.12, right=0.955, top=0.955, bottom=0.075)

def plabel_s(ax, ch, dx=-0.20, dy=1.06):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=11.0, fontweight='bold', va='bottom', ha='left')

vol_specs = [
    (0, 0, 'a', 'Cortex Comp |W-|', r'Olink 2,920 proteins: Cortex $|W^-|$ (0 FDR)'),
    (0, 1, 'b', 'FPN–DMN |W-|',     r'Olink 2,920 proteins: FPN–DMN $|W^-|$ (0 FDR)'),
    (1, 0, 'c', 'Inter/Intra',      r'Olink 2,920 proteins: Inter/Intra (1 FDR: IGDCC4)'),
    (1, 1, 'd', 'Cortex W+',        r'Olink 2,920 proteins: Cortex $W^+$ (30 FDR)'),
]
for r_i, c_i, ch, tlbl, ttl in vol_specs:
    ax = fig_s.add_subplot(gs_s[r_i, c_i])
    sub = prot_df[prot_df['gec_trait'] == tlbl].copy()
    sub['neglog10p'] = -np.log10(np.maximum(sub['p'], 1e-300))
    sig_fdr = sub['q_fdr'] < 0.05
    sig_nom = (~sig_fdr) & (sub['p'] < 1e-3)
    ax.scatter(sub.loc[~sig_fdr & ~sig_nom, 'r'], sub.loc[~sig_fdr & ~sig_nom, 'neglog10p'],
               s=6, color='#C0C6CC', alpha=0.55, edgecolors='none')
    ax.scatter(sub.loc[sig_nom, 'r'], sub.loc[sig_nom, 'neglog10p'],
               s=14, color='#E69F00', alpha=0.85, edgecolors='none')
    if sig_fdr.sum():
        ax.scatter(sub.loc[sig_fdr, 'r'], sub.loc[sig_fdr, 'neglog10p'],
                   s=22, color='#C84B31', alpha=0.95, edgecolors='white', lw=0.3, zorder=4)
        fdr_line = -np.log10(sub.loc[sig_fdr, 'p'].max())
        ax.axhline(fdr_line, color='#C84B31', ls='--', lw=0.75, alpha=0.8)
    ax.axhline(3.0, color='#999999', ls=':', lw=0.7)
    ax.axvline(0.0, color='#DDDDDD', lw=0.6)
    top4 = sub.sort_values('p').head(4).reset_index(drop=True)
    # Stagger y offsets cleanly so clustered dots never collide
    y_staggers = [10, 2, -6, -14]
    for k_l, row in top4.iterrows():
        dx_t = 6 if row['r'] >= 0 else -6
        ax.annotate(row['protein'], (row['r'], row['neglog10p']), xytext=(dx_t, y_staggers[k_l]),
                    textcoords='offset points', fontsize=5.6, color='#111111',
                    ha='left' if dx_t > 0 else 'right', va='center',
                    arrowprops=dict(arrowstyle='-', color='#AAAAAA', lw=0.4))
    ax.set_xlim(-0.095, 0.095)
    ax.set_ylim(0, max(sub['neglog10p'].max() * 1.18, 4.5))
    ax.set_xlabel('Partial $r$ (Olink-adj.)', fontsize=7.0)
    ax.set_ylabel(r'$-\log_{10}(p)$', fontsize=7.0)
    ax.set_title(ttl, fontsize=7.3, pad=4)
    plabel_s(ax, ch, dx=-0.18, dy=1.06)

# S9e: 10-Organ OrganPAC x 6 Core GEC Metrics
ax_e = fig_s.add_subplot(gs_s[2, 0])
org_order = sorted(organ_df['organ'].unique())
M_org = np.zeros((len(org_order), len(CORE_ORDER)))
P_org = np.ones((len(org_order), len(CORE_ORDER)))
Q_org = np.ones((len(org_order), len(CORE_ORDER)))
for j, tlbl in enumerate(CORE_ORDER):
    sub = organ_df[organ_df['gec_trait'] == tlbl].set_index('organ')
    for i, org in enumerate(org_order):
        if org in sub.index:
            M_org[i, j] = sub.loc[org, 'r']; P_org[i, j] = sub.loc[org, 'p']; Q_org[i, j] = sub.loc[org, 'q_fdr']
im_e = ax_e.imshow(M_org, cmap='RdBu_r', vmin=-0.06, vmax=0.06, aspect='auto')
for i in range(len(org_order)):
    for j in range(len(CORE_ORDER)):
        rv, pv, qv = M_org[i, j], P_org[i, j], Q_org[i, j]
        mk = '**' if qv < 0.05 else ('*' if pv < 0.05 else '')
        tc = 'white' if abs(rv) > 0.04 else '#111111'
        ax_e.text(j, i, f'{rv:+.2f}'.replace('0.', '.') + mk, ha='center', va='center', fontsize=5.2, color=tc,
                  fontweight='bold' if qv < 0.05 else 'normal')
ax_e.set_yticks(range(len(org_order))); ax_e.set_yticklabels(org_order, fontsize=6.5)
ax_e.set_xticks(range(len(CORE_SHORT))); ax_e.set_xticklabels(CORE_SHORT, rotation=32, ha='right', fontsize=6.2)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_e.spines[sp].set_visible(True); ax_e.spines[sp].set_linewidth(0.55)
ax_e.set_title('OrganPAC (10 organs; ** FDR, * $p<0.05$)', fontsize=7.4, pad=4)
cb_e = fig_s.colorbar(im_e, ax=ax_e, fraction=0.044, pad=0.025)
cb_e.ax.tick_params(labelsize=6.0); cb_e.set_label('Partial $r$', fontsize=6.5)
plabel_s(ax_e, 'e', dx=-0.28, dy=1.04)

# S9f: Full 20-Protein Cell 2025 AD Panel x 6 Core GEC Metrics
ax_f = fig_s.add_subplot(gs_s[2, 1])
AD_LIST = ["GDF15","NPTX2","BCAN","NEFL","IL1RL1","LTBP2","MENT","TCN1","BRK1","GFAP",
           "APOE","APOA2","CEND1","CST5","IGFBP2","LDLR","NPTXR","SNAP25","SYT1","VGF"]
M_ad = np.zeros((len(AD_LIST), len(CORE_ORDER)))
P_ad = np.ones((len(AD_LIST), len(CORE_ORDER)))
for j, tlbl in enumerate(CORE_ORDER):
    sub = prot_df[prot_df['gec_trait'] == tlbl].set_index('protein')
    for i, gname in enumerate(AD_LIST):
        if gname in sub.index:
            M_ad[i, j] = sub.loc[gname, 'r']; P_ad[i, j] = sub.loc[gname, 'p']
im_f = ax_f.imshow(M_ad, cmap='RdBu_r', vmin=-0.055, vmax=0.055, aspect='auto')
for i in range(len(AD_LIST)):
    for j in range(len(CORE_ORDER)):
        rv, pv = M_ad[i, j], P_ad[i, j]
        mk = '**' if pv < 0.005 else ('*' if pv < 0.05 else '')
        tc = 'white' if abs(rv) > 0.036 else '#111111'
        if mk:
            ax_f.text(j, i, f'{rv:+.2f}'.replace('0.', '.') + mk, ha='center', va='center', fontsize=4.8, color=tc,
                      fontweight='bold' if pv < 0.005 else 'normal')
ax_f.set_yticks(range(len(AD_LIST))); ax_f.set_yticklabels(AD_LIST, fontsize=5.8)
ax_f.set_xticks(range(len(CORE_SHORT))); ax_f.set_xticklabels(CORE_SHORT, rotation=32, ha='right', fontsize=6.2)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_f.spines[sp].set_visible(True); ax_f.spines[sp].set_linewidth(0.55)
ax_f.set_title('Cell 2025 20-protein AD panel (** $p<0.005$, * $p<0.05$)', fontsize=7.2, pad=4)
cb_f = fig_s.colorbar(im_f, ax=ax_f, fraction=0.044, pad=0.025)
cb_f.ax.tick_params(labelsize=6.0); cb_f.set_label('Partial $r$', fontsize=6.5)
plabel_s(ax_f, 'f', dx=-0.26, dy=1.04)

fs9_base = f'{OUT}/FigureS9_Proteomics_OrganPAC_Extended'
fig_s.savefig(fs9_base + '.pdf', dpi=300)
fig_s.savefig(fs9_base + '.svg', dpi=300)
fig_s.savefig(fs9_base + '.png', dpi=300)
plt.close(fig_s)
print(f'Saved Figure S9: {fs9_base}.png')
