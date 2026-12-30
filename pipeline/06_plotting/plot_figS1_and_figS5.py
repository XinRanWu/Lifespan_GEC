#!/usr/bin/env python3
"""
Step 2b: Generate Supplementary Figures S1 and S5 (+ Tables S1 and S2) on full UKB cohort (N = 36,521).
  - Fig S1: CONSORT exclusion breakdown, 360-cortex & 16-subcortex regional model-fit QC (r_region),
            and subcortical aging sensitivity (intact 16-nucleus Subcortex vs SubHi vs 5 anatomical sub-circuits).
  - Fig S5: Conditional & 5-fold CV variance explained (R^2) of Structural FBC and Static FC
            predicting Cooperative W+ vs Competitive |W-| (macro + all 36 network blocks + within-subject spatial).
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import t as t_dist
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from nilearn import plotting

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

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/supp_figs_step2'
SURF  = '/path/to/UKBiobank/atlas/fsLR32k'
os.makedirs(OUT, exist_ok=True)

COL_COMP = '#1F5A99'
COL_COOP = '#C85A32'
COL_TEAL = '#2A9D8F'
COL_GREY = '#6E7781'
NET_NAMES = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN', 'Sub']

# ------------------------------------------------------------------------------
# Load data & build Base confound design matrix (N = 36,521)
# ------------------------------------------------------------------------------
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv')
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
df  = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                     'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']],
                on='eid', how='inner')
for c in ['BMI', 't1_vol_eTIV_2_0']:
    df[c] = df[c].fillna(df[c].median())

site_d = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
base_cols_no_age = ['Sex_0_0', 'BMI', 't1_vol_eTIV_2_0', 'fmri_all_mean_2_0',
                    'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']
base_cols_with_age = ['AgeAttend_2_0'] + base_cols_no_age

def build_X(cols):
    X = np.column_stack([(df[c].to_numpy(dtype=float) - df[c].mean()) / (df[c].std() + 1e-12) for c in cols] +
                        [site_d[c].to_numpy(dtype=float) for c in site_d.columns])
    return X

X_no_age = np.column_stack([np.ones(len(df)), build_X(base_cols_no_age)])
X_base   = build_X(base_cols_with_age)  # without intercept for sklearn
age_v    = df['AgeAttend_2_0'].to_numpy(dtype=float)

def partial_r(y, x, C):
    ry = y - C @ np.linalg.lstsq(C, y, rcond=None)[0]
    rx = x - C @ np.linalg.lstsq(C, x, rcond=None)[0]
    r  = float(np.corrcoef(rx, ry)[0, 1])
    dof = len(y) - C.shape[1] - 1
    tv = r * np.sqrt(dof / max(1.0 - r * r, 1e-12))
    p  = float(2.0 * t_dist.sf(abs(tv), dof))
    # 95% Fisher-z CI
    z  = np.arctanh(np.clip(r, -0.9999, 0.9999))
    se = 1.0 / np.sqrt(max(dof - 2, 1))
    return r, p, float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))

# ==============================================================================
# FIGURE S1: CONSORT + 376-node Regional Fit QC (r_region) + Subcortex Sensitivity
# ==============================================================================
print('--- Building Figure S1 & Table S1 ---')
err2 = pd.read_csv(f'{STEP1}/full_cohort_errors_inst2.csv')
err3 = pd.read_csv(f'{STEP1}/full_cohort_errors_inst3.csv')
gm   = np.load(f'{STEP1}/ukb_gec_group_matrices.npz', allow_pickle=True)
roi_names = gm['roi_names'].astype(str)
rr2_m, rr2_sd = gm['r_region_inst2_mean'], gm['r_region_inst2_sd']
rr3_m, rr3_sd = gm['r_region_inst3_mean'], gm['r_region_inst3_sd']

# Table S1: Exact step-by-step CONSORT exclusion & QC summary
e2_cnt = err2['error_type'].value_counts()
e3_cnt = err3['error_type'].value_counts()
t1_rows = [
    {'step': '1. UKB MRI available (fMRI+dMRI / Repeat fMRI)', 'Inst2_N': 40433, 'Inst3_N': 4598},
    {'step': '2a. Excluded: fMRI mean motion > 0.25 mm', 'Inst2_N': -1422, 'Inst3_N': -152},
    {'step': '2b. Excluded: dMRI outlier slices > 185', 'Inst2_N': -341, 'Inst3_N': 0},
    {'step': '2. Passed imaging & demographic QC', 'Inst2_N': 38670, 'Inst3_N': 4446},
    {'step': '3a. Excluded: Zero-std or NaN BOLD ROI', 'Inst2_N': -int(e2_cnt.get('NaNOrZeroStdROI', 0)), 'Inst3_N': -int(e3_cnt.get('NaNOrZeroStdROI', 0))},
    {'step': '3b. Excluded: Missing dMRI FBC matrix', 'Inst2_N': -int(e2_cnt.get('MissingDMRI', 0)), 'Inst3_N': -int(e3_cnt.get('MissingDMRI', 0))},
    {'step': '3c. Excluded: Missing Glasser/Tian TS or index mismatch', 'Inst2_N': -int(e2_cnt.get('MissingGlasserTS', 0) + e2_cnt.get('MissingTianTS', 0) + e2_cnt.get('IndexError', 0)), 'Inst3_N': 0},
    {'step': '4. Final completed dual-model 376-node GEC', 'Inst2_N': int(len(df2)), 'Inst3_N': 2825},
    {'step': '5. Paired longitudinal cohort (Inst2 & Inst3)', 'Inst2_N': 2494, 'Inst3_N': 2494},
]
pd.DataFrame(t1_rows).to_csv(f'{OUT}/TableS1_CONSORT_QC_Summary.csv', index=False)

# Subcortical aging sensitivity (intact 16-nucleus Subcortex vs SubHi vs 5 anatomical sub-circuits)
sub_specs = [
    ('blk_Sub_Sub_comp_w', None),  # skip intra-sub
]
sub_items = [
    ('All 16 Subcortex (intact)',  df[[f'blk_{n}_Sub_comp_w' for n in NET_NAMES[:7]]].mean(axis=1).to_numpy()),
    ('High-fit subset (r ≥ 0.30)', df['sub_SubHi_comp_w'].to_numpy()),
    ('Hippocampus ↔ Cortex',       df['sub_Hipp_comp_w'].to_numpy()),
    ('Thalamus ↔ Cortex',          df['sub_Thalamus_comp_w'].to_numpy()),
    ('Striatum ↔ Cortex',          df['sub_Striatum_comp_w'].to_numpy()),
    ('Amygdala ↔ Cortex',          df['sub_Amygdala_comp_w'].to_numpy()),
    ('GP / NAc ↔ Cortex',          df['sub_GP_NAc_comp_w'].to_numpy()),
]
sub_stats = []
for lbl, vec in sub_items:
    r, p, lo, hi = partial_r(vec, age_v, X_no_age)
    sub_stats.append({'circuit': lbl, 'partial_r_age': r, 'ci_lo': lo, 'ci_hi': hi, 'p_val': p})
sub_stat_df = pd.DataFrame(sub_stats)
print('Subcortical aging sensitivity (N = 36,521, Base confounds):')
for _, s in sub_stat_df.iterrows():
    print(f"  {s['circuit']:28s}: r = {s['partial_r_age']:+.4f} [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}], p = {s['p_val']:.2e}")

# Load fsLR-32k surface for Panel b
hcp = sio.loadmat('/path/to/UKBiobank/atlas/HCPMMP_atlas_info.mat', simplify_cells=True)
g_labels = hcp['glasser2016'].astype(int)
lbl_L, lbl_R = g_labels[:32492], g_labels[32492:]
mesh_L = os.path.join(SURF, 'tpl-fsLR_den-32k_hemi-L_inflated.surf.gii')
mesh_R = os.path.join(SURF, 'tpl-fsLR_den-32k_hemi-R_inflated.surf.gii')

def parcel_to_surf(vals360):
    sL = np.full(32492, np.nan); sR = np.full(32492, np.nan)
    sL[lbl_L > 0] = vals360[lbl_L[lbl_L > 0] - 1]
    sR[lbl_R > 0] = vals360[lbl_R[lbl_R > 0] - 1]
    return sL, sR

fig1 = plt.figure(figsize=(7.09, 6.45), dpi=300, facecolor='white')
gs1_outer = gridspec.GridSpec(2, 1, figure=fig1, height_ratios=[1.0, 1.28],
                              hspace=0.34, left=0.13, right=0.92, top=0.94, bottom=0.08)
gs1_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs1_outer[0], width_ratios=[1.0, 1.12], wspace=0.16)
gs1_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs1_outer[1], width_ratios=[1.0, 1.05], wspace=0.54)

def plabel(ax, ch, dx=-0.22, dy=1.06):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left')

# Panel a: CONSORT step-by-step sample-selection flowchart (generous vertical spacing)
ax1a = fig1.add_subplot(gs1_top[0])
ax1a.set_xlim(-0.2, 10.6)
ax1a.set_ylim(-0.2, 10.4)
ax1a.axis('off')
ax1a.set_title('CONSORT sample selection & QC flow', pad=4)

def draw_box(ax, x, y, w, h, text, fc='#EDF3FA', ec=COL_COMP, tc='#111111', fs=5.0, fw='normal', lw=0.75):
    box = mpl.patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.12,rounding_size=0.22',
                                     facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs, fontweight=fw, color=tc, linespacing=1.24)

def draw_arrow(ax, x1, y1, x2, y2, color='#555555'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=0.75, mutation_scale=7, shrinkA=0, shrinkB=0))

# Row 1 (top): y = 8.35..9.95
draw_box(ax1a, 0.0, 8.35, 4.65, 1.60,
         'UK Biobank MRI available\nInst2 (fMRI+dMRI): n = 40,433\nInst3 (Repeat fMRI): n = 4,598',
         fc='#F4F6F8', ec='#555555', fs=5.0, fw='bold')
draw_arrow(ax1a, 2.32, 8.20, 2.32, 6.20)

# Step 2 exclusion box (right, centered at y=7.15): y = 6.25..8.05
draw_arrow(ax1a, 2.32, 7.15, 5.20, 7.15, color=COL_COOP)
draw_box(ax1a, 5.35, 6.25, 5.05, 1.80,
         'Motion & dMRI QC excl.\nInst2: −1,763 (mot > 0.25mm: 1,422;\n  dMRI outlier > 185: 341)\nInst3: −152 (mot > 0.25mm)',
         fc='#FDF3F0', ec=COL_COOP, fs=4.65, lw=0.65)

# Row 2 (middle): y = 4.45..6.05
draw_box(ax1a, 0.0, 4.45, 4.65, 1.60,
         'Passed imaging & demo QC\nInst2: n = 38,670\nInst3: n = 4,446',
         fc='#EDF3FA', ec=COL_COMP, fs=5.0, fw='bold')
draw_arrow(ax1a, 2.32, 4.30, 2.32, 2.15)

# Step 3 exclusion box (right, centered at y=3.20): y = 2.40..4.25
draw_arrow(ax1a, 2.32, 3.30, 5.20, 3.30, color=COL_COOP)
draw_box(ax1a, 5.35, 2.40, 5.05, 1.85,
         'Alignment & ROI validation excl.\nInst2: −2,149 (zero-std ROI: 1,565;\n  no dMRI: 544; TS/idx: 40)\nInst3: −1,621 (no dMRI: 1,543; ROI: 78)',
         fc='#FDF3F0', ec=COL_COOP, fs=4.6, lw=0.65)

# Row 3 (bottom): y = 0.05..1.85 (clean ~0.55 gap below Step 3 exclusion box!)
draw_box(ax1a, 0.0, 0.05, 4.65, 1.80,
         'Final Dual-Model GEC\nInst2 (Baseline): N = 36,521\nInst3 (Follow-up): N = 2,825',
         fc='#1F5A99', ec='#1F5A99', tc='white', fs=5.1, fw='bold', lw=0.9)

# Paired longitudinal box (bottom-right): y = 0.05..1.85
draw_arrow(ax1a, 4.80, 0.95, 5.20, 0.95, color=COL_TEAL)
draw_box(ax1a, 5.35, 0.05, 5.05, 1.80,
         'Longitudinal Paired\n(Inst2 ∩ Inst3, ~2.5 yr)\nN = 2,494 subjects',
         fc='#E8F5F3', ec=COL_TEAL, tc='#124E47', fs=5.1, fw='bold', lw=0.8)

plabel(ax1a, 'a', dx=-0.12, dy=1.06)

# Panel b: 360-cortex regional fit r_region on fsLR-32k (2x2 + spacer + colorbar)
gs1b = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=gs1_top[1],
                                        width_ratios=[1, 1, 0.14, 0.08], hspace=-0.08, wspace=-0.12)
sL_rr, sR_rr = parcel_to_surf(rr2_m[:360])
b_views = [(0, 0, 'left', mesh_L, 'lateral'), (0, 1, 'left', mesh_L, 'medial'),
           (1, 0, 'right', mesh_R, 'lateral'), (1, 1, 'right', mesh_R, 'medial')]
r_axes = []
vmin_rr, vmax_rr = 0.35, 0.78
for ri, ci, hemi, mfp, vw in b_views:
    axs = fig1.add_subplot(gs1b[ri, ci], projection='3d')
    axs.set_facecolor('none')
    plotting.plot_surf_stat_map(mfp, sL_rr if hemi == 'left' else sR_rr, hemi=hemi, view=vw,
                                cmap='viridis', vmin=vmin_rr, vmax=vmax_rr, colorbar=False, axes=axs, darkness=0.55)
    axs.set_facecolor('none')
    axs.dist = 5.1
    r_axes.append(axs)
bb0 = r_axes[0].get_position(); bb1 = r_axes[1].get_position()
fig1.text(0.5*(bb0.x0 + bb1.x1), bb0.y1 + 0.008,
          f'Cortical regional fit $r_{{\\mathrm{{region}}}}$ (mean = {rr2_m[:360].mean():.3f})',
          fontsize=7.2, ha='center', va='bottom')
fig1.text(bb0.x0 - 0.025, bb0.y1 + 0.012, 'b', fontsize=9.5, fontweight='bold', ha='left', va='bottom')
cax_b = fig1.add_subplot(gs1b[:, 3])
sm_b = ScalarMappable(cmap='viridis', norm=Normalize(vmin=vmin_rr, vmax=vmax_rr))
sm_b.set_array([])
cb_b = fig1.colorbar(sm_b, cax=cax_b)
cb_b.ax.tick_params(labelsize=5.5, length=2, pad=1.5)
cb_b.set_label(r'$r_{\mathrm{region}}$', fontsize=6.0)

# Panel c: All 16 Tian-S1 subcortical nuclei r_region (Inst2 + Inst3)
ax1c = fig1.add_subplot(gs1_bot[0])
sub_idx = np.arange(360, 376)
order_sub = sub_idx[np.argsort(rr2_m[sub_idx])[::-1]]
ys = np.arange(16)
ax1c.errorbar(rr2_m[order_sub], ys - 0.14, xerr=rr2_sd[order_sub], fmt='o', ms=3.2, elinewidth=0.7,
              color=COL_COMP, capsize=0, label='Inst2 (N = 36,521)')
ax1c.errorbar(rr3_m[order_sub], ys + 0.14, xerr=rr3_sd[order_sub], fmt='s', ms=2.6, elinewidth=0.6,
              color=COL_COOP, alpha=0.8, capsize=0, label='Inst3 (N = 2,825)')
ax1c.axvline(rr2_m[:360].mean(), color='#444444', ls='--', lw=0.7, label=f'Cortex mean ({rr2_m[:360].mean():.2f})')
ax1c.axvline(0.30, color='#999999', ls=':', lw=0.7, label='High-fit ref (0.30)')
ax1c.set_yticks(ys); ax1c.set_yticklabels(roi_names[order_sub], fontsize=5.5)
ax1c.invert_yaxis()
ax1c.set_xlim(-0.22, 0.88)
ax1c.set_xlabel(r'Regional model-fit fidelity ($r_{\mathrm{region}}$, mean ± s.d.)')
ax1c.set_title('All 16 Tian-S1 subcortical nuclei QC', pad=4)
ax1c.legend(loc='lower right', fontsize=5.2)
plabel(ax1c, 'c', dx=-0.34, dy=1.04)

# Panel d: Subcortical aging sensitivity (intact 16 vs SubHi vs 5 sub-circuits)
ax1d = fig1.add_subplot(gs1_bot[1])
yd = np.arange(len(sub_stat_df))
cols_d = [COL_COMP, COL_TEAL] + [COL_COMP]*3 + [COL_GREY]*2
for i, row in sub_stat_df.iterrows():
    ax1d.errorbar(row['partial_r_age'], i,
                  xerr=[[row['partial_r_age'] - row['ci_lo']], [row['ci_hi'] - row['partial_r_age']]],
                  fmt='o', ms=4.5, color=cols_d[i], elinewidth=1.1, capsize=2.5)
    ax1d.text(row['ci_hi'] + 0.006, i, f"{row['partial_r_age']:+.3f}", va='center', fontsize=5.6, color='#222222')
ax1d.axvline(0, color='#444444', ls='--', lw=0.7)
ax1d.axhline(1.5, color='#CCCCCC', ls=':', lw=0.7)
ax1d.set_yticks(yd); ax1d.set_yticklabels(sub_stat_df['circuit'], fontsize=5.8)
ax1d.invert_yaxis()
ax1d.set_xlim(-0.22, 0.06)
ax1d.set_xlabel(r'Age partial correlation ($r$, 95% CI, Base confounds)')
ax1d.set_title('Subcortical aging sensitivity (N = 36,521)', pad=4)
plabel(ax1d, 'd', dx=-0.50, dy=1.04)

f1_base = f'{OUT}/FigureS1_CONSORT_RegionalFit_QC'
fig1.savefig(f1_base + '.pdf', dpi=300)
fig1.savefig(f1_base + '.svg', dpi=300)
fig1.savefig(f1_base + '.png', dpi=300)
plt.close(fig1)
print(f'Saved Fig S1: {f1_base}.png')

# ==============================================================================
# FIGURE S5: Conditional Variance Explained (R^2) of FBC & Static FC on GEC
# ==============================================================================
print('\n--- Building Figure S5 & Table S2 ---')
kf = KFold(n_splits=5, shuffle=True, random_state=42)

def cv_r2(X, y):
    preds = np.empty_like(y, dtype=float)
    for tr, te in kf.split(X):
        m = LinearRegression().fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot)

# Macro features: Base vs +FBC vs +FC vs +FBC+FC
X_fbc_g = df[['Emp_FBC_Cortex_Mean', 'sc_nnz', 'sc_mean']].to_numpy(dtype=float)
X_fc_g  = df[['global_fc_emp', 'Emp_FC_Pos_Mean', 'Emp_FC_Neg_Mean', 'Emp_Seg_All']].to_numpy(dtype=float)
macro_specs = [
    ('Coop_Control_W',     'Cooperative\n(W+)'),
    ('Cortex_Comp_W',      'Competitive\n(|W-|)'),
    ('Comp_Coop_Balance',  'Comp/Coop\nBalance'),
    ('Comp_Asymmetry',     'Comp\nAsymmetry'),
    ('Inter_vs_Intra_Comp','Inter/Intra\nComp'),
]
macro_r2 = []
for col, lbl in macro_specs:
    y = df[col].to_numpy(dtype=float)
    r2_base = cv_r2(X_base, y)
    r2_fbc  = cv_r2(np.hstack([X_base, X_fbc_g]), y)
    r2_fc   = cv_r2(np.hstack([X_base, X_fc_g]), y)
    r2_both = cv_r2(np.hstack([X_base, X_fbc_g, X_fc_g]), y)
    macro_r2.append({
        'level': 'Macro', 'target': col, 'label': lbl,
        'R2_base': r2_base, 'R2_plus_FBC': r2_fbc, 'R2_plus_FC': r2_fc, 'R2_plus_FBC_FC': r2_both,
        'dR2_FBC': max(0.0, r2_fbc - r2_base),
        'dR2_FC': max(0.0, r2_fc - r2_base),
        'dR2_FBC_FC': max(0.0, r2_both - r2_base),
    })
    print(f"  Macro {col:22s}: Base={r2_base*100:.1f}%, +FBC={r2_fbc*100:.1f}%, +FC={r2_fc*100:.1f}%, +Both={r2_both*100:.1f}% (dR2={(r2_both-r2_base)*100:.1f}%)")

# All 36 8x8 network blocks: conditional dR2 of local FBC + local FC predicting Coop W+ vs Comp |W-|
blk_r2 = []
mat_uniq_comp = np.full((8, 8), np.nan)
mat_dr2_coop  = np.full((8, 8), np.nan)
for a in range(8):
    for b in range(a, 8):
        key = f'blk_{NET_NAMES[a]}_{NET_NAMES[b]}'
        x_loc = df[[f'{key}_fbc', f'{key}_fc']].to_numpy(dtype=float)
        X_full = np.hstack([X_base, x_loc])
        # Coop W+
        yp = df[f'{key}_coop_w'].to_numpy(dtype=float)
        r2p_0 = cv_r2(X_base, yp); r2p_1 = cv_r2(X_full, yp)
        # Comp |W-|
        yn = df[f'{key}_comp_w'].to_numpy(dtype=float)
        r2n_0 = cv_r2(X_base, yn); r2n_1 = cv_r2(X_full, yn)
        dr2_p = max(0.0, r2p_1 - r2p_0)
        dr2_n = max(0.0, r2n_1 - r2n_0)
        blk_r2.append({
            'level': 'Block', 'target': f'{NET_NAMES[a]}-{NET_NAMES[b]}', 'a': a, 'b': b,
            'R2_base_coop': r2p_0, 'R2_full_coop': r2p_1, 'dR2_coop': dr2_p,
            'R2_base_comp': r2n_0, 'R2_full_comp': r2n_1, 'dR2_comp': dr2_n,
            'unique_comp_pct': (1.0 - r2n_1) * 100.0,
        })
        mat_uniq_comp[a, b] = mat_uniq_comp[b, a] = (1.0 - r2n_1) * 100.0
        mat_dr2_coop[a, b]  = mat_dr2_coop[b, a]  = dr2_p * 100.0

blk_df = pd.DataFrame(blk_r2)
pd.concat([pd.DataFrame(macro_r2), blk_df], ignore_index=True).to_csv(f'{OUT}/TableS2_Conditional_R2_FBC_FC.csv', index=False)
print(f"  36 Blocks median dR2(FBC+FC): Coop W+ = {blk_df['dR2_coop'].median()*100:.1f}% vs Comp |W-| = {blk_df['dR2_comp'].median()*100:.1f}%")

# Within-subject / group-average spatial R^2 (376x376 upper triangle, SC>0 edges)
Gp_g = gm['GEC_comp_pos'].astype(float); Gn_g = gm['GEC_comp_neg'].astype(float)
FBC_g = gm['FBC'].astype(float); FC_g = gm['FC_emp'].astype(float)
iu376 = np.triu_indices(376, 1)
sc_m = FBC_g[iu376] > 0
gp_u = 0.5*(Gp_g + Gp_g.T)[iu376][sc_m]
gn_u = 0.5*(Gn_g + Gn_g.T)[iu376][sc_m]
fbc_u = FBC_g[iu376][sc_m]
fc_u  = FC_g[iu376][sc_m]
X_sp = np.column_stack([fbc_u, fc_u])
sp_r2 = {
    'Coop ~ FBC':       float(np.corrcoef(gp_u, fbc_u)[0, 1]**2) * 100,
    'Coop ~ FC':        float(np.corrcoef(gp_u, fc_u)[0, 1]**2) * 100,
    'Coop ~ FBC+FC':    float(LinearRegression().fit(X_sp, gp_u).score(X_sp, gp_u)) * 100,
    'Comp ~ FBC':       float(np.corrcoef(gn_u, fbc_u)[0, 1]**2) * 100,
    'Comp ~ FC':        float(np.corrcoef(gn_u, fc_u)[0, 1]**2) * 100,
    'Comp ~ FBC+FC':    float(LinearRegression().fit(X_sp, gn_u).score(X_sp, gn_u)) * 100,
}
print('  Group-mean spatial R^2 (%):', {k: round(v, 2) for k, v in sp_r2.items()})

# Plot Fig S5 (180 mm x 145 mm, 2x2)
fig5 = plt.figure(figsize=(7.09, 5.75), dpi=300, facecolor='white')
gs5 = gridspec.GridSpec(2, 2, figure=fig5, hspace=0.40, wspace=0.32,
                        left=0.09, right=0.95, top=0.93, bottom=0.10)

# Panel a: Macro incremental 5-fold CV dR2
ax5a = fig5.add_subplot(gs5[0, 0])
mdf = pd.DataFrame(macro_r2)
xm = np.arange(len(mdf))
w = 0.25
ax5a.bar(xm - w, mdf['dR2_FBC']*100, width=w, color=COL_TEAL, alpha=0.88, label='+ Structural FBC')
ax5a.bar(xm,     mdf['dR2_FC']*100,  width=w, color=COL_GREY, alpha=0.82, label='+ Static FC')
ax5a.bar(xm + w, mdf['dR2_FBC_FC']*100, width=w, color=COL_COMP, alpha=0.90, label='+ FBC & Static FC')
for i, v in enumerate(mdf['dR2_FBC_FC']*100):
    ax5a.text(i + w, v + 1.0, f'{v:.1f}%', ha='center', va='bottom', fontsize=5.3, color=COL_COMP, fontweight='bold')
ax5a.set_xticks(xm); ax5a.set_xticklabels(mdf['label'], fontsize=5.5)
ax5a.set_ylim(0, max(mdf['dR2_FBC_FC']*100)*1.24)
ax5a.set_ylabel(r'Incremental 5-fold CV $\Delta R^2$ (%)')
ax5a.set_title('Macro variance explained beyond Base confounds', pad=4)
ax5a.legend(loc='upper right', fontsize=5.3)
ax5a.text(-0.18, 1.06, 'a', transform=ax5a.transAxes, fontsize=9.5, fontweight='bold')

# Panel b: 36-block paired scatter of dR2(FBC+FC) on Coop W+ vs Comp |W-|
ax5b = fig5.add_subplot(gs5[0, 1])
ax5b.scatter(blk_df['dR2_comp']*100, blk_df['dR2_coop']*100, s=26, color=COL_COMP, alpha=0.80, edgecolors='white', lw=0.4)
lim_b = max(blk_df['dR2_coop'].max(), blk_df['dR2_comp'].max()) * 108
ax5b.plot([0, lim_b], [0, lim_b], color='#888888', ls='--', lw=0.8)
lbl_offsets = {
    'SN-DMN':  (6, 5),
    'DAN-DMN': (7, -2),
    'FPN-DMN': (7, -9),
    'DMN-DMN': (18, 2),
    'Vis-Vis': (8, -9),
    'FPN-FPN': (6, -3),
}
for _, r in blk_df.iterrows():
    if r['target'] in lbl_offsets:
        ax5b.annotate(r['target'], (r['dR2_comp']*100, r['dR2_coop']*100),
                      xytext=lbl_offsets[r['target']], textcoords='offset points',
                      fontsize=5.2, color='#222222',
                      arrowprops=dict(arrowstyle='-', color='#999999', lw=0.4) if r['target'] in ('DMN-DMN','FPN-DMN') else None)
ax5b.text(0.97, 0.08,
          f"Median across 36 blocks:\nCoop $W^+$: {blk_df['dR2_coop'].median()*100:.1f}%\nComp $|W^-|$: {blk_df['dR2_comp'].median()*100:.1f}%",
          transform=ax5b.transAxes, ha='right', va='bottom', fontsize=5.6,
          bbox=dict(boxstyle='round,pad=0.25', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))
ax5b.set_xlim(0, lim_b); ax5b.set_ylim(0, lim_b)
ax5b.set_xlabel(r'Competitive $|W^-|$ $\Delta R^2_{\mathrm{FBC+FC}}$ (%)')
ax5b.set_ylabel(r'Cooperative $W^+$ $\Delta R^2_{\mathrm{FBC+FC}}$ (%)')
ax5b.set_title('36 network blocks: Coop vs Comp redundancy', pad=4)
ax5b.text(-0.18, 1.06, 'b', transform=ax5b.transAxes, fontsize=9.5, fontweight='bold')

# Panel c: 8x8 heatmap of unique unexplained variance in Competitive |W-| (1 - R^2_full)
ax5c = fig5.add_subplot(gs5[1, 0])
im5 = ax5c.imshow(mat_uniq_comp, cmap='PuBu', vmin=70, vmax=100, aspect='equal')
ax5c.set_xticks(range(8)); ax5c.set_xticklabels(NET_NAMES, rotation=45, ha='right', fontsize=5.6)
ax5c.set_yticks(range(8)); ax5c.set_yticklabels(NET_NAMES, fontsize=5.6)
ax5c.set_title(r'Unique Competitive $|W^-|$ variance ($1 - R^2_{\mathrm{full}}$, %)', pad=4)
cb5 = fig5.colorbar(im5, ax=ax5c, fraction=0.046, pad=0.04)
cb5.ax.tick_params(labelsize=5.5)
for sp in ['top', 'right', 'bottom', 'left']:
    ax5c.spines[sp].set_visible(True); ax5c.spines[sp].set_linewidth(0.5)
ax5c.text(-0.22, 1.06, 'c', transform=ax5c.transAxes, fontsize=9.5, fontweight='bold')

# Panel d: Spatial R^2 (376x376 connectome topography)
ax5d = fig5.add_subplot(gs5[1, 1])
cats = ['FBC only', 'Static FC only', 'FBC + Static FC']
v_coop_sp = [sp_r2['Coop ~ FBC'], sp_r2['Coop ~ FC'], sp_r2['Coop ~ FBC+FC']]
v_comp_sp = [sp_r2['Comp ~ FBC'], sp_r2['Comp ~ FC'], sp_r2['Comp ~ FBC+FC']]
xd = np.arange(3); wd = 0.34
ax5d.bar(xd - wd/2, v_coop_sp, width=wd, color=COL_COOP, alpha=0.88, label=r'Cooperative $W^+$')
ax5d.bar(xd + wd/2, v_comp_sp, width=wd, color=COL_COMP, alpha=0.88, label=r'Competitive $|W^-|$')
for i, (vp, vn) in enumerate(zip(v_coop_sp, v_comp_sp)):
    ax5d.text(i - wd/2, vp + 0.8, f'{vp:.1f}%', ha='center', va='bottom', fontsize=5.5, color=COL_COOP)
    ax5d.text(i + wd/2, vn + 0.8, f'{vn:.1f}%', ha='center', va='bottom', fontsize=5.5, color=COL_COMP)
ax5d.set_xticks(xd); ax5d.set_xticklabels(cats, fontsize=6.0)
ax5d.set_ylim(0, max(v_coop_sp + v_comp_sp) * 1.25)
ax5d.set_ylabel(r'Spatial variance explained ($R^2$, %)')
ax5d.set_title('Edge-level spatial topography (376×376, SC > 0)', pad=4)
ax5d.legend(loc='upper left', fontsize=5.6)
ax5d.text(-0.18, 1.06, 'd', transform=ax5d.transAxes, fontsize=9.5, fontweight='bold')

f5_base = f'{OUT}/FigureS5_Conditional_R2_FBC_FC'
fig5.savefig(f5_base + '.pdf', dpi=300)
fig5.savefig(f5_base + '.svg', dpi=300)
fig5.savefig(f5_base + '.png', dpi=300)
plt.close(fig5)
print(f'Saved Fig S5: {f5_base}.png')
