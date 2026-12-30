#!/usr/bin/env python3
"""
Step 3c: Generate Supplementary Figures S2, S3, S4, and S7 (+ Table S4) on full UKB cohort (N = 36,521; Paired N = 2,494).
  - Fig S2: 6-panel 8x8 heatmaps of Sex, BMI, TIV, Local FBC, Local FC, and Sex x Age on Competitive |W-| (BH-FDR q<0.05).
  - Fig S3: Sex-stratified lifespan trajectories (46-81y, Male vs Female) for 5 macro phenotypes + FPN-DMN.
  - Fig S4: Negative-control & progressive 7-step confound-adjustment stability audit.
  - Fig S7: 36-block competitive mass Pareto, 2.3-yr longitudinal validation (N=2,494), 8x8 ICC(2,1) matrix, and directed Subcortex->Cortex net flow aging.
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
import statsmodels.api as sm
from patsy import dmatrix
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
    'font.size': 7.0,
    'axes.titlesize': 7.2,
    'axes.labelsize': 6.6,
    'xtick.labelsize': 5.6,
    'ytick.labelsize': 5.6,
    'legend.fontsize': 5.5,
    'axes.linewidth': 0.7,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
FIG3  = '/path/to/Lifespan_GEC/full_cohort_data/fig3_outputs'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/supp_figs_step3'
os.makedirs(OUT, exist_ok=True)

COL_COMP = '#1F5A99'
COL_COOP = '#C85A32'
COL_TEAL = '#2A9D8F'
COL_GREY = '#6E7781'
NET_NAMES = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN', 'Sub']

# ------------------------------------------------------------------------------
# Load full Inst2 dataset + covariates
# ------------------------------------------------------------------------------
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv')
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
df  = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                     'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']],
                on='eid', how='inner')
for c in ['BMI', 't1_vol_eTIV_2_0']:
    df[c] = df[c].fillna(df[c].median())

site_d = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
site_mat = site_d.to_numpy(dtype=float)

def zcol(arr):
    a = np.asarray(arr, dtype=float)
    return (a - a.mean()) / (a.std() + 1e-12)

def partial_r(y, x, C):
    ry = y - C @ np.linalg.lstsq(C, y, rcond=None)[0]
    rx = x - C @ np.linalg.lstsq(C, x, rcond=None)[0]
    r  = float(np.corrcoef(rx, ry)[0, 1])
    dof = len(y) - C.shape[1] - 1
    tv = r * np.sqrt(dof / max(1.0 - r * r, 1e-12))
    p  = float(2.0 * t_dist.sf(abs(tv), dof))
    z  = np.arctanh(np.clip(r, -0.9999, 0.9999))
    se = 1.0 / np.sqrt(max(dof - 2, 1))
    return r, p, float(np.tanh(z - 1.96*se)), float(np.tanh(z + 1.96*se))

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float); n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0.0, 1.0)
    return out

age = df['AgeAttend_2_0'].to_numpy(dtype=float)
sex = df['Sex_0_0'].to_numpy(dtype=float)
bmi = df['BMI'].to_numpy(dtype=float)
tiv = df['t1_vol_eTIV_2_0'].to_numpy(dtype=float)
mot = df['fmri_all_mean_2_0'].to_numpy(dtype=float)
tsnr = df['fmri_tSNR_clean_2_0'].to_numpy(dtype=float)
dmri_o = df['dmri_outlier_corr_2_0'].to_numpy(dtype=float)
sc_max = df['sc_max'].to_numpy(dtype=float)
r_comp = df['r_comp'].to_numpy(dtype=float)
sc_nnz = df['sc_nnz'].to_numpy(dtype=float)
ones = np.ones(len(df))

def make_C(exclude=()):
    pool = {
        'age': zcol(age), 'sex': zcol(sex), 'bmi': zcol(bmi), 'tiv': zcol(tiv),
        'mot': zcol(mot), 'tsnr': zcol(tsnr), 'dmri': zcol(dmri_o),
        'sc_max': zcol(sc_max), 'r_comp': zcol(r_comp),
    }
    cols = [ones] + [v for k, v in pool.items() if k not in exclude] + [site_mat]
    return np.column_stack(cols)

# ==============================================================================
# FIGURE S2: 9-panel (3x3) 8x8 Covariate, QC & Interaction Atlas (individual colorbars!)
# ==============================================================================
print('--- Building Figure S2 (9-panel with individual calibrated colorbars) ---')
age_x_sex = zcol(age) * zcol(sex)
C_full = make_C()
C_no_sex = make_C(('sex',))
C_no_bmi = make_C(('bmi',))
C_no_tiv = make_C(('tiv',))
C_no_mot = make_C(('mot',))
C_no_tsnr = make_C(('tsnr',))
C_no_dmri = make_C(('dmri',))

# (title, kind, C_use, vmax_scale, label_thr, own_bar)
# Rows 1-2 (a-f: demographics & imaging QC) share ONE unified colorbar (±0.12, labels |r| >= 0.06);
# Row 3 (g: Local FBC, h: Local FC, i: Sex x Age) each use their own calibrated colorbar.
s2_panels = [
    ('Sex (Male vs Female)',  'sex',  C_no_sex,  0.12, 0.06, False),
    ('BMI',                   'bmi',  C_no_bmi,  0.12, 0.06, False),
    ('TIV (Brain Size)',      'tiv',  C_no_tiv,  0.12, 0.06, False),
    ('rfMRI Head Motion',     'mot',  C_no_mot,  0.12, 0.06, False),
    ('rfMRI tSNR',            'tsnr', C_no_tsnr, 0.12, 0.06, False),
    ('dMRI Outlier Slices',   'dmri', C_no_dmri, 0.12, 0.06, False),
    ('Local Structural FBC',  'fbc',  C_full,    0.15, 0.08, True),
    ('Local Static FC',       'fc',   C_full,    0.42, 0.20, True),
    ('Sex × Age Interaction', 'int',  C_full,    0.04, 0.015, True),
]

s2_mats, s2_qs, s2_rows = {}, {}, []
for ttl, kind, C_use, vmax_p, lthr, _ in s2_panels:
    M = np.zeros((8, 8))
    p_list, pairs = [], []
    for a in range(8):
        for b in range(a, 8):
            key = f'blk_{NET_NAMES[a]}_{NET_NAMES[b]}'
            y = df[f'{key}_comp_w'].to_numpy(dtype=float)
            if kind == 'sex':    x = sex
            elif kind == 'bmi':  x = bmi
            elif kind == 'tiv':  x = tiv
            elif kind == 'mot':  x = mot
            elif kind == 'tsnr': x = tsnr
            elif kind == 'dmri': x = dmri_o
            elif kind == 'fbc':  x = df[f'{key}_fbc'].to_numpy(dtype=float)
            elif kind == 'fc':   x = df[f'{key}_fc'].to_numpy(dtype=float)
            else:                x = age_x_sex
            rv, pv, _, _ = partial_r(y, x, C_use)
            M[a, b] = M[b, a] = rv
            p_list.append(pv); pairs.append((a, b))
    q_list = bh_fdr(p_list)
    Q = np.ones((8, 8))
    for (a, b), qv in zip(pairs, q_list):
        Q[a, b] = Q[b, a] = qv
        s2_rows.append({'covariate': ttl, 'block': f'{NET_NAMES[a]}-{NET_NAMES[b]}', 'partial_r': M[a, b], 'q_fdr': qv})
    s2_mats[ttl] = M; s2_qs[ttl] = Q

fig2 = plt.figure(figsize=(7.09, 7.25), dpi=300, facecolor='white')
gs2 = gridspec.GridSpec(3, 3, figure=fig2, hspace=0.38, wspace=0.34,
                        left=0.075, right=0.885, top=0.945, bottom=0.075)
cmap_s2 = plt.cm.RdBu_r.copy(); cmap_s2.set_bad('white')
top_axes = []

for idx, (ttl, kind, _, vmax_p, lthr, own_bar) in enumerate(s2_panels):
    ax = fig2.add_subplot(gs2[idx // 3, idx % 3])
    if idx < 6: top_axes.append(ax)
    M = s2_mats[ttl].copy()
    Q = s2_qs[ttl]
    M_plot = np.where(Q < 0.05, M, np.nan)
    norm_p = Normalize(vmin=-vmax_p, vmax=vmax_p)
    im = ax.imshow(M_plot, cmap=cmap_s2, norm=norm_p, aspect='equal')
    for i in range(8):
        for j in range(8):
            if Q[i, j] >= 0.05:
                ax.add_patch(mpl.patches.Rectangle((j-0.5, i-0.5), 1, 1, facecolor='white', edgecolor='#E0E4E8', lw=0.35))
            elif abs(M[i, j]) >= lthr:
                tc = 'white' if abs(M[i, j]) > 0.65 * vmax_p else '#111111'
                ax.text(j, i, f'{M[i,j]:+.2f}'.replace('0.', '.'), ha='center', va='center', fontsize=4.0, color=tc)
    ax.set_xticks(range(8)); ax.set_xticklabels(NET_NAMES, rotation=45, ha='right', fontsize=5.0)
    ax.set_yticks(range(8)); ax.set_yticklabels(NET_NAMES if idx % 3 == 0 else [], fontsize=5.0)
    for sp in ['top', 'right', 'bottom', 'left']:
        ax.spines[sp].set_visible(True); ax.spines[sp].set_linewidth(0.5)
    ax.set_title(ttl, fontsize=6.4, pad=4)
    ax.text(-0.22 if idx % 3 == 0 else -0.10, 1.07, chr(ord('a') + idx),
            transform=ax.transAxes, fontsize=8.8, fontweight='bold')
    if own_bar:
        bb = ax.get_position()
        cax_i = fig2.add_axes([bb.x1 + 0.006, bb.y0, 0.009, bb.height])
        cb_i = fig2.colorbar(im, cax=cax_i, ticks=[-vmax_p, 0, vmax_p])
        cb_i.ax.tick_params(labelsize=4.6, length=1.8, pad=1.2)
        cb_i.outline.set_linewidth(0.45)

# Single shared colorbar aligned cleanly to Rows 1-2 (panels a-f)
bb_top = top_axes[2].get_position()
bb_mid = top_axes[5].get_position()
cax2 = fig2.add_axes([0.905, bb_mid.y0 + 0.03, 0.014, bb_top.y1 - bb_mid.y0 - 0.03])
sm2 = ScalarMappable(cmap=cmap_s2, norm=Normalize(vmin=-0.12, vmax=0.12)); sm2.set_array([])
cb2 = fig2.colorbar(sm2, cax=cax2, ticks=[-0.12, -0.06, 0, 0.06, 0.12])
cb2.ax.tick_params(labelsize=5.1)
cb2.set_label('Partial $r$ (shared: a–f)', fontsize=5.7)
ns2 = fig2.add_axes([0.905, bb_mid.y0, 0.014, 0.018])
ns2.set_xlim(0, 1); ns2.set_ylim(0, 1); ns2.set_xticks([]); ns2.set_yticks([])
ns2.add_patch(mpl.patches.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#B0B8C0', lw=0.6))
ns2.text(1.3, 0.5, 'n.s.', va='center', ha='left', fontsize=5.0, color='#444444')
for sp in ns2.spines.values(): sp.set_visible(False)

fig2.text(0.49, 0.014,
          r'BH-FDR $q<0.05$ (white = n.s.). Panels a–f share scale $\pm 0.12$ (labels $|r|\geq 0.06$); panels g–i use individual scales (labels $\geq 50\%$ of scale).',
          ha='center', va='bottom', fontsize=5.2, color='#444444')
fig2.savefig(f'{OUT}/FigureS2_Confound_Interaction_Heatmaps.pdf', dpi=300)
fig2.savefig(f'{OUT}/FigureS2_Confound_Interaction_Heatmaps.svg', dpi=300)
fig2.savefig(f'{OUT}/FigureS2_Confound_Interaction_Heatmaps.png', dpi=300)
plt.close(fig2)
print('Saved Figure S2')

# ==============================================================================
# FIGURE S3: Sex-Stratified Lifespan Trajectories (Male vs Female, 46-81y)
# ==============================================================================
print('--- Building Figure S3 ---')
age_g = np.linspace(46.0, 81.0, 100)
B_grd = np.asarray(dmatrix('cr(x, df=4, lower_bound=45.0, upper_bound=82.0) - 1', {'x': age_g}))
C_no_age_sex = make_C(('age', 'sex'))
C_no_age_sex_c = C_no_age_sex[:, 1:] - C_no_age_sex[:, 1:].mean(axis=0, keepdims=True)

s3_specs = [
    ('Cortex_Comp_W',       r'Cortex Comp $|W^-|$ ($\times 10^{-3}$)', 1e3),
    ('Comp_Asymmetry',      'Comp Asymmetry',                          1.0),
    ('Comp_Coop_Balance',   'Comp / Coop Balance',                     1.0),
    ('Inter_vs_Intra_Comp', 'Inter / Intra Comp Ratio',                1.0),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN Comp $|W^-|$ ($\times 10^{-3}$)',1e3),
    ('Coop_Control_W',      r'Coop Control $W^+$ ($\times 10^{-3}$)',  1e3),
]

fig3 = plt.figure(figsize=(7.09, 4.65), dpi=300, facecolor='white')
gs3 = gridspec.GridSpec(2, 3, figure=fig3, hspace=0.42, wspace=0.30,
                        left=0.085, right=0.97, top=0.90, bottom=0.10)

m_fem = (sex == 0); m_mal = (sex == 1)
B_fem = np.asarray(dmatrix('cr(x, df=4, lower_bound=45.0, upper_bound=82.0) - 1', {'x': np.clip(age[m_fem], 45, 82)}))
B_mal = np.asarray(dmatrix('cr(x, df=4, lower_bound=45.0, upper_bound=82.0) - 1', {'x': np.clip(age[m_mal], 45, 82)}))

for idx, (col, ttl, sc) in enumerate(s3_specs):
    ax = fig3.add_subplot(gs3[idx // 3, idx % 3])
    y_raw = df[col].to_numpy(dtype=float) * sc
    beta_c = np.linalg.lstsq(C_no_age_sex_c, y_raw - y_raw.mean(), rcond=None)[0]
    y_adj = y_raw - C_no_age_sex_c @ beta_c

    # Sex main & Sex x Age p-values
    r_sx, p_sx, _, _ = partial_r(y_raw, sex, C_no_sex)
    r_in, p_in, _, _ = partial_r(y_raw, age_x_sex, C_full)

    for mask, B_m, col_h, lbl_s in [(m_fem, B_fem, COL_COOP, f'Female (n={m_fem.sum():,})'),
                                     (m_mal, B_mal, COL_COMP, f'Male (n={m_mal.sum():,})')]:
        ols = sm.OLS(y_adj[mask], B_m).fit()
        pred = ols.get_prediction(B_grd).summary_frame(alpha=0.05)
        ax.fill_between(age_g, pred['mean_ci_lower'], pred['mean_ci_upper'], color=col_h, alpha=0.22, edgecolor='none')
        ax.plot(age_g, pred['mean'], color=col_h, lw=1.4, label=lbl_s)

    ax.set_xlim(46, 81); ax.set_xticks([50, 60, 70, 80])
    if idx // 3 == 1: ax.set_xlabel('Age (yr)')
    if idx % 3 == 0: ax.set_ylabel('Covariate-adjusted value')
    ax.set_title(ttl, fontsize=6.5, pad=4)
    p_in_s = f'{p_in:.1e}' if p_in < 1e-3 else f'{p_in:.3f}'
    p_sx_s = f'{p_sx:.1e}' if p_sx < 1e-3 else f'{p_sx:.3f}'
    ax.text(0.04, 0.05, f'Sex $r={r_sx:+.3f}$ ($p={p_sx_s}$)\nSex×Age $p={p_in_s}$',
            transform=ax.transAxes, fontsize=5.0, va='bottom', ha='left', color='#222222')
    ax.text(-0.22, 1.08, chr(ord('a') + idx), transform=ax.transAxes, fontsize=9.0, fontweight='bold')
    if idx == 0:
        handles, labels = ax.get_legend_handles_labels()

fig3.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.52, 0.99), ncol=2, fontsize=6.2, frameon=False)
fig3.savefig(f'{OUT}/FigureS3_Sex_Stratified_Trajectories.pdf', dpi=300)
fig3.savefig(f'{OUT}/FigureS3_Sex_Stratified_Trajectories.svg', dpi=300)
fig3.savefig(f'{OUT}/FigureS3_Sex_Stratified_Trajectories.png', dpi=300)
plt.close(fig3)
print('Saved Figure S3')

# ==============================================================================
# FIGURE S4: Negative-Control & Progressive Confound-Adjustment Audit (All 5 Core Traits)
# ==============================================================================
print('--- Building Figure S4 (5 core traits matching Main Fig 3) ---')
rng = np.random.default_rng(2026)
eid_noise = rng.standard_normal(len(df))
site_11026 = (df['Centre_2_0'] == 11026).astype(float).to_numpy()
site_11027 = (df['Centre_2_0'] == 11027).astype(float).to_numpy()

s4_traits = [
    ('Cortex_Comp_W',       'Cortex Comp |W-|',  'Cortex_Comp_Consensus',  COL_COMP),
    ('blk_FPN_DMN_comp_w',  'FPN–DMN Comp',      'blk_FPN_DMN_comp_cons',  '#C84B31'),
    ('Inter_vs_Intra_Comp', 'Inter / Intra Comp','Inter_vs_Intra_Comp',    COL_TEAL),
    ('Comp_Coop_Balance',   'Comp/Coop Balance', 'Cortex_Comp_Consensus',  '#E69F00'),
    ('Comp_Asymmetry',      'Comp Asymmetry',    'Comp_Asymmetry',         '#8E44AD'),
    ('Coop_Control_W',      'Cortex W+ (Coop)',  'Cortex_Coop_Consensus',  '#7F8C8D'),
]

C_age_sex = np.column_stack([ones, zcol(age), zcol(sex)])
tech_items = [
    ('Age (target)',        age,        make_C(('age',))),
    ('rfMRI motion',        mot,        make_C(('mot',))),
    ('rfMRI tSNR',          tsnr,       make_C(('tsnr',))),
    ('dMRI outliers',       dmri_o,     make_C(('dmri',))),
    ('max(SC) scale',       sc_max,     make_C(('sc_max',))),
    ('Site 11026',          site_11026, C_age_sex),
    ('Site 11027',          site_11027, C_age_sex),
    ('Random null',         eid_noise,  C_full),
]

# Panel a matrix: 8 covariates x 5 traits (partial r of GEC with each covariate itself)
M_s4a = np.zeros((len(tech_items), len(s4_traits)))
P_s4a = np.ones((len(tech_items), len(s4_traits)))
for r_i, (lbl, xv, Cv) in enumerate(tech_items):
    for c_i, (col, _, _, _) in enumerate(s4_traits):
        rv, pv, _, _ = partial_r(df[col].to_numpy(float), xv, Cv)
        M_s4a[r_i, c_i] = rv
        P_s4a[r_i, c_i] = pv
Q_s4a = bh_fdr(P_s4a.ravel()).reshape(P_s4a.shape)

# Panel b: Progressive 7-step Age partial r stability across all 5 core traits
prog_specs = [
    ('1. Unadjusted',                np.column_stack([ones])),
    ('2. + Sex & Site',              np.column_stack([ones, zcol(sex), site_mat])),
    ('3. + BMI & TIV',               np.column_stack([ones, zcol(sex), site_mat, zcol(bmi), zcol(tiv)])),
    ('4. + Motion/tSNR/dMRI',        np.column_stack([ones, zcol(sex), site_mat, zcol(bmi), zcol(tiv), zcol(mot), zcol(tsnr), zcol(dmri_o)])),
    ('5. + max(SC) & r_comp (Base)', make_C(('age',))),
    ('6. + sc_nnz & FBC/FC',         np.column_stack([make_C(('age',)), zcol(sc_nnz), zcol(df['Emp_FBC_Cortex_Mean']), zcol(df['global_fc_emp'])])),
    ('7. Consensus SC (≥50%)',       make_C(('age',))),
]

fig4 = plt.figure(figsize=(7.09, 3.85), dpi=300, facecolor='white')
gs4 = gridspec.GridSpec(1, 2, figure=fig4, width_ratios=[1.0, 1.15], wspace=0.46,
                        left=0.14, right=0.97, top=0.88, bottom=0.18)

# Panel a: Heatmap of partial r between each covariate and the 5 core GEC traits
ax4a = fig4.add_subplot(gs4[0])
im4 = ax4a.imshow(M_s4a, cmap='RdBu_r', vmin=-0.18, vmax=0.18, aspect='auto')
ax4a.axhline(0.5, color='#222222', lw=0.9)  # clearly separate Biological Age from technical/null covariates
for i in range(M_s4a.shape[0]):
    for j in range(M_s4a.shape[1]):
        rv, qv = M_s4a[i, j], Q_s4a[i, j]
        star = '***' if qv < 1e-3 else ('**' if qv < 1e-2 else ('*' if qv < 0.05 else ''))
        tc = 'white' if abs(rv) > 0.11 else '#111111'
        txt = f'{rv:+.2f}'.replace('0.', '.') + star if abs(rv) >= 0.005 else '.00'
        ax4a.text(j, i, txt, ha='center', va='center', fontsize=4.3, color=tc,
                  fontweight='bold' if i == 0 else 'normal')
ax4a.set_yticks(range(len(tech_items))); ax4a.set_yticklabels([x[0] for x in tech_items], fontsize=5.6)
ax4a.set_xticks(range(len(s4_traits)));  ax4a.set_xticklabels([x[1] for x in s4_traits], rotation=32, ha='right', fontsize=5.4)
for sp in ['top', 'right', 'bottom', 'left']:
    ax4a.spines[sp].set_visible(True); ax4a.spines[sp].set_linewidth(0.5)
ax4a.set_title('Covariate associations (FDR *q<.05, ***<.001)', fontsize=6.2, pad=5)
cb4 = fig4.colorbar(im4, ax=ax4a, fraction=0.046, pad=0.04)
cb4.ax.tick_params(labelsize=5.0); cb4.set_label('Partial $r$', fontsize=5.6)
ax4a.text(-0.34, 1.07, 'a', transform=ax4a.transAxes, fontsize=9.5, fontweight='bold')

# Panel b: Progressive stability of Age partial r across 7 steps for all 5 traits
ax4b = fig4.add_subplot(gs4[1])
x_st = np.arange(len(prog_specs))
for col, tlbl, cons_col, col_h in s4_traits:
    rs, los, his = [], [], []
    for idx_p, (_, Cp) in enumerate(prog_specs):
        if idx_p == 6 and col in ('Cortex_Comp_W', 'blk_FPN_DMN_comp_w', 'Coop_Control_W'):
            yv = df[cons_col].to_numpy(float)
        else:
            yv = df[col].to_numpy(float)
        if idx_p == 5 and col == 'blk_FPN_DMN_comp_w':
            C_use = np.column_stack([make_C(('age',)), zcol(sc_nnz), zcol(df['blk_FPN_DMN_fbc']), zcol(df['blk_FPN_DMN_fc'])])
        else:
            C_use = Cp
        rv, _, lo, hi = partial_r(yv, age, C_use)
        rs.append(rv); los.append(lo); his.append(hi)
    rs = np.array(rs); los = np.array(los); his = np.array(his)
    # Show |r| or signed r? Signed r shows Comp Asymmetry (+0.04) vs declining traits (-0.12 to -0.16) cleanly!
    ax4b.plot(x_st, rs, '-o', color=col_h, lw=1.35, ms=3.5, label=tlbl)
    ax4b.fill_between(x_st, los, his, color=col_h, alpha=0.16, edgecolor='none')

ax4b.axhline(0, color='#444444', ls='--', lw=0.7)
ax4b.axvline(4, color='#999999', ls=':', lw=0.7)
ax4b.text(4.08, 0.068, 'Primary\nBase', fontsize=4.8, color='#555555', va='top')
ax4b.set_xticks(x_st)
ax4b.set_xticklabels([s[0] for s in prog_specs], rotation=32, ha='right', fontsize=5.3)
ax4b.set_ylim(-0.19, 0.085)
ax4b.set_ylabel('Age partial $r$ (95% CI)')
ax4b.set_title('Stability of Age effect across confound steps (all 6 metrics)', fontsize=6.5, pad=18)
ax4b.legend(loc='lower center', bbox_to_anchor=(0.48, 1.005), fontsize=4.7, ncol=3,
            frameon=False, columnspacing=0.6, handlelength=1.1, handletextpad=0.3)
ax4b.text(-0.22, 1.12, 'b', transform=ax4b.transAxes, fontsize=9.5, fontweight='bold')

fig4.savefig(f'{OUT}/FigureS4_Negative_Control_Confound_Audit.pdf', dpi=300)
fig4.savefig(f'{OUT}/FigureS4_Negative_Control_Confound_Audit.svg', dpi=300)
fig4.savefig(f'{OUT}/FigureS4_Negative_Control_Confound_Audit.png', dpi=300)
plt.close(fig4)
print('Saved Figure S4')

# ==============================================================================
# FIGURE S7: 36-Block Mass Pareto + 2.3-yr Longitudinal Validation + 8x8 ICC + Directed Sub->Ctx Net Flow
# ==============================================================================
print('--- Building Figure S7 ---')
gm = np.load(f'{STEP1}/ukb_gec_group_matrices.npz', allow_pickle=True)
G_neg = gm['GEC_comp_neg'].astype(float)
net8  = gm['net8'].astype(int)
off376 = ~np.eye(376, dtype=bool)
total_mass = G_neg[off376].sum()
mass_rows = []
for a in range(8):
    ia = (net8 == a)
    for b in range(a, 8):
        ib = (net8 == b)
        m = (np.outer(ia, ib) if a == b else (np.outer(ia, ib) | np.outer(ib, ia))) & off376
        mass_rows.append({'block': f'{NET_NAMES[a]}-{NET_NAMES[b]}', 'pct_mass': 100.0 * G_neg[m].sum() / total_mass})
mass_df = pd.DataFrame(mass_rows).sort_values('pct_mass', ascending=False).reset_index(drop=True)
mass_df['cum_pct'] = mass_df['pct_mass'].cumsum()

icc_df = pd.read_csv(f'{STEP1}/ukb_gec_longitudinal_icc.csv').set_index('feature')
l_df   = pd.read_csv(f'{FIG3}/fig3_longitudinal_validation.csv')

mat_icc = np.zeros((8, 8))
for a in range(8):
    for b in range(a, 8):
        k = f'blk_{NET_NAMES[a]}_{NET_NAMES[b]}_comp_w'
        val = float(icc_df.loc[k, 'ICC_2_1']) if k in icc_df.index else np.nan
        mat_icc[a, b] = mat_icc[b, a] = val

# Directed Subcortex -> Cortex Net Flow (Out - In) aging across intact Sub & 6 anatomical circuits
flow_specs = [
    ('All 16 Sub → Cortex',    'Sub_to_Cortex_NetFlow_comp'),
    ('Sub → Higher-Order',     'sub_SubHi_netflow_comp'),
    ('Hippocampus → Cortex',   'sub_Hipp_netflow_comp'),
    ('Thalamus → Cortex',      'sub_Thalamus_netflow_comp'),
    ('Striatum → Cortex',      'sub_Striatum_netflow_comp'),
    ('Amygdala → Cortex',      'sub_Amygdala_netflow_comp'),
    ('GP / NAc → Cortex',      'sub_GP_NAc_netflow_comp'),
]
flow_rows = []
C_base_no_age = make_C(('age',))
for lbl, col in flow_specs:
    rv, pv, lo, hi = partial_r(df[col].to_numpy(float), age, C_base_no_age)
    flow_rows.append({'circuit': lbl, 'r': rv, 'lo': lo, 'hi': hi, 'p': pv})
flow_df = pd.DataFrame(flow_rows)

# Subcortical 4-modality aging matrix (Comp |W-|, Coop W+, Struct FBC, Static FC)
sub_mod_circuits = [
    ('Sub → Higher-Order', 'sub_SubHi'),
    ('Hippocampus',        'sub_Hipp'),
    ('Thalamus',           'sub_Thalamus'),
    ('Striatum',           'sub_Striatum'),
    ('Amygdala',           'sub_Amygdala'),
    ('GP / NAc',           'sub_GP_NAc'),
]
sub_mod_cols = [
    ('Comp\n$|W^-|$', 'comp_w'),
    ('Coop\n$W^+$',   'coop_w'),
    ('Struct.\nFBC',  'fbc'),
    ('Static\nFC',    'fc'),
]
M_sub = np.zeros((len(sub_mod_circuits), len(sub_mod_cols)))
P_sub = np.ones((len(sub_mod_circuits), len(sub_mod_cols)))
for ri, (_, pref) in enumerate(sub_mod_circuits):
    for ci, (_, suf) in enumerate(sub_mod_cols):
        rv, pv, _, _ = partial_r(df[f'{pref}_{suf}'].to_numpy(float), age, C_base_no_age)
        M_sub[ri, ci] = rv; P_sub[ri, ci] = pv
Q_sub = bh_fdr(P_sub.ravel()).reshape(P_sub.shape)

fig7 = plt.figure(figsize=(7.09, 8.20), dpi=300, facecolor='white')
gs7 = gridspec.GridSpec(3, 2, figure=fig7, hspace=0.44, wspace=0.56,
                        height_ratios=[1.0, 1.12, 0.92],
                        left=0.11, right=0.96, top=0.945, bottom=0.065)

# Panel a: Top 16 blocks competitive mass share Pareto
ax7a = fig7.add_subplot(gs7[0, 0])
top_m = mass_df.head(16)
xm = np.arange(len(top_m))
cols_p = [COL_COMP if ('FPN' in s or 'DMN' in s) else COL_GREY for s in top_m['block']]
ax7a.bar(xm, top_m['pct_mass'], color=cols_p, alpha=0.88, width=0.72)
ax7a2 = ax7a.twinx()
ax7a2.plot(xm, top_m['cum_pct'], color=COL_COOP, lw=1.3, marker='o', ms=2.5)
ax7a2.set_ylim(0, 105); ax7a2.set_ylabel('Cumulative mass (%)', color=COL_COOP, fontsize=6.0)
ax7a2.tick_params(axis='y', colors=COL_COOP, labelsize=5.4)
ax7a2.spines['top'].set_visible(False)
ax7a.set_xticks(xm); ax7a.set_xticklabels(top_m['block'], rotation=50, ha='right', fontsize=4.9)
ax7a.set_ylabel('Share of total $|W^-|$ (%)')
ax7a.set_title('Top 16 network blocks by competitive mass', fontsize=6.5, pad=4)
ax7a.text(-0.24, 1.07, 'a', transform=ax7a.transAxes, fontsize=9.5, fontweight='bold')

# Panel b: Cross-sectional estimates and exact-date longitudinal sensitivities.
ax7b = fig7.add_subplot(gs7[0, 1])
pos7b = ax7b.get_position()
ax7b.set_position([pos7b.x0, pos7b.y0, pos7b.width, pos7b.height - 0.012])
rev1_df = pd.read_csv('/path/to/Lifespan_GEC/full_cohort_data/review_revisions/Rev1_ExactDate_Longitudinal_Audit.csv')
rev11_df = pd.read_csv('/path/to/Lifespan_GEC/full_cohort_data/review_revisions/Rev11_Longitudinal_ExactDate_Models.csv')
cross_df = pd.read_csv('/path/to/Lifespan_GEC/full_cohort_data/review_revisions/Rev12_CrossSectional_CI.csv').set_index('trait')
yl = np.arange(len(rev1_df))
for i, row in rev1_df.iterrows():
    metric = row['col']
    cross = cross_df.loc[metric]
    ax7b.errorbar(cross.beta, i-0.30, xerr=[[cross.beta-cross.ci_low], [cross.ci_high-cross.beta]],
                  fmt='o', ms=2.8, color=COL_COMP, elinewidth=.8, capsize=1,
                  label='Cross-sectional' if i == 0 else None)
    for model, offset, color, label in [('unadjusted', -.10, '#888888', 'Unadjusted'),
                                        ('quality_zero', .10, '#C84B31', 'Quality'),
                                        ('quality_plus_fit_sc_zero', .30, '#8B538C', 'Quality + fit/SC')]:
        value = rev11_df[(rev11_df.trait == metric) & (rev11_df.model == model)].iloc[0]
        ax7b.errorbar(value.beta, i+offset, xerr=1.96*value.se, fmt='s', ms=2.6, color=color,
                      mfc=color if value.q_8_traits < .05 else 'white', mec=color, mew=.8,
                      elinewidth=.7, capsize=1, label=label if i == 0 else None)
ax7b.axvline(0, color='#444444', ls='--', lw=0.7)
ax7b.axhline(5.5, color='#CCCCCC', ls=':', lw=0.7)
ax7b.set_yticks(yl); ax7b.set_yticklabels(rev1_df['trait'], fontsize=5.3)
ax7b.invert_yaxis(); ax7b.set_xlim(-1.15, 0.45)
ax7b.set_xlabel('SD / decade; 95% CI; filled: long. $q<.05$')
ax7b.set_title('Cross-sectional vs longitudinal', fontsize=6.5, y=1.16, pad=0)
from matplotlib.lines import Line2D
model_handles = [
    Line2D([], [], marker='o', color='#1F5A99', linestyle='none', markersize=3, label='CS'),
    Line2D([], [], marker='s', color='#C84B31', linestyle='none', markersize=3, label='Quality'),
    Line2D([], [], marker='s', color='#888888', linestyle='none', markersize=3, label='Unadjusted'),
    Line2D([], [], marker='s', color='#8B538C', linestyle='none', markersize=3, label='+ fit/SC'),
]
significance_handles = [
    Line2D([], [], marker='s', color='#555555', markerfacecolor='#555555', linestyle='none', markersize=3, label='$q<.05$'),
    Line2D([], [], marker='s', color='#555555', markerfacecolor='white', linestyle='none', markersize=3, label='$q\\geq.05$'),
]
model_legend = ax7b.legend(handles=model_handles, loc='lower left', bbox_to_anchor=(0.0, 1.005),
                            ncol=2, fontsize=4.8, frameon=False, handlelength=.8,
                            columnspacing=.9, handletextpad=.4, borderaxespad=0)
ax7b.add_artist(model_legend)
ax7b.legend(handles=significance_handles, loc='lower right', bbox_to_anchor=(1.0, 1.005),
              ncol=1, fontsize=4.8, frameon=False, handlelength=.8,
              handletextpad=.2, borderaxespad=0)
ax7b.text(-0.42, 1.09, 'b', transform=ax7b.transAxes, fontsize=9.5, fontweight='bold')

# Panel c: 8x8 2.3-yr ICC(2,1) matrix
ax7c = fig7.add_subplot(gs7[1, 0])
im7 = ax7c.imshow(mat_icc, cmap='YlGnBu', vmin=0.05, vmax=0.35, aspect='equal')
for i in range(8):
    for j in range(8):
        v = mat_icc[i, j]
        tc = 'white' if v > 0.24 else '#111111'
        ax7c.text(j, i, f'{v:.2f}'.replace('0.', '.'), ha='center', va='center', fontsize=4.5, color=tc)
ax7c.set_xticks(range(8)); ax7c.set_xticklabels(NET_NAMES, rotation=45, ha='right', fontsize=5.4)
ax7c.set_yticks(range(8)); ax7c.set_yticklabels(NET_NAMES, fontsize=5.4)
for sp in ['top', 'right', 'bottom', 'left']:
    ax7c.spines[sp].set_visible(True); ax7c.spines[sp].set_linewidth(0.5)
ax7c.set_title('8×8 block 2.3-yr ICC(2,1) (N = 2,494)', fontsize=6.5, pad=4)
cb7 = fig7.colorbar(im7, ax=ax7c, fraction=0.046, pad=0.04)
cb7.ax.tick_params(labelsize=5.2); cb7.set_label('ICC(2,1)', fontsize=5.6)
ax7c.text(-0.26, 1.07, 'c', transform=ax7c.transAxes, fontsize=9.5, fontweight='bold')

# Panel d: Macro-metric 2.3-yr test-retest reliability (ICC(2,1) ± 95% CI & Spearman rho, N = 2,494)
ax7d = fig7.add_subplot(gs7[1, 1])
rev10_df = pd.read_csv('/path/to/Lifespan_GEC/full_cohort_data/review_revisions/Rev10_Macro_Metrics_TestRetest_ICC.csv')
order_d = [
    ('Inter_vs_Intra_Comp', r'Inter / Intra Comp',        COL_TEAL),
    ('CoopModel_W',         r'Cortex $W^+$ (Coop-only)',  COL_COOP),
    ('Coop_Control_W',      r'Cortex $W^+$ (Comp model)', '#D9886A'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$',           COL_COMP),
    ('blk_DAN_DMN_comp_w',  r'DAN–DMN $|W^-|$',           '#4A7CB5'),
    ('Comp_Asymmetry',      r'Comp Asymmetry',            '#7B68A6'),
    ('Cortex_Comp_W',       r'Cortex Comp $|W^-|$',       COL_COMP),
    ('Comp_Coop_Balance',   r'Comp / Coop Balance',       '#D49A2A'),
    ('Emp_Seg_All',         r'Emp_Seg_All (FC ref.)',     '#8A94A0'),
    ('global_fc_emp',       r'Global Static FC (ref.)',   '#8A94A0'),
    ('sc_nnz',              r'Structural SC nnz (ref.)',  '#6E7781'),
]
r10_idx = rev10_df.set_index('metric')
yd = np.arange(len(order_d))
for i, (mkey, mlbl, mcol) in enumerate(order_d):
    row = r10_idx.loc[mkey]
    icc_v, lo_v, hi_v, rho_v = row['ICC_2_1'], row['CI_lo'], row['CI_hi'], row['spearman_rho']
    ax7d.barh(i, icc_v, height=0.64, color=mcol, alpha=0.82, edgecolor='none',
              label='ICC(2,1) ± 95% CI' if i == 0 else None)
    ax7d.errorbar(icc_v, i, xerr=[[icc_v - lo_v], [hi_v - icc_v]],
                  fmt='none', ecolor='#222222', elinewidth=0.85, capsize=1.6, zorder=4)
    ax7d.scatter([rho_v], [i], marker='D', s=13, facecolor='white', edgecolor='#111111',
                 linewidth=0.75, zorder=5, label=r'Spearman $\rho$' if i == 0 else None)
    x_txt = max(hi_v, rho_v) + 0.022
    ax7d.text(x_txt, i, f'{icc_v:.2f} / {rho_v:.2f}', va='center', ha='left', fontsize=4.5, color='#222222')

ax7d.axhline(7.5, color='#CCCCCC', ls=':', lw=0.75)
ax7d.set_yticks(yd)
ax7d.set_yticklabels([x[1] for x in order_d], fontsize=5.1)
ax7d.invert_yaxis()
ax7d.set_xlim(0.0, 1.07)
ax7d.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
ax7d.set_xlabel(r'2.3-yr reliability (ICC(2,1) / Spearman $\rho$)')
ax7d.set_title('Macro-metric 2.3-yr reliability (N = 2,494)', fontsize=6.5, pad=13)
ax7d.legend(loc='lower center', bbox_to_anchor=(0.48, 1.00), ncol=2, fontsize=4.8,
            columnspacing=0.6, handletextpad=0.25)
ax7d.text(-0.42, 1.09, 'd', transform=ax7d.transAxes, fontsize=9.5, fontweight='bold')

# Panel e: Subcortical circuit aging across 4 modalities (Comp |W-|, Coop W+, FBC, FC)
ax7e = fig7.add_subplot(gs7[2, 0])
vmax_s = max(0.18, float(np.max(np.abs(M_sub))) + 0.01)
im7e = ax7e.imshow(M_sub, cmap='RdBu_r', vmin=-vmax_s, vmax=vmax_s, aspect='auto')
for i in range(M_sub.shape[0]):
    for j in range(M_sub.shape[1]):
        rv, qv = M_sub[i, j], Q_sub[i, j]
        star = '***' if qv < 1e-3 else ('**' if qv < 1e-2 else ('*' if qv < 0.05 else ''))
        tc = 'white' if abs(rv) > 0.62 * vmax_s else '#111111'
        ax7e.text(j, i, f'{rv:+.2f}'.replace('0.', '.') + star, ha='center', va='center',
                  fontsize=4.7, color=tc, fontweight='bold' if j == 0 else 'normal')
ax7e.axhline(0.5, color='#222222', lw=0.8)
ax7e.set_yticks(range(len(sub_mod_circuits)))
ax7e.set_yticklabels([x[0] for x in sub_mod_circuits], fontsize=5.3)
ax7e.set_xticks(range(len(sub_mod_cols)))
ax7e.set_xticklabels([x[0] for x in sub_mod_cols], fontsize=5.3)
for sp in ['top', 'right', 'bottom', 'left']:
    ax7e.spines[sp].set_visible(True); ax7e.spines[sp].set_linewidth(0.5)
ax7e.set_title('Subcortical circuit aging across modalities', fontsize=6.5, pad=4)
cb7e = fig7.colorbar(im7e, ax=ax7e, fraction=0.046, pad=0.04)
cb7e.ax.tick_params(labelsize=5.0); cb7e.set_label('Age partial $r$', fontsize=5.4)
ax7e.text(-0.34, 1.09, 'e', transform=ax7e.transAxes, fontsize=9.5, fontweight='bold')

# Panel f: Directed Subcortex -> Cortex net flow (Out - In) aging (compact horizontal forest)
ax7f = fig7.add_subplot(gs7[2, 1])
yf = np.arange(len(flow_df))
cols_f = [COL_COMP if r < 0 else COL_COOP for r in flow_df['r']]
for i, row in flow_df.iterrows():
    ax7f.errorbar(row['r'], i, xerr=[[row['r'] - row['lo']], [row['hi'] - row['r']]],
                  fmt='o', ms=4.0, color=cols_f[i], elinewidth=1.05, capsize=2.2, zorder=4)
    ax7f.text(row['hi'] + 0.005, i, f"{row['r']:+.3f}", va='center', ha='left', fontsize=5.0, color='#222222')
ax7f.axvline(0, color='#444444', ls='--', lw=0.7)
ax7f.axhline(1.5, color='#CCCCCC', ls=':', lw=0.75)
ax7f.set_yticks(yf); ax7f.set_yticklabels(flow_df['circuit'], fontsize=5.2)
ax7f.invert_yaxis()
lim_f = max(abs(flow_df['lo'].min()), abs(flow_df['hi'].max())) + 0.045
ax7f.set_xlim(-lim_f, lim_f + 0.015)
ax7f.set_xlabel(r'Age partial $r$ on net flow (Out − In, 95% CI)')
ax7f.set_title('Directed Subcortex → Cortex net flow aging', fontsize=6.5, pad=4)
ax7f.text(-0.42, 1.09, 'f', transform=ax7f.transAxes, fontsize=9.5, fontweight='bold')

fig7.savefig(f'{OUT}/FigureS7_MassShare_Longitudinal_ICC_SubFlow.pdf', dpi=300)
fig7.savefig(f'{OUT}/FigureS7_MassShare_Longitudinal_ICC_SubFlow.svg', dpi=300)
fig7.savefig(f'{OUT}/FigureS7_MassShare_Longitudinal_ICC_SubFlow.png', dpi=300)
plt.close(fig7)
print('Saved Figure S7')

# Save Table S4 (combined covariate + block stats)
pd.DataFrame(s2_rows).to_csv(f'{OUT}/TableS4_Covariates_and_SexAge_36blocks.csv', index=False)
print('ALL STEP 3 SUPPLEMENTARY FIGURES COMPLETE!')
