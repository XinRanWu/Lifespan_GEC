#!/usr/bin/env python3
"""
Updated Supplementary Figure S8 (4-row symmetric layout):
  - Row 1 (a, b): Cortex Comp |W-| — BP-adjusted Manhattan (159 non-BP traits) + Before-vs-After BP scatter.
  - Row 2 (c, d): FPN-DMN |W-|     — Unadjusted Manhattan (161 traits)        + Before-vs-After BP scatter.
  - Row 3 (e, f): Inter / Intra    — Unadjusted Manhattan (161 traits)        + Before-vs-After BP scatter.
  - Row 4 (g):    Reverse-causation sensitivity (0-yr vs 2-yr lag Cox PH, BP-adjusted).
Saves TableS6_PhenomeWide_BPadj.csv with all 3 traits.
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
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
    'axes.titlesize': 8.0,
    'axes.labelsize': 7.4,
    'xtick.labelsize': 6.6,
    'ytick.labelsize': 6.6,
    'legend.fontsize': 6.2,
    'axes.linewidth': 0.75,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/fig4_outputs'

DOM_ORDER = [
    'Cognition', 'General Health', 'Lifestyle & Substance',
    'Sleep & Physical', 'Mood & Psychosocial', 'Sociodem. & Early Life', 'Environment'
]
DOM_COLS = {
    'Cognition':              '#1F5A99',
    'General Health':         '#C85A32',
    'Lifestyle & Substance':  '#2A9D8F',
    'Sleep & Physical':       '#E69F00',
    'Mood & Psychosocial':    '#7B4EA3',
    'Sociodem. & Early Life': '#5D737E',
    'Environment':            '#4D9078',
}

def zcol(arr):
    a = np.asarray(arr, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

def bh_fdr(pvals):
    p = np.asarray(pvals, float); n = len(p)
    o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0.0, 1.0)
    return out

def partial_r(y, x, C):
    m = np.isfinite(y) & np.isfinite(x)
    n = int(m.sum())
    if n < 500: return np.nan, np.nan, n
    yy, xx, CC = y[m], x[m], C[m]
    if np.std(yy) < 1e-12 or np.std(xx) < 1e-12: return np.nan, np.nan, n
    ry = yy - CC @ np.linalg.lstsq(CC, yy, rcond=None)[0]
    rx = xx - CC @ np.linalg.lstsq(CC, xx, rcond=None)[0]
    r  = float(np.corrcoef(rx, ry)[0, 1])
    dof = n - CC.shape[1] - 1
    p  = float(2.0 * t_dist.sf(abs(r * np.sqrt(dof / max(1.0 - r*r, 1e-12))), dof))
    return r, p, n

# ------------------------------------------------------------------------------
# 1. Load data & compute BP-adjusted Phenome-Wide Scan for all 3 traits
# ------------------------------------------------------------------------------
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv',
                  usecols=['eid', 'Cortex_Comp_W', 'Inter_vs_Intra_Comp', 'blk_FPN_DMN_comp_w', 'sc_max', 'r_comp'])
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
basic_a0 = pd.read_csv(f'{TBL}/UKB_Basic.csv', sep=';', usecols=['eid', 'AgeAttend_0_0'])
bp  = pd.read_csv(f'{TBL}/UKB_BP_2_0.csv', sep='\t')
df  = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                     'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']],
                on='eid').merge(basic_a0, on='eid', how='left').merge(bp, on='eid', how='left')
for c in ['BMI', 't1_vol_eTIV_2_0', 'Systolic_BP_corrected', 'Diastolic_BP_corrected']:
    df[c] = df[c].fillna(df[c].median())
df['dAge_2_0'] = (df['AgeAttend_2_0'] - df['AgeAttend_0_0']).fillna(
    (df['AgeAttend_2_0'] - df['AgeAttend_0_0']).median()
)

site_mat = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float).to_numpy(float)
base_cols = ['AgeAttend_2_0', 'Sex_0_0', 'BMI', 't1_vol_eTIV_2_0',
             'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 'sc_max', 'r_comp']
C_inst2_bp = np.column_stack([np.ones(len(df))] + [zcol(df[c]) for c in base_cols + ['Systolic_BP_corrected', 'Diastolic_BP_corrected']] + [site_mat])
C_inst0_bp = np.column_stack([C_inst2_bp, zcol(df['dAge_2_0'])])

# Load 159 non-BP phenotypes identically to TableS6
vlist = pd.read_excel(f'{TBL}/UKB_VariablesList_TianYe2023NM.xlsx')
def map_domain(cat):
    c = str(cat)
    if 'Cognition' in c: return 'Cognition'
    if 'Psychosocial' in c or 'Mental' in c: return 'Mood & Psychosocial'
    if 'General Health' in c or 'BP' in c: return 'General Health'
    if 'Sleep' in c or 'Exercise' in c: return 'Sleep & Physical'
    if 'Diet' in c or 'Smoking' in c or 'Alcohol' in c or 'E-device' in c: return 'Lifestyle & Substance'
    if 'Socio' in c or 'Early Life' in c: return 'Sociodem. & Early Life'
    return 'Environment'

with open(f'{TBL}/UKB_Variables2023NM.csv') as f:
    nm_hdr = [c.strip().strip('"') for c in f.readline().strip().split(',')]
nm_set = set(nm_hdr)

chosen_cols = []
for _, r in vlist.iterrows():
    fid = str(int(r['FieldID']))
    c2, c0 = f'{fid}-2.0', f'{fid}-0.0'
    if c2 in nm_set:
        chosen_cols.append((c2, c0 if c0 in nm_set else None, r['Description'], map_domain(r['Category'])))
    elif c0 in nm_set:
        chosen_cols.append((None, c0, r['Description'], map_domain(r['Category'])))

need_cols = ['eid'] + sorted(set([x[0] for x in chosen_cols if x[0]] + [x[1] for x in chosen_cols if x[1]]))
nm_df = pd.read_csv(f'{TBL}/UKB_Variables2023NM.csv', usecols=need_cols)
nm_m  = df[['eid']].merge(nm_df, on='eid', how='left')

cog = pd.read_csv(f'{TBL}/UKB_CognitiveScores.txt').rename(columns={'xeid': 'eid'})
cog_defs = [
    ('x20016_2_0', 'Fluid Intelligence',   +1.0, False),
    ('x23324_2_0', 'Symbol Digit',         +1.0, False),
    ('x20023_2_0', 'Reaction Time (inv)',  -1.0, True),
    ('x6348_2_0',  'Trail Making A (inv)', -1.0, True),
    ('x6373_2_0',  'Matrix Pattern',       +1.0, False),
    ('x21004_2_0', 'Tower Rearranging',    +1.0, False),
    ('x20197_2_0', 'Paired Assoc. Memory', +1.0, False),
    ('x4282_2_0',  'Numeric Memory',       +1.0, False),
    ('x20018_2_0', 'Prospective Memory',   +1.0, False),
]
cog_m = df[['eid']].merge(cog[['eid'] + [c[0] for c in cog_defs]], on='eid', how='left')
cog_z_cols = []
for col, lbl, sgn, do_log in cog_defs:
    v = pd.to_numeric(cog_m[col], errors='coerce').to_numpy(float)
    v[v < 0] = np.nan
    if col == 'x20018_2_0': v = np.where(np.isfinite(v), (v == 1).astype(float), np.nan)
    elif do_log: v = np.where(v > 0, np.log(v), np.nan)
    v = sgn * v
    cog_m[lbl] = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-12)
    cog_z_cols.append(lbl)
cog_m['Global Cognition (g)'] = np.where(cog_m[cog_z_cols].notna().sum(axis=1) >= 4, cog_m[cog_z_cols].mean(axis=1), np.nan)

phq = pd.read_csv(f'{TBL}/PHQ9.csv')
phq_eid = 'eid' if 'eid' in phq.columns else phq.columns[0]
phq_m = df[['eid']].merge(phq.rename(columns={phq_eid: 'eid'}), on='eid', how='left')

phe_traits = []
for c2, c0, desc, dom in chosen_cols:
    if desc == 'Fluid intelligence score': continue
    use_col, inst_used = None, None
    if c2 is not None:
        v2 = pd.to_numeric(nm_m[c2], errors='coerce').to_numpy(float)
        v2[v2 < 0] = np.nan
        if np.isfinite(v2).sum() >= 5000 and np.nanstd(v2) > 1e-8:
            use_col, inst_used, vals = c2, 2, v2
    if use_col is None and c0 is not None:
        v0 = pd.to_numeric(nm_m[c0], errors='coerce').to_numpy(float)
        v0[v0 < 0] = np.nan
        if np.isfinite(v0).sum() >= 5000 and np.nanstd(v0) > 1e-8:
            use_col, inst_used, vals = c0, 0, v0
    if use_col is not None:
        phe_traits.append((desc, dom, inst_used, vals))

for clbl in ['Global Cognition (g)'] + cog_z_cols:
    phe_traits.append((clbl, 'Cognition', 2, cog_m[clbl].to_numpy(float)))
phq_num_cols = [c for c in phq_m.columns if c != 'eid']
if phq_num_cols:
    pv_mat = phq_m[phq_num_cols].apply(pd.to_numeric, errors='coerce')
    pv_mat[pv_mat < 0] = np.nan
    phe_traits.append(('PHQ-9 Depression Score', 'Mood & Psychosocial', 2, pv_mat.mean(axis=1).to_numpy(float)))

# Run BP-adjusted scan for all 3 clinical traits
phe_orig = pd.read_csv(f'{OUT}/TableS6_PhenomeWide_Assoc.csv')
trait_specs = [
    ('Cortex_Comp_W',       'Cortex Comp |W-|',   r'Cortex Comp $|W^-|$'),
    ('blk_FPN_DMN_comp_w',  'FPN–DMN Comp',       r'FPN–DMN $|W^-|$'),
    ('Inter_vs_Intra_Comp', 'Inter / Intra Comp', r'Inter / Intra Comp'),
]
all_comp_bp = []
for tcol, tlbl, _ in trait_specs:
    xv = df[tcol].to_numpy(float)
    rows_t = []
    for desc, dom, inst_u, yv in phe_traits:
        C_u = C_inst2_bp if inst_u == 2 else C_inst0_bp
        r, p, n = partial_r(yv, xv, C_u)
        if np.isfinite(p):
            rows_t.append({'gec_trait': tlbl, 'phenotype': desc, 'domain': dom, 'instance': inst_u,
                           'r_bp_adj': r, 'p_bp_adj': p, 'neglog10p_bp': -np.log10(max(p, 1e-300)), 'N_bp': n})
    bt = pd.DataFrame(rows_t)
    bt['q_fdr_bp'] = bh_fdr(bt['p_bp_adj'].to_numpy())
    ot = phe_orig[(phe_orig['gec_trait'] == tlbl) & (phe_orig['phenotype'] != 'Fluid intelligence score')].copy()
    mt = ot.merge(bt[['phenotype', 'r_bp_adj', 'p_bp_adj', 'neglog10p_bp', 'q_fdr_bp']], on='phenotype', how='inner')
    all_comp_bp.append(mt)
    rp = float(np.corrcoef(mt['r'], mt['r_bp_adj'])[0, 1])
    sl = float(np.polyfit(mt['r'], mt['r_bp_adj'], 1)[0])
    print(f"  {tlbl:20s}: before-vs-after BP r = {rp:.4f}, slope = {sl:.4f}, FDR_bp = {int((mt['q_fdr_bp']<0.05).sum())}")

comp_all = pd.concat(all_comp_bp, ignore_index=True)
comp_all.to_csv(f'{OUT}/TableS6_PhenomeWide_BPadj.csv', index=False)

# ------------------------------------------------------------------------------
# 2. Plot 4-Row Symmetric Figure S8 (8.2 in x 11.4 in)
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(8.2, 8.8), dpi=300, facecolor='white')
gs = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.0, 1.0, 0.98],
                       hspace=0.50, left=0.095, right=0.97, top=0.96, bottom=0.055)

def plabel(ax, ch, dx=-0.12, dy=1.06):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=11.0, fontweight='bold', va='bottom', ha='left')

def clean_name(s):
    s = s.replace('Global Cognition (g)', 'Global Cog. (g)').replace('Fluid Intelligence', 'Fluid Intel.')
    s = s.replace('Alcohol intake frequency', 'Alcohol freq.').replace('Systolic Blood Pressure', 'Systolic BP')
    s = s.replace('Diastolic Blood Pressure', 'Diastolic BP').replace('Long-standing illness, disability or infirmity', 'Long-standing illness')
    s = s.replace("Suffer from 'nerves'", "Nerves").replace('Particulate matter air pollution (pm10)', 'PM10 pollution')
    s = s.replace('Index of Multiple Deprivation (England)', 'Deprivation index')
    return s[:17] + '…' if len(s) > 18 else s

def draw_manhattan(ax, sub_df, p_col, q_col, y_col, ylabel, title_str):
    sub = sub_df.copy()
    sub['dom_rank'] = sub['domain'].map({d: i for i, d in enumerate(DOM_ORDER)})
    sub = sub.sort_values(['dom_rank', p_col]).reset_index(drop=True)
    xs, dom_mids, dom_bounds = [], [], []
    cur_x = 0.0
    for d_i, dom in enumerate(DOM_ORDER):
        idx_d = sub.index[sub['domain'] == dom].tolist()
        if not idx_d: continue
        st_x = cur_x
        for _ in idx_d: xs.append(cur_x); cur_x += 1.0
        dom_mids.append((dom, 0.5 * (st_x + cur_x - 1.0)))
        cur_x += 4.0
        if d_i < len(DOM_ORDER) - 1: dom_bounds.append(cur_x - 2.0)
    sub['x'] = xs
    bonf_y = -np.log10(0.05 / len(sub))
    fdr_s = sub[sub[q_col] < 0.05]
    fdr_y = -np.log10(fdr_s[p_col].max()) if len(fdr_s) else -np.log10(0.05)
    for bx in dom_bounds: ax.axvline(bx, color='#EEEEEE', lw=0.75, zorder=0)
    ax.axhline(bonf_y, color='#C85A32', ls='--', lw=0.75, alpha=0.85, label=f'Bonf. ($p={0.05/len(sub):.1e}$)')
    ax.axhline(fdr_y, color='#888888', ls=':', lw=0.75, alpha=0.85, label='BH-FDR ($q<0.05$)')
    for _, r in sub.iterrows():
        c = DOM_COLS[r['domain']]
        sig = r[q_col] < 0.05
        ax.scatter(r['x'], r[y_col], s=22 if sig else 10, color=c,
                   alpha=0.92 if sig else 0.34, edgecolors='white' if sig else 'none', lw=0.25, zorder=3)
    # 1 top significant hit per domain (prevents clutter cleanly!)
    lab_rows = []
    for dom in DOM_ORDER:
        ds = sub[(sub['domain'] == dom) & (sub[q_col] < 0.05)].sort_values(p_col)
        if len(ds): lab_rows.append(ds.iloc[0])
    for i_l, r in enumerate(lab_rows):
        nm = clean_name(r['phenotype'])
        dx_o = 4 if r['x'] < cur_x * 0.72 else -4
        ha_o = 'left' if dx_o > 0 else 'right'
        dy_o = 5 if i_l % 2 == 0 else 10
        if r['domain'] == 'General Health': dx_o, dy_o, ha_o = 3, 14, 'left'
        if r['domain'] == 'Mood & Psychosocial': dx_o, dy_o, ha_o = -4, 9, 'right'
        if r['domain'] == 'Environment': dx_o, dy_o, ha_o = 4, 8, 'left'
        ax.annotate(nm, (r['x'], r[y_col]), xytext=(dx_o, dy_o), textcoords='offset points',
                    fontsize=5.8, color='#111111', ha=ha_o, va='bottom',
                    arrowprops=dict(arrowstyle='-', color='#AAAAAA', lw=0.4))
    ax.set_xticks([m[1] for m in dom_mids])
    ax.set_xticklabels([m[0] for m in dom_mids], rotation=18, ha='right', fontsize=6.1)
    ax.set_xlim(-3, cur_x - 1)
    ax.set_ylim(0, max(sub[y_col].max() * 1.26, bonf_y + 1.5))
    ax.set_ylabel(ylabel, fontsize=7.3)
    ax.set_title(title_str, fontsize=7.5, pad=4)
    ax.legend(loc='upper right', fontsize=5.8)

def draw_bp_scatter(ax, mt_df, title_str):
    rp = float(np.corrcoef(mt_df['r'], mt_df['r_bp_adj'])[0, 1])
    sl = float(np.polyfit(mt_df['r'], mt_df['r_bp_adj'], 1)[0])
    lim = max(mt_df['r'].abs().max(), mt_df['r_bp_adj'].abs().max()) * 1.18
    ax.plot([-lim, lim], [-lim, lim], ls='--', color='#666666', lw=0.85, zorder=1)
    ax.axhline(0, color='#DDDDDD', lw=0.6, zorder=0)
    ax.axvline(0, color='#DDDDDD', lw=0.6, zorder=0)
    for _, r in mt_df.iterrows():
        sig = (r['q_fdr'] < 0.05) or (r['q_fdr_bp'] < 0.05)
        ax.scatter(r['r'], r['r_bp_adj'], s=24 if sig else 11, color=DOM_COLS[r['domain']],
                   alpha=0.92 if sig else 0.40, edgecolors='white' if sig else 'none', lw=0.3, zorder=3)
    # Label top 1 positive + top 1 negative cleanly
    pos1 = mt_df[mt_df['r'] > 0].sort_values('p').head(1)
    neg1 = mt_df[mt_df['r'] < 0].sort_values('p').head(1)
    for _, r in pd.concat([pos1, neg1]).iterrows():
        nm = clean_name(r['phenotype'])
        if r['r'] > 0:
            dx_t, dy_t, ha_t = -6, 6, 'right'
        else:
            dx_t, dy_t, ha_t = 6, -9, 'left'
        ax.annotate(nm, (r['r'], r['r_bp_adj']), xytext=(dx_t, dy_t), textcoords='offset points',
                    fontsize=5.7, color='#222222', ha=ha_t,
                    arrowprops=dict(arrowstyle='-', color='#BBBBBB', lw=0.4))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Partial $r$ before BP adj.', fontsize=7.1)
    ax.set_ylabel('Partial $r$ after BP adj.', fontsize=7.1)
    ax.set_title(title_str, fontsize=7.5, pad=4)
    ax.text(0.05, 0.94, f'Profile $r = {rp:.4f}$\nSlope $= {sl:.3f}$',
            transform=ax.transAxes, ha='left', va='top', fontsize=6.3,
            bbox=dict(boxstyle='round,pad=0.22', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))

# Row 1: FPN-DMN |W-| (Unadjusted Manhattan + Before-vs-After BP scatter)
gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.62, 1.0], wspace=0.26)
orig_fd = phe_orig[(phe_orig['gec_trait'] == 'FPN–DMN Comp') & (phe_orig['phenotype'] != 'Fluid intelligence score')]
mt_fd   = comp_all[comp_all['gec_trait'] == 'FPN–DMN Comp']
ax_a = fig.add_subplot(gs_r1[0])
draw_manhattan(ax_a, orig_fd, 'p', 'q_fdr', 'neglog10p', r'$-\log_{10}(p)$',
               f'FPN–DMN $|W^-|$ unadjusted ({len(orig_fd)} traits; {int((orig_fd["q_fdr"]<0.05).sum())} FDR, {int((orig_fd["p"]<0.05/len(orig_fd)).sum())} Bonf.)')
plabel(ax_a, 'a', dx=-0.12, dy=1.06)
ax_b = fig.add_subplot(gs_r1[1])
draw_bp_scatter(ax_b, mt_fd, r'FPN–DMN $|W^-|$: before vs after BP')
plabel(ax_b, 'b', dx=-0.24, dy=1.06)

# Row 2: Inter / Intra Comp (Unadjusted Manhattan + Before-vs-After BP scatter)
gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.62, 1.0], wspace=0.26)
orig_ii = phe_orig[(phe_orig['gec_trait'] == 'Inter / Intra Comp') & (phe_orig['phenotype'] != 'Fluid intelligence score')]
mt_ii   = comp_all[comp_all['gec_trait'] == 'Inter / Intra Comp']
ax_c = fig.add_subplot(gs_r2[0])
draw_manhattan(ax_c, orig_ii, 'p', 'q_fdr', 'neglog10p', r'$-\log_{10}(p)$',
               f'Inter / Intra Comp unadjusted ({len(orig_ii)} traits; {int((orig_ii["q_fdr"]<0.05).sum())} FDR, {int((orig_ii["p"]<0.05/len(orig_ii)).sum())} Bonf.)')
plabel(ax_c, 'c', dx=-0.12, dy=1.06)
ax_d = fig.add_subplot(gs_r2[1])
draw_bp_scatter(ax_d, mt_ii, r'Inter / Intra: before vs after BP')
plabel(ax_d, 'd', dx=-0.24, dy=1.06)

# Row 3: e — 0-yr vs 2-yr lag Reverse-Causation Cox PH Sensitivity (BP-adjusted)
cox_df = pd.read_csv(f'{OUT}/TableS7_Cox_Survival_6metrics_BPadj.csv')
gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2], width_ratios=[0.24, 1.0], wspace=0.02)
ax_g = fig.add_subplot(gs_r3[1])
key_eps = ['All-Cause Dementia', 'Heart Failure', 'All-Cause Mortality']
key_preds = [
    ('Cortex_Comp_W',       r'Cortex $|W^-|$',  '#1F4E79'),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$', '#C84B31'),
    ('Inter_vs_Intra_Comp', r'Inter/Intra',     '#2A9D8F'),
]
ax_g.axvline(1.0, color='#555555', ls='--', lw=0.8)
y_ticks, y_labels = [], []
y_cur = 0
for ep in key_eps:
    for pcol, plbl, col_p in key_preds:
        r0 = cox_df[(cox_df['lag_yr'] == 0.0) & (cox_df['endpoint'] == ep) & (cox_df['pred_col'] == pcol)]
        r2 = cox_df[(cox_df['lag_yr'] == 2.0) & (cox_df['endpoint'] == ep) & (cox_df['pred_col'] == pcol)]
        if len(r0) and len(r2):
            v0, v2 = r0.iloc[0], r2.iloc[0]
            ax_g.errorbar(v0['HR'], y_cur - 0.14, xerr=[[v0['HR']-v0['CI_lo']], [v0['CI_hi']-v0['HR']]],
                          fmt='o', color=col_p, ms=3.8, elinewidth=1.05, capsize=1.8,
                          label='0-yr lag (full follow-up)' if y_cur == 0 else None)
            ax_g.errorbar(v2['HR'], y_cur + 0.14, xerr=[[v2['HR']-v2['CI_lo']], [v2['CI_hi']-v2['HR']]],
                          fmt='s', color=col_p, mfc='white', mec=col_p, mew=0.95, ms=3.6, elinewidth=0.95, capsize=1.8,
                          label='2-yr lag (excluding early cases)' if y_cur == 0 else None)
            y_ticks.append(y_cur)
            y_labels.append(f"{ep.replace('All-Cause ', '')} — {plbl} (n={int(v0['N_events'])}→{int(v2['N_events'])})")
            y_cur += 1
    y_cur += 0.55
ax_g.set_yticks(y_ticks); ax_g.set_yticklabels(y_labels, fontsize=6.4)
ax_g.invert_yaxis()
ax_g.set_xlim(0.85, 2.30)
ax_g.set_xlabel('Hazard ratio per 1 s.d. lower competitive GEC (95% CI, Base+Age+Age²+BP)', fontsize=7.2)
ax_g.set_title('Reverse-causation sensitivity: 0-year vs 2-year lag prospective Cox PH', fontsize=7.6, pad=4)
ax_g.legend(loc='lower right', fontsize=6.2, frameon=True, facecolor='white', edgecolor='#DDDDDD')
plabel(ax_g, 'e', dx=-0.34, dy=1.06)

out_base = f'{OUT}/FigureS8_Extended_Clinical_CoxLag'
fig.savefig(out_base + '.pdf', dpi=300)
fig.savefig(out_base + '.svg', dpi=300)
fig.savefig(out_base + '.png', dpi=300)
plt.close(fig)
print(f'Saved symmetric 4-row Figure S8: {out_base}.png')
