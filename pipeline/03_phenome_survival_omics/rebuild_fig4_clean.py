#!/usr/bin/env python3
"""
Final Polished Figure 4 & Figure S8:
  - 4a: Phenome-wide Manhattan plot of Cortex Comp |W-| (161 UKB traits; Base+Age[+dAge]).
  - 4b: Complete 8-column Instance-2 Cognition heatmap (controlling Base + Age + Systolic/Diastolic BP):
        5 macro (Fig 3a) + FPN-DMN (|W-|, W+, Static FC), rotated crisp x-labels.
  - 4c: Complete 6-metric x 10-endpoint Prospective Cox PH Hazard Ratio heatmap (controlling Base + Age + Age^2 + BP):
        All 5 macro (Fig 3a) + FPN-DMN |W-|, with exact HR & * (p<0.05) / ** (BH-FDR q<0.05).
  - 4d & 4e: Unbiased Kaplan-Meier Cumulative Incidence by Cortex Comp |W-| tertile (matching 4a!)
        for Incident All-Cause Dementia (n = 91) and Incident Heart Failure (n = 346).
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter, KaplanMeierFitter
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 8.5,
    'axes.titlesize': 8.5,
    'axes.labelsize': 7.8,
    'xtick.labelsize': 6.8,
    'ytick.labelsize': 6.8,
    'legend.fontsize': 6.4,
    'axes.linewidth': 0.75,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'legend.frameon': False,
})

STEP1 = './full_cohort_data/step1_extracted'
DATA  = './full_cohort_data'
TBL   = './ukb_tables/table'
OUT   = './full_cohort_data/fig4_outputs'

COL_COMP = '#1F5A99'
COL_COOP = '#C85A32'
COL_TEAL = '#2A9D8F'
COL_GREY = '#6E7781'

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

def zcol(a):
    a = np.asarray(a, float)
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
    ry = yy - CC @ np.linalg.lstsq(CC, yy, rcond=None)[0]
    rx = xx - CC @ np.linalg.lstsq(CC, xx, rcond=None)[0]
    r  = float(np.corrcoef(rx, ry)[0, 1])
    dof = n - CC.shape[1] - 1
    p  = float(2.0 * t_dist.sf(abs(r * np.sqrt(dof / max(1.0 - r*r, 1e-12))), dof))
    return r, p, n

# ------------------------------------------------------------------------------
# 1. Load data + BP_2_0
# ------------------------------------------------------------------------------
df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv',
                  usecols=['eid', 'Cortex_Comp_W', 'Comp_Asymmetry', 'Comp_Coop_Balance', 'Inter_vs_Intra_Comp',
                           'Coop_Control_W', 'blk_FPN_DMN_comp_w', 'blk_FPN_DMN_coop_w', 'blk_FPN_DMN_fc',
                           'sc_max', 'r_comp'])
cov = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
bp  = pd.read_csv(f'{TBL}/UKB_BP_2_0.csv', sep='\t')
att = pd.read_csv(f'{TBL}/UKB_AttendDate.csv', usecols=['eid', 'AttendDate_2_0'])
bas_c0 = pd.read_csv(f'{TBL}/UKB_Basic.csv', sep=';', usecols=['eid', 'Centre_0_0'])
df  = df2.merge(cov[['eid', 'AgeAttend_2_0', 'Sex_0_0', 'BMI', 'Centre_2_0',
                     'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0', 'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0']],
                on='eid').merge(bp, on='eid', how='left').merge(att, on='eid', how='left').merge(bas_c0, on='eid', how='left')
for c in ['BMI', 't1_vol_eTIV_2_0', 'Systolic_BP_corrected', 'Diastolic_BP_corrected']:
    df[c] = df[c].fillna(df[c].median())

site_d = pd.get_dummies(df['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
# Base + Age + Systolic/Diastolic BP for 4b & 4c (ruling out blood-pressure confounding!)
C_bp = np.column_stack([np.ones(len(df))] +
                       [zcol(df[c]) for c in ['AgeAttend_2_0','Sex_0_0','BMI','t1_vol_eTIV_2_0',
                                              'fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0',
                                              'sc_max','r_comp','Systolic_BP_corrected','Diastolic_BP_corrected']] +
                       [site_d.to_numpy(float)])

# ------------------------------------------------------------------------------
# 2. Panel b: Complete 8-Column Instance-2 Cognition Heatmap (Base + Age + BP)
# ------------------------------------------------------------------------------
cog = pd.read_csv(f'{TBL}/UKB_CognitiveScores.txt').rename(columns={'xeid': 'eid'})
cog_defs = [
    ('x20016_2_0', 'Fluid Intelligence',   +1.0, False),
    ('x23324_2_0', 'Symbol Digit',         +1.0, False),
    ('x6373_2_0',  'Matrix Pattern',       +1.0, False),
    ('x21004_2_0', 'Tower Rearranging',    +1.0, False),
    ('x6348_2_0',  'Trail Making A (inv)', -1.0, True),
    ('x20023_2_0', 'Reaction Time (inv)',  -1.0, True),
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
cog_order = ['Global Cognition (g)'] + cog_z_cols

cog_preds = [
    ('Cortex_Comp_W',       'Cortex |W−|'),
    ('Coop_Control_W',      'Cortex W+'),
    ('Inter_vs_Intra_Comp', 'Inter/Intra'),
    ('blk_FPN_DMN_comp_w',  'FPN–DMN |W−|'),
    ('blk_FPN_DMN_fc',      'FPN–DMN FC'),
]
M_cog = np.zeros((len(cog_order), len(cog_preds)))
P_cog = np.ones((len(cog_order), len(cog_preds)))
cog_rows = []
for j, (pcol, plbl) in enumerate(cog_preds):
    xv = df[pcol].to_numpy(float)
    for i, cd in enumerate(cog_order):
        rv, pv, nv = partial_r(cog_m[cd].to_numpy(float), xv, C_bp)
        M_cog[i, j] = rv; P_cog[i, j] = pv
        cog_rows.append({'predictor': plbl, 'cog_domain': cd, 'r_bp_adj': rv, 'p_bp_adj': pv, 'N': nv})
Q_cog = bh_fdr(P_cog.ravel()).reshape(P_cog.shape)
pd.DataFrame(cog_rows).to_csv(f'{OUT}/fig4_cognition_8col_bp_adj.csv', index=False)

# ------------------------------------------------------------------------------
# 3. Panel c: All 6 Core Metrics x 10 Incident Endpoints (Cox PH, Base + Age + Age^2 + BP)
# ------------------------------------------------------------------------------
print('=== Running 6-Metric x 10-Endpoint Cox PH (Base + Age + Age^2 + BP) ===')
icd_c = pd.read_excel(f'{TBL}/UKB_ICD10_Coding.xlsx')
icd_c = icd_c[icd_c['DataType'].astype(str).str.strip() == 'Date']
c2f = {str(r['Code']).strip().upper(): f"p{int(r['Field ID'])}" for _, r in icd_c.iterrows()}
with open(f'{TBL}/UKB_ICD10_Date.csv') as f:
    icd_hdr = set(f.readline().strip().split(','))

ENDPOINTS = [
    ('All-Cause Dementia',   ['F00', 'F01', 'F02', 'F03', 'G30']),
    ("Parkinson's Disease",  ['G20']),
    ('Stroke',               ['I60', 'I61', 'I63', 'I64']),
    ('Heart Failure',        ['I50']),
    ('COPD',                 ['J44']),
    ('Type 2 Diabetes',      ['E11']),
    ('Atrial Fibrillation',  ['I48']),
    ('Hypertension',         ['I10']),
    ('Major Depression',     ['F32', 'F33']),
]
need_icd = ['eid'] + sorted(set(c2f[c] for _, cs in ENDPOINTS if cs for c in cs if c in c2f and c2f[c] in icd_hdr))
icd_df = pd.read_csv(f'{TBL}/UKB_ICD10_Date.csv', usecols=need_icd, low_memory=False)
dod_df = pd.read_csv(f'{TBL}/UKB_date_of_death.csv').rename(columns={'userId': 'eid'})
surv_m = df.merge(dod_df[['eid', '40000_0_0']], on='eid', how='left').merge(icd_df, on='eid', how='left')

t_scan  = pd.to_datetime(surv_m['AttendDate_2_0'], errors='coerce')
t_death = pd.to_datetime(surv_m['40000_0_0'], errors='coerce')

# Official UK Biobank regional hospital inpatient censoring dates (verified against 500k monthly completeness cliff):
# England (HES): 2022-10-31; Scotland (SMR, 11004/11005): 2022-08-31; Wales (PEDW, 11003/11022/11023): 2022-05-31
def regional_cutoff(c0):
    if c0 in (11004, 11005): return pd.Timestamp('2022-08-31')
    if c0 in (11003, 11022, 11023): return pd.Timestamp('2022-05-31')
    return pd.Timestamp('2022-10-31')

censor_reg = surv_m['Centre_0_0'].map(regional_cutoff)
censor_sync2021 = pd.Series(pd.Timestamp('2021-09-30'), index=surv_m.index)
ep_dates = {}
for ep_name, cs in ENDPOINTS:
    cols = [c2f[c] for c in cs if c in c2f and c2f[c] in icd_hdr]
    ep_dates[ep_name] = pd.DataFrame({c: pd.to_datetime(surv_m[c], errors='coerce') for c in cols}).min(axis=1)

cox_covs = pd.DataFrame({
    'age': zcol(surv_m['AgeAttend_2_0']), 'age2': zcol(surv_m['AgeAttend_2_0'])**2,
    'sex': zcol(surv_m['Sex_0_0']), 'bmi': zcol(surv_m['BMI']), 'tiv': zcol(surv_m['t1_vol_eTIV_2_0']),
    'mot': zcol(surv_m['fmri_all_mean_2_0']), 'tsnr': zcol(surv_m['fmri_tSNR_clean_2_0']),
    'dmri': zcol(surv_m['dmri_outlier_corr_2_0']), 'sc_max': zcol(surv_m['sc_max']), 'r_comp': zcol(surv_m['r_comp']),
    'sbp': zcol(surv_m['Systolic_BP_corrected']), 'dbp': zcol(surv_m['Diastolic_BP_corrected']),
})
for c in site_d.columns:
    if c != 'site_11028': cox_covs[c] = site_d[c].to_numpy(float)

# All 6 core metrics (sign aligned to aging direction: lower Comp, higher Asym, lower Coop)
cox_preds = [
    ('Cortex_Comp_W',       'Cortex |W−| (↓)',  -1.0),
    ('Comp_Asymmetry',      'Comp Asym. (↑)',   +1.0),
    ('Comp_Coop_Balance',   'Comp/Coop (↓)',    -1.0),
    ('Inter_vs_Intra_Comp', 'Inter/Intra (↓)',  -1.0),
    ('Coop_Control_W',      'Cortex W+ (↓)',    -1.0),
    ('blk_FPN_DMN_comp_w',  'FPN–DMN |W−| (↓)', -1.0),
]

cox_cache_path = f'{OUT}/TableS7_Cox_Survival_6metrics_BPadj.csv'
joint_diff_path = f'{OUT}/TableS7_Cox_JointCompCoop_Diff.csv'
sync2021_path = f'{OUT}/TableS7_Cox_Sync2021_Sensitivity.csv'

from scipy.stats import norm as norm_dist

def run_cox_suite(censor_series, include_2yr=True):
    rows_main, rows_joint = [], []
    lags = [0.0, 2.0] if include_2yr else [0.0]
    for lag_yr in lags:
        for ep_name, _ in ENDPOINTS:
            t_ev = ep_dates[ep_name]
            c_dt = censor_series
            lag_td = pd.Timedelta(days=int(lag_yr * 365.25))
            valid_base = t_scan.notna() & (t_scan + lag_td < c_dt) & (t_death.isna() | (t_death > t_scan + lag_td))
            no_prev = t_ev.isna() | (t_ev > t_scan + lag_td)
            keep = valid_base & no_prev
            t_end = pd.concat([t_ev.fillna(c_dt), t_death.fillna(c_dt), c_dt], axis=1).min(axis=1)
            dur_yr = (t_end - (t_scan + lag_td)).dt.days / 365.25
            event  = (t_ev.notna() & (t_ev <= t_end) & (t_ev <= c_dt)).astype(int)
            keep = keep & (dur_yr > 0.0)
            if int(event[keep].sum()) < 20: continue
            py_tot = float(dur_yr[keep].sum())
            for pcol, plbl, sgn in cox_preds:
                cdf = cox_covs[keep].copy()
                if ep_name == 'Hypertension':
                    cdf = cdf.drop(columns=['sbp', 'dbp'])
                cdf['pred'] = (sgn * zcol(surv_m[pcol]))[keep]
                cdf['dur']  = dur_yr[keep].to_numpy(float)
                cdf['ev']   = event[keep].to_numpy(int)
                cdf = cdf.dropna()
                for sc_col in [c for c in cdf.columns if c.startswith('site_')]:
                    if cdf.loc[cdf['ev'] == 1, sc_col].sum() < 3: cdf = cdf.drop(columns=[sc_col])
                cph = CoxPHFitter(penalizer=0.0)
                cph.fit(cdf, duration_col='dur', event_col='ev')
                rows_main.append({
                    'lag_yr': lag_yr, 'endpoint': ep_name, 'pred_col': pcol, 'predictor': plbl,
                    'N_at_risk': int(len(cdf)), 'N_events': int(cdf['ev'].sum()), 'person_years': round(py_tot, 1),
                    'HR': float(np.exp(cph.params_['pred'])),
                    'CI_lo': float(np.exp(cph.confidence_intervals_.loc['pred', '95% lower-bound'])),
                    'CI_hi': float(np.exp(cph.confidence_intervals_.loc['pred', '95% upper-bound'])),
                    'p': float(cph.summary.loc['pred', 'p']),
                })
            # Unified joint Comp vs Coop Wald difference test in the EXACT same model & covariates (lag 0)
            if lag_yr == 0.0:
                jdf = cox_covs[keep].copy()
                if ep_name == 'Hypertension':
                    jdf = jdf.drop(columns=['sbp', 'dbp'])
                jdf['comp_dn'] = (-1.0 * zcol(surv_m['Cortex_Comp_W']))[keep]
                jdf['coop_dn'] = (-1.0 * zcol(surv_m['Coop_Control_W']))[keep]
                jdf['dur'] = dur_yr[keep].to_numpy(float)
                jdf['ev']  = event[keep].to_numpy(int)
                jdf = jdf.dropna()
                for sc_col in [c for c in jdf.columns if c.startswith('site_')]:
                    if jdf.loc[jdf['ev'] == 1, sc_col].sum() < 3: jdf = jdf.drop(columns=[sc_col])
                cph_j = CoxPHFitter(penalizer=0.0)
                cph_j.fit(jdf, duration_col='dur', event_col='ev')
                b_c = float(cph_j.params_['comp_dn']); b_p = float(cph_j.params_['coop_dn'])
                V = cph_j.variance_matrix_
                se_diff = float(np.sqrt(V.loc['comp_dn','comp_dn'] + V.loc['coop_dn','coop_dn'] - 2.0*V.loc['comp_dn','coop_dn']))
                dlog = b_c - b_p
                z_d = dlog / max(se_diff, 1e-12)
                p_d = float(2.0 * norm_dist.sf(abs(z_d)))
                rows_joint.append({
                    'endpoint': ep_name, 'N_at_risk': int(len(jdf)), 'N_events': int(jdf['ev'].sum()),
                    'person_years': round(py_tot, 1),
                    'beta_comp': b_c, 'beta_coop': b_p, 'delta_logHR': dlog, 'se_diff': se_diff, 'z_diff': z_d, 'p_diff': p_d
                })
    res_m = pd.DataFrame(rows_main)
    for lag_yr in lags:
        for pcol, _, _ in cox_preds:
            m = (res_m['lag_yr'] == lag_yr) & (res_m['pred_col'] == pcol)
            if m.sum(): res_m.loc[m, 'q_fdr'] = bh_fdr(res_m.loc[m, 'p'].to_numpy())
    res_j = pd.DataFrame(rows_joint)
    if len(res_j):
        res_j['q_diff'] = bh_fdr(res_j['p_diff'].to_numpy())
    return res_m, res_j

cox_df, joint_df = run_cox_suite(censor_reg, include_2yr=True)
cox_df.to_csv(cox_cache_path, index=False)
joint_df.to_csv(joint_diff_path, index=False)
print('=== Unified Joint Comp - Coop Difference (Official Regional Inpatient Cutoffs) ===')
print(joint_df[['endpoint','N_events','person_years','delta_logHR','z_diff','p_diff','q_diff']].round(4).to_string(index=False))

sync_df, sync_j = run_cox_suite(censor_sync2021, include_2yr=False)
sync_df.to_csv(sync2021_path, index=False)
print('\n=== Synchronized 2021-09-30 Sensitivity (Joint Comp - Coop) ===')
print(sync_j[['endpoint','N_events','person_years','delta_logHR','z_diff','p_diff']].round(4).to_string(index=False))

c0 = cox_df[cox_df['lag_yr'] == 0.0]
for pcol in ['Cortex_Comp_W', 'blk_FPN_DMN_comp_w', 'Inter_vs_Intra_Comp']:
    sub = c0[(c0['pred_col'] == pcol) & (c0['p'] < 0.05)]
    hits = ', '.join(f"{r['endpoint']}({r['HR']:.2f},q={r['q_fdr']:.3f})" for _, r in sub.iterrows())
    print(f"  {pcol:20s} (BP-adj p<0.05): {hits}")

# ------------------------------------------------------------------------------
# 4. PLOT FINAL POLISHED FIGURE 4 (180 mm x 216 mm)
# ------------------------------------------------------------------------------
phe_df = pd.read_csv(f'{OUT}/TableS6_PhenomeWide_Assoc.csv')

def plot_manhattan_ax(ax, trait_lbl, title_str):
    sub = phe_df[(phe_df['gec_trait'] == trait_lbl) & (phe_df['phenotype'] != 'Fluid intelligence score')].copy()
    sub['q_fdr'] = multipletests(sub['p'].to_numpy(dtype=float), method='fdr_bh')[1]
    sub['dom_rank'] = sub['domain'].map({d: i for i, d in enumerate(DOM_ORDER)})
    sub = sub.sort_values(['dom_rank', 'p']).reset_index(drop=True)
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
    fdr_s  = sub[sub['q_fdr'] < 0.05]
    fdr_y  = -np.log10(fdr_s['p'].max()) if len(fdr_s) else -np.log10(0.05)
    for bx in dom_bounds: ax.axvline(bx, color='#EEEEEE', lw=0.8, zorder=0)
    ax.axhline(bonf_y, color=COL_COOP, ls='--', lw=0.75, alpha=0.85, label=f'Bonferroni ($p={0.05/len(sub):.1e}$)')
    ax.axhline(fdr_y,  color='#888888', ls=':',  lw=0.75, alpha=0.85, label='BH-FDR ($q<0.05$)')
    for _, r in sub.iterrows():
        c = DOM_COLS[r['domain']]
        sig = r['q_fdr'] < 0.05
        ax.scatter(r['x'], r['neglog10p'], s=22 if sig else 11, color=c,
                   alpha=0.92 if sig else 0.35, edgecolors='white' if sig else 'none', lw=0.3, zorder=3)
    labeled = []
    for dom in DOM_ORDER:
        ds = sub[(sub['domain'] == dom) & (sub['q_fdr'] < 0.05)].sort_values('p')
        k = 2 if dom in ('Cognition', 'General Health', 'Lifestyle & Substance') else 1
        for _, r in ds.head(k).iterrows(): labeled.append(r)
    for i_l, r in enumerate(labeled):
        nm = r['phenotype'].replace('Systolic Blood Pressure', 'Systolic BP').replace('Diastolic Blood Pressure', 'Diastolic BP')
        nm = nm.replace('Fluid Intelligence', 'Fluid Intel.').replace('Alcohol intake frequency.', 'Alcohol freq.').replace('Alcohol intake frequency', 'Alcohol freq.')
        nm = nm.replace('Average weekly red wine intake', 'Red wine').replace('Red wine intake - weekly', 'Red wine')
        nm = nm.replace('Long-standing illness, disability or infirmity', 'Long-standing illness')
        nm = nm.replace('Age stopped smoking', 'Age stopped smoking')
        if len(nm) > 21: nm = nm[:20] + '…'
        dx_o = 4 if r['x'] < cur_x * 0.72 else -5
        dy_o = 6 if i_l % 2 == 0 else 11
        ha_o = 'left' if dx_o > 0 else 'right'
        if 'Long-standing' in nm: dx_o, dy_o, ha_o = 6, -3, 'left'
        if 'Alcohol' in nm: dx_o, dy_o, ha_o = 6, 8, 'left'
        if 'Age stopped' in nm: dx_o, dy_o, ha_o = 6, 9, 'left'
        if 'Telomere' in nm: dx_o, dy_o, ha_o = -4, 14, 'right'
        if 'nerves' in nm: dx_o, dy_o, ha_o = -6, 9, 'right'
        ax.annotate(nm, (r['x'], r['neglog10p']), xytext=(dx_o, dy_o), textcoords='offset points',
                    fontsize=5.8, color='#111111', ha=ha_o, va='bottom',
                    arrowprops=dict(arrowstyle='-', color='#AAAAAA', lw=0.45))
    ax.set_xticks([m[1] for m in dom_mids])
    ax.set_xticklabels([m[0] for m in dom_mids], rotation=16, ha='right', fontsize=6.8)
    ax.set_xlim(-3, cur_x - 1)
    ax.set_ylim(0, max(sub['neglog10p'].max() * 1.25, bonf_y + 1.6))
    ax.set_ylabel(r'$-\log_{10}(p)$', fontsize=7.8)
    ax.set_title(title_str, fontsize=8.2, pad=5)
    ax.legend(loc='upper right', fontsize=6.5)

fig = plt.figure(figsize=(7.9, 9.3), dpi=300, facecolor='white')
gs_main = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.95, 1.82, 1.02],
                            hspace=0.46, left=0.155, right=0.97, top=0.955, bottom=0.06)

def plabel(ax, ch, dx=-0.14, dy=1.06):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=11.5, fontweight='bold', va='bottom', ha='left')

# Row 1: Panel a (Phenome-wide Manhattan) + Panel b (Before vs After BP scatter from S8b!)
gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[0], width_ratios=[1.75, 1.0], wspace=0.28)
ax_a = fig.add_subplot(gs_r1[0])
plot_manhattan_ax(ax_a, 'Cortex Comp |W-|',
                  r'Phenome-wide associations of Cortex $|W^-|$ (161 traits, Base+Age)')
plabel(ax_a, 'a', dx=-0.16, dy=1.06)

ax_bp = fig.add_subplot(gs_r1[1])
bp_s6 = pd.read_csv(f'{OUT}/TableS6_PhenomeWide_BPadj.csv')
mt_bp = phe_df[phe_df['gec_trait'] == 'Cortex Comp |W-|'].merge(
    bp_s6[bp_s6['gec_trait'] == 'Cortex Comp |W-|'][['phenotype', 'r_bp_adj', 'q_fdr_bp']], on='phenotype', how='inner')
rp_bp = float(np.corrcoef(mt_bp['r'], mt_bp['r_bp_adj'])[0, 1])
sl_bp = float(np.polyfit(mt_bp['r'], mt_bp['r_bp_adj'], 1)[0])
lim_bp = max(mt_bp['r'].abs().max(), mt_bp['r_bp_adj'].abs().max()) * 1.18
ax_bp.plot([-lim_bp, lim_bp], [-lim_bp, lim_bp], ls='--', color='#666666', lw=0.85, zorder=1)
ax_bp.axhline(0, color='#DDDDDD', lw=0.6, zorder=0); ax_bp.axvline(0, color='#DDDDDD', lw=0.6, zorder=0)
for _, rbp in mt_bp.iterrows():
    sig_b = (rbp['q_fdr'] < 0.05) or (rbp['q_fdr_bp'] < 0.05)
    nlp_b = min(float(-np.log10(max(rbp['p'], 1e-12))), 10.0)
    sz_b  = 7.0 + 3.2 * nlp_b if sig_b else 7.5
    ax_bp.scatter(rbp['r'], rbp['r_bp_adj'], s=sz_b, color=DOM_COLS[rbp['domain']],
                  alpha=0.90 if sig_b else 0.35, edgecolors='white' if sig_b else 'none', lw=0.35, zorder=3)
pos1_bp = mt_bp[mt_bp['r'] > 0].sort_values('p').head(1)
neg_p_bp = mt_bp[mt_bp['r'] < 0].sort_values('p').head(1)
neg_r_bp = mt_bp.sort_values('r_bp_adj', ascending=True).head(1)
for tag_b, sub_b in [('pos', pos1_bp), ('neg_p', neg_p_bp), ('neg_r', neg_r_bp)]:
    if len(sub_b) == 0: continue
    rbp = sub_b.iloc[0]
    if tag_b == 'pos':
        ax_bp.annotate('Global Cog. (g)', (rbp['r'], rbp['r_bp_adj']), xytext=(lim_bp * 0.96, 0.008), textcoords='data',
                       fontsize=5.5, color='#222222', ha='right', va='center',
                       arrowprops=dict(arrowstyle='-', color='#888888', lw=0.45))
    elif tag_b == 'neg_p':
        ax_bp.annotate('Alcohol freq.', (rbp['r'], rbp['r_bp_adj']), xytext=(0.002, -0.027), textcoords='data',
                       fontsize=5.5, color='#222222', ha='left', va='center',
                       arrowprops=dict(arrowstyle='-', color='#888888', lw=0.45))
    else:
        ax_bp.annotate('Age stopped smoking', (rbp['r'], rbp['r_bp_adj']), xytext=(-0.020, -0.0425), textcoords='data',
                       fontsize=5.4, color='#333333', ha='left', va='center',
                       arrowprops=dict(arrowstyle='-', color='#999999', lw=0.45))
ax_bp.set_xlim(-lim_bp, lim_bp); ax_bp.set_ylim(-lim_bp, lim_bp)
ax_bp.set_aspect('equal', adjustable='box')
ax_bp.set_xlabel('Partial $r$ before BP adj.', fontsize=7.0)
ax_bp.set_ylabel('Partial $r$ after BP adj.', fontsize=7.0)
ax_bp.tick_params(labelsize=6.2)
ax_bp.set_title(r'BP sensitivity (Cortex $|W^-|$)', fontsize=7.8, pad=5)
ax_bp.text(0.05, 0.94, f'Profile $r = {rp_bp:.4f}$\nSlope $= {sl_bp:.3f}$',
           transform=ax_bp.transAxes, ha='left', va='top', fontsize=6.2,
           bbox=dict(boxstyle='round,pad=0.22', fc='#F6F8FA', ec='#D0D7DE', lw=0.5))
plabel(ax_bp, 'b', dx=-0.28, dy=1.06)

# Row 2: Panel c (Unified 5-col BP-adjusted Cognition Heatmap) & Panel d (Unified 4-metric Cox Forest)
gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[1], width_ratios=[1.05, 1.10], wspace=0.72)

ax_b = fig.add_subplot(gs_r2[0])
im_b = ax_b.imshow(M_cog, cmap='RdBu_r', vmin=-0.068, vmax=0.068, aspect='auto')
for i in range(len(cog_order)):
    for j in range(len(cog_preds)):
        rv, qv = M_cog[i, j], Q_cog[i, j]
        star = '***' if qv < 1e-3 else ('**' if qv < 1e-2 else ('*' if qv < 0.05 else ''))
        tc = 'white' if abs(rv) > 0.044 else '#111111'
        txt = f'{rv:+.2f}'.replace('0.', '.') + star if abs(rv) >= 0.005 else '.00'
        ax_b.text(j, i, txt, ha='center', va='center', fontsize=5.8, color=tc,
                  fontweight='bold' if i == 0 and star else 'normal')
ax_b.axhline(0.5, color='#222222', lw=0.9)
ax_b.axvline(2.5, color='#222222', lw=0.9)
ax_b.set_yticks(range(len(cog_order))); ax_b.set_yticklabels(cog_order, fontsize=6.6)
ax_b.set_xticks(range(len(cog_preds))); ax_b.set_xticklabels([x[1] for x in cog_preds], rotation=32, ha='right', fontsize=6.6)
for sp in ['top', 'right', 'bottom', 'left']:
    ax_b.spines[sp].set_visible(True); ax_b.spines[sp].set_linewidth(0.55)
ax_b.set_title('Instance-2 cognition (partial $r$, Base+Age+BP)', fontsize=7.6, pad=5)
cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.044, pad=0.03)
cb_b.ax.tick_params(labelsize=6.4); cb_b.set_label('Partial $r$', fontsize=7.0)
plabel(ax_b, 'c', dx=-0.40, dy=1.04)

# Panel d: Unified 4-metric x 10-endpoint Cox PH Forest Plot (Base+Age+Age^2+BP)
ax_c = fig.add_subplot(gs_r2[1])
ep_order = [e[0] for e in ENDPOINTS if e[0] in set(c0['endpoint'])]
ctx_hr_map = c0[c0['pred_col'] == 'Cortex_Comp_W'].set_index('endpoint')['HR'].to_dict()
ep_order = sorted(ep_order, key=lambda e: -ctx_hr_map.get(e, 1.0))
ev_counts = c0[c0['pred_col'] == 'Cortex_Comp_W'].set_index('endpoint')['N_events'].to_dict()

for i in range(len(ep_order)):
    if i % 2 == 1:
        ax_c.axhspan(i - 0.48, i + 0.48, color='#F4F6F8', zorder=0, lw=0)

ax_c.axvline(1.0, color='#555555', ls='--', lw=0.75, zorder=1)

forest_specs = [
    ('Cortex_Comp_W',       r'Cortex $|W^-|$',  '#1F4E79', 'o', -0.27),
    ('Coop_Control_W',      r'Cortex $W^+$',    '#7F8C8D', 'P', -0.09),
    ('Inter_vs_Intra_Comp', r'Inter/Intra',     '#2A9D8F', 'D', +0.09),
    ('blk_FPN_DMN_comp_w',  r'FPN–DMN $|W^-|$', '#C84B31', 's', +0.27),
]

for pcol, plbl, col_f, mk, dy in forest_specs:
    sub = c0[c0['pred_col'] == pcol].set_index('endpoint')
    for i, ep in enumerate(ep_order):
        if ep not in sub.index: continue
        r = sub.loc[ep]
        hr, lo, hi, qv, pv = float(r['HR']), float(r['CI_lo']), float(r['CI_hi']), float(r['q_fdr']), float(r['p'])
        sf = 2 if qv < 0.05 else (1 if pv < 0.05 else 0)
        alpha_pt = 0.98 if sf == 2 else (0.78 if sf == 1 else 0.42)
        lw_pt    = 0.95 if sf >= 1 else 0.60
        mfc_pt   = col_f if sf == 2 else 'white'
        ax_c.errorbar(hr, i + dy, xerr=[[max(0.0, hr - lo)], [max(0.0, hi - hr)]],
                      fmt=mk, color=col_f, mfc=mfc_pt, mec=col_f, mew=0.65,
                      ms=3.1 if sf == 2 else 2.4, elinewidth=lw_pt, capsize=0,
                      alpha=alpha_pt, zorder=4 if sf == 2 else 2)
    ax_c.plot([], [], marker=mk, ls='-', color=col_f, lw=0.95, ms=3.0, label=plbl)

ax_c.set_yticks(range(len(ep_order)))
ax_c.set_yticklabels([f"{e} ({int(ev_counts[e])})" for e in ep_order], fontsize=6.5)
ax_c.invert_yaxis()
ax_c.set_ylim(len(ep_order) - 0.44, -0.52)
ax_c.set_xlim(0.55, 2.25)
ax_c.set_xticks([0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.1])
ax_c.tick_params(axis='x', labelsize=6.6)
ax_c.set_xlabel('Hazard ratio per 1 s.d. lower GEC (95% CI, BP-adj.)', fontsize=7.0)
ax_c.set_title('Incident disease (9 endpoints; filled = FDR $q<0.05$)', fontsize=7.5, pad=16)
ax_c.legend(loc='lower center', bbox_to_anchor=(0.48, 1.005), fontsize=5.6, ncol=4, frameon=False,
            handlelength=1.0, columnspacing=0.65, handletextpad=0.3)
plabel(ax_c, 'd', dx=-0.46, dy=1.08)

# Row 3: Panel d & e — Unbiased Kaplan-Meier by Cortex Comp |W-| tertile (matching 4a!)
gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[2], wspace=0.34)

def plot_km_ctx(ax, ep_name, c_dt, max_yr, ttl_k, badge_txt):
    t_ev = ep_dates[ep_name]
    no_prev = t_scan.notna() & (t_scan < c_dt) & (t_death.isna() | (t_death > t_scan)) & (t_ev.isna() | (t_ev > t_scan))
    t_end = pd.concat([t_ev.fillna(c_dt), t_death.fillna(c_dt), c_dt], axis=1).min(axis=1)
    dur = (t_end - t_scan).dt.days / 365.25
    ev  = (t_ev.notna() & (t_ev <= t_end) & (t_ev <= c_dt)).astype(int)
    keep = no_prev & (dur > 0)
    kdf = pd.DataFrame({'val': surv_m.loc[keep, 'Cortex_Comp_W'], 'dur': dur[keep], 'ev': ev[keep]})
    q33, q67 = np.quantile(kdf['val'], [1/3, 2/3])
    kmf = KaplanMeierFitter()
    for tlbl, msk, col_t in [
        (r'High Cortex $|W^-|$', kdf['val'] > q67, COL_TEAL),
        (r'Mid Cortex $|W^-|$',  (kdf['val'] > q33) & (kdf['val'] <= q67), COL_GREY),
        (r'Low Cortex $|W^-|$',  kdf['val'] <= q33, COL_COOP),
    ]:
        sk = kdf[msk]
        kmf.fit(sk['dur'], event_observed=sk['ev'])
        sf = kmf.survival_function_; ci = kmf.confidence_interval_survival_function_
        ta = sf.index.to_numpy(); kt = ta <= max_yr
        ax.plot(ta[kt], (1 - sf.iloc[:, 0].to_numpy()[kt])*100, color=col_t, lw=1.35, label=tlbl)
        ax.fill_between(ta[kt], (1 - ci.iloc[:, 1].to_numpy()[kt])*100, (1 - ci.iloc[:, 0].to_numpy()[kt])*100,
                        color=col_t, alpha=0.14, edgecolor='none')
    ax.set_xlim(0, max_yr)
    ax.set_xlabel('Follow-up since MRI scan (yr)', fontsize=7.6)
    ax.set_ylabel('1 − Kaplan–Meier (%)', fontsize=7.6)
    ax.tick_params(labelsize=6.8)
    ax.set_title(ttl_k, fontsize=8.0, pad=5)
    ax.legend(loc='upper left', fontsize=6.5)
    ax.text(0.96, 0.08, badge_txt, transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5,
            bbox=dict(boxstyle='round,pad=0.24', fc='#F6F8FA', ec='#D0D7DE', lw=0.55))

ax_d = fig.add_subplot(gs_r3[0])
r_dem = c0[(c0['endpoint']=='All-Cause Dementia') & (c0['pred_col']=='Cortex_Comp_W')].iloc[0]
j_dem = joint_df[joint_df['endpoint']=='All-Cause Dementia'].iloc[0]
plot_km_ctx(ax_d, 'All-Cause Dementia', censor_reg, 7.0,
            f"Incident all-cause dementia (n = {int(r_dem['N_events'])})",
            f"BP-adj. HR = {r_dem['HR']:.2f} / s.d.\n$p={r_dem['p']:.4f}$, FDR $q={r_dem['q_fdr']:.3f}$\nComp−Coop $\\Delta\\log\\mathrm{{HR}}={j_dem['delta_logHR']:+.2f}$, $p_{{\\mathrm{{diff}}}}={j_dem['p_diff']:.2f}$")
plabel(ax_d, 'e', dx=-0.18, dy=1.06)

ax_e = fig.add_subplot(gs_r3[1])
r_hf = c0[(c0['endpoint']=='Heart Failure') & (c0['pred_col']=='Cortex_Comp_W')].iloc[0]
j_hf = joint_df[joint_df['endpoint']=='Heart Failure'].iloc[0]
plot_km_ctx(ax_e, 'Heart Failure', censor_reg, 7.0,
            f"Incident heart failure (n = {int(r_hf['N_events'])})",
            f"BP-adj. HR = {r_hf['HR']:.2f} / s.d.\n$p={r_hf['p']:.4f}$, FDR $q={r_hf['q_fdr']:.3f}$\nComp−Coop $\\Delta\\log\\mathrm{{HR}}={j_hf['delta_logHR']:+.2f}$, $p_{{\\mathrm{{diff}}}}={j_hf['p_diff']:.4f}$")
plabel(ax_e, 'f', dx=-0.18, dy=1.06)

f4_base = f'{OUT}/Figure4_Phenome_Cognition_Survival_Clean'
fig.savefig(f4_base + '.pdf', dpi=300)
fig.savefig(f4_base + '.svg', dpi=300)
fig.savefig(f4_base + '.png', dpi=300)
plt.close(fig)
print(f'Saved final Figure 4: {f4_base}.png')
