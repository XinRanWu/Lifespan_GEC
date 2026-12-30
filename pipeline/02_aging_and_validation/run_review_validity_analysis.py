#!/usr/bin/env python3
"""
Local Statistical Analysis for Supplementary Review (II) — Points 1 & 2 + Kinship Sensitivity:
  [Part A] Repeat-Cohort Incremental Prediction (N = 2,494) of Inst-3 Empirical Seg_All:
           Models A -> B1 (+FBC+FC) -> B2 (+lag-1 FC) -> B3 (+f_diff) -> C1 (+locked Cortex_Comp_W)
           -> C2 (+28 Comp blocks) + Sign-Specificity (+Coop -> +Comp) + Unrelated-Only (Kinship=0)
           + Cross-Site Transfer Sensitivity. All preprocessing & RidgeCV strictly in-fold!
  [Part B] Ground-Truth Recovery & Purely-Cooperative False-Negative Audit (N = 80 / 40 stratified):
           Exp 2a (PureCoop false-negative rate & artifactual age slope vs empirical),
           Exp 2b (KnownComp Precision/Recall/F1, block r, FewerEdges vs WeakerEdges separability),
           Exp 2c (Fixed coupling + Observation mismatch: LowSNR, HRF_Delay, ShortT, Combined).
  [Part C] Full-Cohort Unrelated-Only (Kinship_status == 0) Aging Slope Sensitivity Check.
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, pearsonr, spearmanr
import statsmodels.api as sm_api
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_absolute_error

STEP1 = '/path/to/Lifespan_GEC/full_cohort_data/step1_extracted'
DATA  = '/path/to/Lifespan_GEC/full_cohort_data'
TBL   = '/path/to/UKBiobank/table'
OUT   = '/path/to/Lifespan_GEC/full_cohort_data/review_revisions'
os.makedirs(OUT, exist_ok=True)

ALPHAS = np.logspace(-2, 5, 36)

def zcol(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

def eval_cv_models(df_sub, y_col, feature_sets, n_splits=5, seed=2026):
    """Strict in-fold median imputation, standardization, and RidgeCV across identical outer folds."""
    y = df_sub[y_col].to_numpy(float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(kf.split(df_sub))
    preds = {name: np.zeros(len(df_sub), dtype=float) for name in feature_sets}

    for tr, te in splits:
        y_tr = y[tr]
        for name, cols in feature_sets.items():
            X_tr_raw = df_sub.iloc[tr][cols].to_numpy(float)
            X_te_raw = df_sub.iloc[te][cols].to_numpy(float)
            med = np.nanmedian(X_tr_raw, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            X_tr = np.where(np.isfinite(X_tr_raw), X_tr_raw, med)
            X_te = np.where(np.isfinite(X_te_raw), X_te_raw, med)
            sc = StandardScaler().fit(X_tr)
            X_tr_s = sc.transform(X_tr)
            X_te_s = sc.transform(X_te)
            model = RidgeCV(alphas=ALPHAS).fit(X_tr_s, y_tr)
            preds[name][te] = model.predict(X_te_s)
    return y, preds

def paired_bootstrap_delta(y, pred_new, pred_ref, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    r2_new = r2_score(y, pred_new)
    r2_ref = r2_score(y, pred_ref)
    mae_new = mean_absolute_error(y, pred_new)
    mae_ref = mean_absolute_error(y, pred_ref)
    dr2_obs = r2_new - r2_ref
    dmae_obs = mae_new - mae_ref

    dr2_b = np.empty(n_boot)
    dmae_b = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]; pn = pred_new[idx]; pr = pred_ref[idx]
        sst = np.sum((yb - yb.mean())**2)
        if sst < 1e-12:
            dr2_b[b] = 0.0
        else:
            dr2_b[b] = (1.0 - np.sum((yb - pn)**2)/sst) - (1.0 - np.sum((yb - pr)**2)/sst)
        dmae_b[b] = np.mean(np.abs(yb - pn)) - np.mean(np.abs(yb - pr))
    p_dr2 = float(2 * min(np.mean(dr2_b <= 0), np.mean(dr2_b >= 0)))
    p_dmae = float(2 * min(np.mean(dmae_b >= 0), np.mean(dmae_b <= 0)))
    return {
        'r2_new': r2_new, 'r2_ref': r2_ref,
        'delta_r2': dr2_obs,
        'delta_r2_lo': float(np.percentile(dr2_b, 2.5)),
        'delta_r2_hi': float(np.percentile(dr2_b, 97.5)),
        'p_delta_r2': p_dr2,
        'mae_new': mae_new, 'mae_ref': mae_ref,
        'delta_mae': dmae_obs,
        'delta_mae_lo': float(np.percentile(dmae_b, 2.5)),
        'delta_mae_hi': float(np.percentile(dmae_b, 97.5)),
        'p_delta_mae': p_dmae,
    }

def run_part_a():
    print('=== [Part A] Repeat-Cohort Incremental Prediction (Inst-3 Emp_Seg_All) ===')
    lag_fp = f'{OUT}/repeat2494_lag1_freq_inst2.csv'
    if not os.path.exists(lag_fp):
        print(f'  [SKIP] Waiting for {lag_fp}')
        return

    df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv')
    df3 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst3.csv', usecols=['eid', 'Emp_Seg_All', 'Emp_Seg_Assoc'])
    cov2 = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
    att  = pd.read_csv(f'{TBL}/UKB_AttendDate.csv', usecols=['eid', 'AttendDate_2_0', 'AttendDate_3_0'])
    kin  = pd.read_csv(f'{TBL}/UKB_Kinship.csv')
    lag  = pd.read_csv(lag_fp)

    m = (df2.merge(df3, on='eid', suffixes=('', '_inst3'))
            .merge(cov2[['eid','AgeAttend_2_0','Sex_0_0','Centre_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','t1_vol_eTIV_2_0','BMI']], on='eid')
            .merge(att, on='eid', how='left')
            .merge(kin, on='eid', how='left')
            .merge(lag, on='eid', how='inner'))
    d2 = pd.to_datetime(m['AttendDate_2_0'], errors='coerce')
    d3 = pd.to_datetime(m['AttendDate_3_0'], errors='coerce')
    m['dt_yr'] = (d3 - d2).dt.days / 365.25
    m = m[(m['dt_yr'] >= 0.5) & (m['dt_yr'] <= 10.0) & m['Emp_Seg_All_inst3'].notna() & m['Emp_Seg_All'].notna()].copy().reset_index(drop=True)

    # Site dummies
    site_d = pd.get_dummies(m['Centre_2_0'].fillna(-1).astype(int), prefix='site', drop_first=True).astype(float)
    for c in site_d.columns:
        m[c] = site_d[c].values
    site_cols = list(site_d.columns)

    # Exact locked feature blocks (28 cortical Yeo-7 blocks)
    NETS = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN']
    blk28_names = [f'{NETS[i]}_{NETS[j]}' for i in range(7) for j in range(i, 7)]
    fbc_cols = ['sc_nnz', 'sc_mean', 'sc_max', 'Emp_FBC_Cortex_Mean'] + [f'blk_{b}_fbc' for b in blk28_names]
    fc_cols  = ['global_fc_emp', 'Emp_FC_Pos_Mean', 'Emp_FC_Neg_Mean', 'Emp_Seg_Assoc', 'meta_emp'] + [f'blk_{b}_fc' for b in blk28_names]
    lag1_cols = ['lag1_ctx_mean', 'lag1_ctx_abs_mean', 'lag1_ctx_asym_abs_mean', 'lag1_seg_all', 'lag1_seg_assoc'] + \
                [f'blk_{b}_lag1_sym' for b in blk28_names] + [f'blk_{b}_lag1_asym' for b in blk28_names]
    freq_cols = ['f_ctx_mean', 'f_ctx_sd'] + [f'f_net_{nm}' for nm in NETS]
    gec_coop_cols = ['CoopModel_W', 'Coop_Control_W']
    gec_comp_locked = ['Cortex_Comp_W']
    gec_comp_core5  = ['Cortex_Comp_W', 'Comp_Coop_Balance', 'Inter_vs_Intra_Comp', 'Comp_Asymmetry', 'blk_FPN_DMN_comp_w']
    gec_comp_blk28  = ['Cortex_Comp_W'] + [f'blk_{b}_comp_w' for b in blk28_names]
    gec_coop_blk28  = ['CoopModel_W', 'Coop_Control_W'] + [f'blk_{b}_coop_w' for b in blk28_names]

    base_A = ['Emp_Seg_All', 'AgeAttend_2_0', 'Sex_0_0', 'dt_yr', 'fmri_all_mean_2_0', 'fmri_tSNR_clean_2_0',
              'dmri_outlier_corr_2_0', 't1_vol_eTIV_2_0', 'BMI'] + site_cols

    feature_sets = {
        'A_Base':                base_A,
        'B1_FBC_FC':             base_A + fbc_cols + fc_cols,
        'B2_FBC_FC_Lag1':        base_A + fbc_cols + fc_cols + lag1_cols,
        'B3_FBC_FC_Lag1_Freq':   base_A + fbc_cols + fc_cols + lag1_cols + freq_cols,
        'C1_B2_plus_CompLocked': base_A + fbc_cols + fc_cols + lag1_cols + gec_comp_locked,
        'C1b_B2_plus_CompCore5': base_A + fbc_cols + fc_cols + lag1_cols + gec_comp_core5,
        'C2_B2_plus_CompBlk28':  base_A + fbc_cols + fc_cols + lag1_cols + gec_comp_blk28,
        'S1_B2_plus_CoopScalar': base_A + fbc_cols + fc_cols + lag1_cols + gec_coop_cols,
        'S2_S1_plus_CompLocked': base_A + fbc_cols + fc_cols + lag1_cols + gec_coop_cols + gec_comp_locked,
        'S3_B2_plus_CoopBlk28':  base_A + fbc_cols + fc_cols + lag1_cols + gec_coop_blk28,
        'S4_S3_plus_CompBlk28':  base_A + fbc_cols + fc_cols + lag1_cols + gec_coop_blk28 + gec_comp_blk28,
    }

    comparisons = [
        ('B1_FBC_FC',             'A_Base',                'B1 vs A (add FBC + static FC)'),
        ('B2_FBC_FC_Lag1',        'B1_FBC_FC',             'B2 vs B1 (add lag-1 FC)'),
        ('B2_FBC_FC_Lag1',        'A_Base',                'B2 vs A (all observables)'),
        ('B3_FBC_FC_Lag1_Freq',   'B2_FBC_FC_Lag1',        'B3 vs B2 (add f_diff)'),
        ('C1_B2_plus_CompLocked', 'B2_FBC_FC_Lag1',        'C1 vs B2 (add locked Cortex_Comp_W)'),
        ('C1b_B2_plus_CompCore5', 'B2_FBC_FC_Lag1',        'C1b vs B2 (add 5 core Comp metrics)'),
        ('C2_B2_plus_CompBlk28',  'B2_FBC_FC_Lag1',        'C2 vs B2 (add 28 Comp blocks, exploratory)'),
        ('S1_B2_plus_CoopScalar', 'B2_FBC_FC_Lag1',        'S1 vs B2 (add Coop scalar)'),
        ('S2_S1_plus_CompLocked', 'S1_B2_plus_CompScalar' if False else 'S1_B2_plus_CoopScalar', 'S2 vs S1 (sign specificity: +Comp over +Coop scalar)'),
        ('S4_S3_plus_CompBlk28',  'S3_B2_plus_CoopBlk28',  'S4 vs S3 (sign specificity: +28 Comp over +28 Coop)'),
    ]

    summary_rows = []
    for cohort_tag, sub_df in [('Full_Repeat', m), ('Unrelated_Kinship0', m[m['Kinship_status'] == 0].copy().reset_index(drop=True))]:
        y, preds = eval_cv_models(sub_df, 'Emp_Seg_All_inst3', feature_sets, n_splits=5, seed=2026)
        print(f'\n  --- {cohort_tag} (N = {len(sub_df)}) ---')
        for mname in feature_sets:
            r2 = r2_score(y, preds[mname])
            mae = mean_absolute_error(y, preds[mname])
            print(f'    {mname:24s}: R2 = {r2:.5f}, MAE = {mae:.5f}')
        for m_new, m_ref, desc in comparisons:
            res = paired_bootstrap_delta(y, preds[m_new], preds[m_ref], n_boot=2000, seed=42)
            res.update({'cohort': cohort_tag, 'N': len(sub_df), 'model_new': m_new, 'model_ref': m_ref, 'comparison': desc})
            summary_rows.append(res)
            print(f"    Δ [{desc}]: ΔR2 = {res['delta_r2']:+.5f} [{res['delta_r2_lo']:+.5f}, {res['delta_r2_hi']:+.5f}] (p={res['p_delta_r2']:.4f}) | ΔMAE = {res['delta_mae']:+.5f}")

    # Cross-site transfer sensitivity (Train on Cheadle 11025 -> Test on Newcastle 11026 + Reading 11027, and vice versa)
    # Remove site dummies for cross-site transfer
    base_A_nosite = [c for c in base_A if c not in site_cols]
    fs_xs = {k: [c for c in v if c not in site_cols] for k, v in feature_sets.items()}
    s_main = (m['Centre_2_0'] == 11025)
    for split_tag, tr_mask, te_mask in [('CrossSite_11025_to_Other', s_main, ~s_main), ('CrossSite_Other_to_11025', ~s_main, s_main)]:
        y_tr = m.loc[tr_mask, 'Emp_Seg_All_inst3'].to_numpy(float)
        y_te = m.loc[te_mask, 'Emp_Seg_All_inst3'].to_numpy(float)
        preds_xs = {}
        for name, cols in fs_xs.items():
            X_tr_raw = m.loc[tr_mask, cols].to_numpy(float)
            X_te_raw = m.loc[te_mask, cols].to_numpy(float)
            med = np.nanmedian(X_tr_raw, axis=0); med = np.where(np.isfinite(med), med, 0.0)
            X_tr = np.where(np.isfinite(X_tr_raw), X_tr_raw, med)
            X_te = np.where(np.isfinite(X_te_raw), X_te_raw, med)
            sc = StandardScaler().fit(X_tr)
            preds_xs[name] = RidgeCV(alphas=ALPHAS).fit(sc.transform(X_tr), y_tr).predict(sc.transform(X_te))
        for m_new, m_ref, desc in comparisons:
            res = paired_bootstrap_delta(y_te, preds_xs[m_new], preds_xs[m_ref], n_boot=2000, seed=42)
            res.update({'cohort': split_tag, 'N': int(te_mask.sum()), 'model_new': m_new, 'model_ref': m_ref, 'comparison': desc})
            summary_rows.append(res)

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(f'{OUT}/Rev6_Repeat2494_Incremental_Prediction.csv', index=False)
    print(f'\n  Saved {OUT}/Rev6_Repeat2494_Incremental_Prediction.csv ({len(out_df)} rows)')

def run_part_b():
    print('\n=== [Part B] Ground-Truth Recovery & PureCoop False-Negative Audit ===')
    gt_fp = f'{OUT}/ground_truth_recovery_results.csv'
    if not os.path.exists(gt_fp):
        print(f'  [SKIP] Waiting for {gt_fp}')
        return

    gt = pd.read_csv(gt_fp)
    s80 = pd.read_csv(f'{OUT}/stratified_80_eids.csv')
    gt = gt.merge(s80[['eid','AgeAttend_2_0','Sex_0_0','Centre_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','t1_vol_eTIV_2_0','BMI','sc_nnz','Cortex_Comp_W','blk_FPN_DMN_comp_w']], on='eid', how='left')

    # 1. Summary table by (exp, cond) across all 3 thresholds
    agg_rows = []
    for (exp, cond), g in gt.groupby(['exp', 'cond'], sort=False):
        r = {'exp': exp, 'cond': cond, 'N': len(g), 'r_fit_mean': g['r_fit'].mean(), 'converged_pct': 100*g['converged'].mean(),
             'true_ctx_w': g['true_cortex_comp_w'].mean(), 'true_fd_w': g['true_fpn_dmn_comp_w'].mean(),
             'node_spearman_med': g['node_comp_spearman'].median(), 'node_spearman_mean': g['node_comp_spearman'].mean()}
        for tag in ['t0', 't0002', 't0005']:
            r[f'ctx_w_{tag}_mean'] = g[f'cortex_comp_w_{tag}'].mean()
            r[f'ctx_w_{tag}_sd']   = g[f'cortex_comp_w_{tag}'].std()
            r[f'fd_w_{tag}_mean']  = g[f'fpn_dmn_comp_w_{tag}'].mean()
            r[f'fn_rate_{tag}_mean'] = g[f'fn_rate_sc_{tag}'].mean()
            r[f'cond_w_{tag}_mean'] = g[f'est_cond_abs_w_{tag}'].mean()
            r[f'prec_{tag}_mean']  = g[f'neg_prec_{tag}'].mean()
            r[f'rec_{tag}_mean']   = g[f'neg_rec_{tag}'].mean()
            r[f'f1_{tag}_mean']    = g[f'neg_f1_{tag}'].mean()
        # Empirical benchmark on exact same subjects
        r['emp_ctx_w_mean'] = g['Cortex_Comp_W'].mean()
        r['emp_fd_w_mean']  = g['blk_FPN_DMN_comp_w'].mean()
        r['ctx_ratio_to_emp_t0002'] = r['ctx_w_t0002_mean'] / max(r['emp_ctx_w_mean'], 1e-12)
        agg_rows.append(r)
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(f'{OUT}/Rev7_GroundTruth_Recovery_Summary.csv', index=False)
    print(agg_df[['exp','cond','N','r_fit_mean','ctx_w_t0002_mean','emp_ctx_w_mean','ctx_ratio_to_emp_t0002','fn_rate_t0002_mean','prec_t0002_mean','rec_t0002_mean','node_spearman_med']].to_string(index=False))

    # 2. Artifactual Age-Slope Test on Exp 2a (PureCoop) vs Empirical Age Slope on EXACT same 80 subjects!
    slope_rows = []
    s80_clean = s80.dropna(subset=['AgeAttend_2_0','Sex_0_0','Centre_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0','t1_vol_eTIV_2_0','BMI']).copy()
    def fit_age_slope(df_in, y_col):
        site_d = pd.get_dummies(df_in['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
        X = pd.DataFrame({
            'const': 1.0,
            'age_dec': (df_in['AgeAttend_2_0'].values - 64.0) / 10.0,
            'sex': df_in['Sex_0_0'].values,
            'motion': zcol(df_in['fmri_all_mean_2_0']),
            'tsnr': zcol(df_in['fmri_tSNR_clean_2_0']),
            'tiv': zcol(df_in['t1_vol_eTIV_2_0']),
            'bmi': zcol(df_in['BMI'].fillna(df_in['BMI'].median())),
        }, index=df_in.index)
        X = pd.concat([X, site_d], axis=1)
        y = df_in[y_col].to_numpy(float)
        mod = sm_api.OLS(y, X).fit()
        return float(mod.params['age_dec']), float(mod.bse['age_dec']), float(mod.pvalues['age_dec']), float(pearsonr(df_in['AgeAttend_2_0'], y)[0])

    # Empirical slopes on same 80 subjects
    emp_ctx_b, emp_ctx_se, emp_ctx_p, emp_ctx_r = fit_age_slope(s80_clean, 'Cortex_Comp_W')
    emp_fd_b,  emp_fd_se,  emp_fd_p,  emp_fd_r  = fit_age_slope(s80_clean, 'blk_FPN_DMN_comp_w')
    slope_rows.append({'source': 'Empirical_Same80', 'metric': 'Cortex_Comp_W', 'thr': 't0002', 'beta_per_dec': emp_ctx_b, 'se': emp_ctx_se, 'p': emp_ctx_p, 'r_age': emp_ctx_r, 'pct_of_emp_slope': 100.0})
    slope_rows.append({'source': 'Empirical_Same80', 'metric': 'FPN_DMN_Comp_W', 'thr': 't0002', 'beta_per_dec': emp_fd_b, 'se': emp_fd_se, 'p': emp_fd_p, 'r_age': emp_fd_r, 'pct_of_emp_slope': 100.0})

    for cond in ['PureCoop_Clean_S1', 'PureCoop_Clean_S2', 'PureCoop_ObsSNR4']:
        sub = gt[(gt['exp'] == 'Exp2a_PureCoop') & (gt['cond'] == cond)].dropna(subset=['AgeAttend_2_0','fmri_tSNR_clean_2_0']).copy()
        if len(sub) < 10:
            continue
        for tag in ['t0', 't0002', 't0005']:
            bc, sec, pc, rc = fit_age_slope(sub, f'cortex_comp_w_{tag}')
            bf, sef, pf, rf = fit_age_slope(sub, f'fpn_dmn_comp_w_{tag}')
            slope_rows.append({'source': cond, 'metric': 'Cortex_Comp_W', 'thr': tag, 'beta_per_dec': bc, 'se': sec, 'p': pc, 'r_age': rc, 'pct_of_emp_slope': 100.0 * bc / emp_ctx_b})
            slope_rows.append({'source': cond, 'metric': 'FPN_DMN_Comp_W', 'thr': tag, 'beta_per_dec': bf, 'se': sef, 'p': pf, 'r_age': rf, 'pct_of_emp_slope': 100.0 * bf / emp_fd_b})
    slope_df = pd.DataFrame(slope_rows)
    slope_df.to_csv(f'{OUT}/Rev7_PureCoop_Artifactual_AgeSlopes.csv', index=False)
    print('\n  --- PureCoop Artifactual Age Slope vs Empirical (Exact Same 80 Subjects) ---')
    print(slope_df[slope_df['thr'] == 't0002'].to_string(index=False))

    # 3. Exp 2b Separability (FewerEdges vs WeakerEdges) & Exp 2c Observation Mismatch Deltas
    sub40_base = gt[gt['cond'] == 'Baseline_GT'].set_index('eid')
    delta_rows = []
    for cond in ['FewerEdges_30pct', 'WeakerEdges_30pct', 'Obs_LowSNR', 'Obs_HRF_Delay', 'Obs_ShortT_340', 'Obs_Combined']:
        sub = gt[gt['cond'] == cond].set_index('eid')
        common = sub40_base.index.intersection(sub.index)
        b = sub40_base.loc[common]; s = sub.loc[common]
        for col, label in [('cortex_comp_w_t0002', 'Cortex_Comp_W'), ('fpn_dmn_comp_w_t0002', 'FPN_DMN_Comp_W'),
                           ('fn_rate_sc_t0002', 'p_neg_given_SC'), ('est_cond_abs_w_t0002', 'cond_abs_W')]:
            pct_chg = 100.0 * (s[col].values - b[col].values) / np.maximum(b[col].values, 1e-12)
            t_stat, p_val = ttest_rel(s[col].values, b[col].values)
            delta_rows.append({
                'cond': cond, 'metric': label, 'N': len(common),
                'base_mean': b[col].mean(), 'cond_mean': s[col].mean(),
                'pct_change_mean': float(np.mean(pct_chg)), 'pct_change_sd': float(np.std(pct_chg)),
                't_paired': float(t_stat), 'p_paired': float(p_val),
                'node_spearman_med': float(s['node_comp_spearman'].median()),
            })
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(f'{OUT}/Rev7_KnownComp_ObsMismatch_Deltas.csv', index=False)
    print('\n  --- Exp 2b/2c Paired Shifts vs Baseline_GT (N = 40) ---')
    print(delta_df[['cond','metric','pct_change_mean','pct_change_sd','p_paired','node_spearman_med']].to_string(index=False))

def run_part_c():
    print('\n=== [Part C] Full-Cohort Unrelated-Only (Kinship_status == 0) Aging Slope Sensitivity ===')
    df2 = pd.read_csv(f'{STEP1}/ukb_gec_features_inst2.csv', usecols=['eid','Cortex_Comp_W','Comp_Asymmetry','Comp_Coop_Balance','Inter_vs_Intra_Comp','Coop_Control_W','CoopModel_W','blk_FPN_DMN_comp_w'])
    cov2 = pd.read_csv(f'{DATA}/ukb_master_covariates_inst2.csv')
    kin  = pd.read_csv(f'{TBL}/UKB_Kinship.csv')
    df = df2.merge(cov2[['eid','AgeAttend_2_0','Sex_0_0','Centre_2_0','fmri_all_mean_2_0','fmri_tSNR_clean_2_0','dmri_outlier_corr_2_0','t1_vol_eTIV_2_0','BMI']], on='eid').merge(kin, on='eid', how='left')
    for c in ['BMI', 't1_vol_eTIV_2_0']:
        df[c] = df[c].fillna(df[c].median())

    rows = []
    for subset_name, sub in [('Full_Inst2', df), ('Unrelated_Kinship0', df[df['Kinship_status'] == 0].copy())]:
        site_d = pd.get_dummies(sub['Centre_2_0'].astype(int), prefix='site', drop_first=True).astype(float)
        X = pd.DataFrame({
            'const': 1.0,
            'age_dec': (sub['AgeAttend_2_0'].values - 64.0) / 10.0,
            'sex': sub['Sex_0_0'].values,
            'motion': zcol(sub['fmri_all_mean_2_0']),
            'tsnr': zcol(sub['fmri_tSNR_clean_2_0']),
            'dmri_qc': zcol(sub['dmri_outlier_corr_2_0']),
            'tiv': zcol(sub['t1_vol_eTIV_2_0']),
            'bmi': zcol(sub['BMI']),
        }, index=sub.index)
        X = pd.concat([X, site_d], axis=1)
        for mcol in ['Cortex_Comp_W', 'blk_FPN_DMN_comp_w', 'Comp_Coop_Balance', 'Inter_vs_Intra_Comp', 'Comp_Asymmetry', 'Coop_Control_W', 'CoopModel_W']:
            yz = zcol(sub[mcol])
            mod = sm_api.OLS(yz, X).fit()
            rows.append({'subset': subset_name, 'N': len(sub), 'metric': mcol,
                         'beta_SD_per_dec': float(mod.params['age_dec']), 'se': float(mod.bse['age_dec']), 'p': float(mod.pvalues['age_dec'])})
    kdf = pd.DataFrame(rows)
    kdf.to_csv(f'{OUT}/Rev8_Kinship_Unrelated_Sensitivity.csv', index=False)
    piv = kdf.pivot(index='metric', columns='subset', values='beta_SD_per_dec')
    piv['diff'] = piv['Unrelated_Kinship0'] - piv['Full_Inst2']
    print(piv.round(4).to_string())

if __name__ == '__main__':
    run_part_a()
    run_part_b()
    run_part_c()
