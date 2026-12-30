#!/usr/bin/env python3
"""Recalculate paired-visit changes and audit Fig 8 saved achieved budgets."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from scipy.stats import t as t_dist

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'full_cohort_data'
TABLE = Path('/path/to/UKBiobank/table')
OUT = DATA / 'review_revisions'

TRAITS = [
    'Cortex_Comp_W', 'blk_FPN_DMN_comp_w', 'Comp_Coop_Balance',
    'Inter_vs_Intra_Comp', 'Comp_Asymmetry', 'blk_DAN_DMN_comp_w',
    'Coop_Control_W', 'CoopModel_W',
]


def read_features(instance):
    path = DATA / 'step1_extracted' / f'ukb_gec_features_inst{instance}.csv'
    return pd.read_csv(path, usecols=['eid', 'r_comp', 'sc_max'] + TRAITS)


def check_ids(df, label):
    if df['eid'].isna().any() or df['eid'].duplicated().any():
        raise ValueError(f'{label} contains missing or duplicate IDs')


def longitudinal():
    a, b = read_features(2), read_features(3)
    cov = pd.read_csv(DATA / 'ukb_master_covariates_inst2.csv', usecols=[
        'eid', 'AgeAttend_2_0', 'Sex_0_0', 'Centre_2_0',
        'fmri_all_mean_2_0', 'fmri_all_mean_3_0',
        'fmri_tSNR_clean_2_0', 'fmri_tSNR_clean_3_0',
    ])
    dates = pd.read_csv(TABLE / 'UKB_AttendDate.csv', usecols=['eid', 'AttendDate_2_0', 'AttendDate_3_0'])
    centres = pd.read_csv(TABLE / 'UKB_Basic.csv', sep=';', usecols=['eid', 'Centre_3_0'])
    gene_pc = pd.read_csv(TABLE / 'UKB_GenePC.csv', usecols=['userId', 'Centre_2_0']).rename(
        columns={'userId': 'eid', 'Centre_2_0': 'gene_pc_centre_2'})
    for name, frame in [('instance2', a), ('instance3', b), ('covariates', cov), ('dates', dates), ('centres', centres), ('gene_pc', gene_pc)]:
        check_ids(frame, name)
    base_sd = a[TRAITS].std(ddof=1)
    df = a.merge(b, on='eid', suffixes=('_2', '_3'), validate='one_to_one')
    for other in [cov, dates, centres, gene_pc]:
        df = df.merge(other, on='eid', how='left', validate='one_to_one')
    if df[['Centre_2_0', 'gene_pc_centre_2']].isna().any().any() or not df['Centre_2_0'].eq(df['gene_pc_centre_2']).all():
        raise ValueError('Baseline centre differs from UKB_GenePC')
    dt = (pd.to_datetime(df['AttendDate_3_0'], errors='coerce') -
          pd.to_datetime(df['AttendDate_2_0'], errors='coerce')).dt.days / 365.25
    df['dt'] = dt
    df = df[df['dt'].between(.5, 10)].copy()
    print('Exact-date paired participants:', len(df), 'mean years:', df.dt.mean())
    for col, col2, col3 in [('motion', 'fmri_all_mean_2_0', 'fmri_all_mean_3_0'),
                            ('tsnr', 'fmri_tSNR_clean_2_0', 'fmri_tSNR_clean_3_0'),
                            ('fit', 'r_comp_2', 'r_comp_3'), ('scmax', 'sc_max_2', 'sc_max_3')]:
        df[col] = (df[col3] - df[col2]) / df.dt
    known = df[['Centre_2_0', 'Centre_3_0']].notna().all(axis=1)
    print('Centre: known', known.sum(), 'changed', (df.loc[known, 'Centre_2_0'] != df.loc[known, 'Centre_3_0']).sum(), 'unknown', (~known).sum())

    metrics = TRAITS + ['Comp_minus_Coop']
    rows = []
    for trait in metrics:
        if trait == 'Comp_minus_Coop':
            delta = ((df['Cortex_Comp_W_3'] - df['Cortex_Comp_W_2']) / base_sd['Cortex_Comp_W'] -
                     (df['Coop_Control_W_3'] - df['Coop_Control_W_2']) / base_sd['Coop_Control_W'])
        else:
            delta = (df[f'{trait}_3'] - df[f'{trait}_2']) / base_sd[trait]
        y = delta / df.dt * 10
        for model, added in [('unadjusted', []), ('quality_zero', ['motion', 'tsnr']),
                             ('quality_plus_fit_zero', ['motion', 'tsnr', 'fit']),
                             ('quality_plus_sc_zero', ['motion', 'tsnr', 'scmax']),
                             ('quality_plus_fit_sc_zero', ['motion', 'tsnr', 'fit', 'scmax'])]:
            cols = ['AgeAttend_2_0', 'Sex_0_0', 'Centre_2_0', 'dt'] + added if added else []
            ok = np.isfinite(y)
            if cols:
                ok &= df[cols].notna().all(axis=1)
            sub = df.loc[ok]
            if added:
                X = sub[['AgeAttend_2_0', 'Sex_0_0', 'dt']].copy()
                X = X - X.mean()
                site = pd.get_dummies(sub.Centre_2_0, prefix='site', drop_first=True, dtype=float)
                site = site - site.mean()
                X = pd.concat([X, site, sub[added]], axis=1)
                X.insert(0, 'intercept', 1.0)
            else:
                X = pd.DataFrame({'intercept': np.ones(len(sub))}, index=sub.index)
            if np.linalg.matrix_rank(X.to_numpy()) != X.shape[1]:
                raise ValueError(f'Rank deficient design for {trait} / {model}')
            fit = sm.OLS(y.loc[ok], X).fit(cov_type='HC3')
            b, se = float(fit.params.iloc[0]), float(fit.bse.iloc[0])
            rows.append(dict(trait=trait, model=model, n=int(ok.sum()), beta=b, se=se,
                             ci_low=b-1.96*se, ci_high=b+1.96*se,
                             p=float(fit.pvalues.iloc[0])))
    res = pd.DataFrame(rows)
    res['q_8_traits'] = np.nan
    for model in res.model.unique():
        mask = (res.model == model) & res.trait.isin(TRAITS)
        res.loc[mask, 'q_8_traits'] = multipletests(res.loc[mask, 'p'], method='fdr_bh')[1]
    res.to_csv(OUT / 'Rev11_Longitudinal_ExactDate_Models.csv', index=False)
    print(res[res.trait.isin(['Cortex_Comp_W', 'Coop_Control_W', 'blk_FPN_DMN_comp_w', 'blk_DAN_DMN_comp_w', 'Comp_minus_Coop'])].round(5).to_string(index=False))


def fig8():
    path = DATA / 'fig8_outputs' / 'fig8_intervention200_results.csv'
    d = pd.read_csv(path)
    expected = pd.read_csv(DATA / 'fig8_outputs' / 'intervention_old200_eids.csv')
    if d.duplicated(['eid', 'strategy', 'dose']).any():
        raise ValueError('Duplicate Fig 8 intervention rows')
    assert set(d.eid) == set(expected.eid)
    assert d.groupby(['strategy', 'dose']).eid.nunique().eq(200).all()
    # A target is dose * unthresholded W-; it was not saved in the result file.
    # Global_Boost is an observed reference, not a reconstructed target.
    ref = d[d.strategy.eq('Global_Boost')][['eid', 'dose', 'added_w']].rename(columns={'added_w': 'global_added'})
    d = d.merge(ref, on=['eid', 'dose'], validate='many_to_one')
    d['diff_from_global'] = d.added_w - d.global_added
    d['relative_to_global'] = np.where(d.global_added > 0, d.added_w / d.global_added, np.nan)
    d['within_1pct_global'] = np.where(d.global_added > 0, np.abs(d.diff_from_global) <= .01*d.global_added, np.nan)
    g = d.groupby(['strategy', 'dose'], as_index=False).agg(
        n=('eid', 'size'), added_mean=('added_w', 'mean'), global_mean=('global_added', 'mean'),
        relative_mean=('relative_to_global', 'mean'), relative_min=('relative_to_global', 'min'),
        n_within_1pct=('within_1pct_global', 'sum'), max_abs_gap=('diff_from_global', lambda x: np.max(np.abs(x))))
    g.to_csv(OUT / 'Rev11_Fig8_Achieved_Weight_Audit.csv', index=False)
    print(g[g.dose.isin([.075, .30])].round(4).to_string(index=False))

    # For each participant and nominal dose, compare strategies at the minimum
    # achieved budget across all six. Linear interpolation uses saved doses.
    comparisons = [('TMS_AssocHub', 'TMS_SensoryCtrl'), ('PET_a4b2', 'PET_SpinNull')]
    outcomes = ['Seg_All', 'Seg_Assoc', 'Metastability', 'FC_Emp_Corr']
    records = []
    for dose in sorted(d.dose.unique()):
        if dose == 0:
            continue
        sub = d[d.dose.eq(dose)]
        common = sub.groupby('eid')['added_w'].min()
        for target, control in comparisons:
            for outcome in outcomes:
                paired = []
                for eid, budget in common.items():
                    values = []
                    for strategy in [target, control]:
                        curve = d[(d.eid == eid) & (d.strategy == strategy)].sort_values('added_w')
                        x = curve.added_w.to_numpy()
                        if budget <= 0 or budget < x[0] or budget > x[-1] or np.any(np.diff(x) <= 0):
                            raise ValueError(f'Non-interpolable Fig 8 curve for {eid}, {strategy}')
                        values.append(float(np.interp(budget, x, curve[outcome].to_numpy())))
                    paired.append(values)
                paired = np.asarray(paired)
                difference = paired[:, 0] - paired[:, 1]
                mean = float(difference.mean())
                se = float(difference.std(ddof=1) / np.sqrt(len(difference)))
                critical = float(t_dist.ppf(.975, len(difference)-1))
                p = float(2*t_dist.sf(abs(mean/se), len(difference)-1)) if se else np.nan
                records.append(dict(dose=dose, target=target, control=control, outcome=outcome,
                                    n=len(difference), common_budget_mean=common.mean(),
                                    target_mean=paired[:, 0].mean(), control_mean=paired[:, 1].mean(),
                                    difference=mean, ci_low=mean-critical*se, ci_high=mean+critical*se, p=p))
    result = pd.DataFrame(records)
    result['q_all_32'] = multipletests(result.p, method='fdr_bh')[1]
    result.to_csv(OUT / 'Rev11_Fig8_CommonAchievedBudget_Interpolated.csv', index=False)
    print(result[(result.outcome == 'Seg_Assoc') & (result.dose == .075)].round(5).to_string(index=False))


if __name__ == '__main__':
    longitudinal()
    fig8()
