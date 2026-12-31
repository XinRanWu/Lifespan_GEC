#!/usr/bin/env python3
"""
Fast Scoring-Only Script (~2 min on 64 cores):
Loads the already-trained & saved strictly held-out N=35,821 70,500-edge FC Brain-Age model
(fc_brainage_unified70k_pca500_heldout700.npz: r=0.6504, R2=42.29%, raw MAE=4.662 yr)
and scores ALL 500 Fig. 7 young + ALL 200 Fig. 8 older subjects!
"""
import os, sys, csv, glob, time, warnings
warnings.filterwarnings('ignore')
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
from scipy import stats
from scipy.signal import butter, filtfilt, detrend
import h5py
import multiprocessing as mp

BASE = os.path.expanduser('.')
UKB  = os.path.expanduser('./ukb_data')
SHARD_DIR = f'{BASE}/outputs/full_cohort_fbc376/inst2'
FIG7_DIR  = f'{BASE}/fig7_ablation'
FIG8_DIR  = f'{BASE}/fig8_intervention'
sys.path.insert(0, BASE)
import hopf

TR = 0.735
FILTER_LOW, FILTER_HIGH = 0.008, 0.09
SIGMA, A_PARAM = 0.001, -0.02
SEEDS = (101, 202)
IU376 = np.triu_indices(376, 1)

def extract_frequencies(ts):
    N, T = ts.shape
    fnq = 1.0 / (2.0 * TR)
    b, a = butter(2, [FILTER_LOW / fnq, FILTER_HIGH / fnq], btype='band')
    ts_f = filtfilt(b, a, detrend(ts, axis=1), axis=1)
    nf = T // 2
    freqs = np.arange(nf) / (T * TR)
    pw = np.abs(np.fft.fft(ts_f, axis=1)[:, :nf]) ** 2
    df_f = freqs[1] - freqs[0]
    grid = np.arange(nf)
    Ker = np.exp(-0.5 * ((grid[:, None] - grid[None, :]) / (0.01 / df_f)) ** 2)
    Ker /= Ker.sum(axis=1, keepdims=True)
    f_peak = freqs[np.argmax(pw @ Ker.T, axis=1)]
    if np.any(f_peak == 0):
        f_peak[f_peak == 0] = np.mean(f_peak[f_peak > 0])
    return np.ascontiguousarray(f_peak, dtype=np.float64)

def boost_budget_matched(gec, weight_mat, target_added_w):
    out = np.asarray(gec, dtype=np.float64).copy()
    weights = np.asarray(weight_mat, dtype=np.float64)
    eligible = (out < 0.0) & (weights > 0.0) & (out > -0.15)
    if target_added_w <= 0.0 or not np.any(eligible):
        return out, 0.0
    raw = weights[eligible] * np.abs(out[eligible])
    capacity = 0.15 + out[eligible]
    target = min(float(target_added_w), float(capacity.sum()))
    if target >= capacity.sum():
        delta = capacity
    else:
        low, high = 0.0, float(np.max(capacity / raw))
        for _ in range(60):
            mid = (low + high) / 2.0
            if np.minimum(mid * raw, capacity).sum() < target:
                low = mid
            else:
                high = mid
        delta = np.minimum(high * raw, capacity)
    out[eligible] -= delta
    return out, float(delta.sum())

W = {}
def init_worker(w_edge, b_eff, fig8_wmats):
    W['w_edge'] = w_edge
    W['b_eff'] = b_eff
    W['fig8_wmats'] = fig8_wmats

def score_fc(fc376):
    u = np.arctanh(np.clip(fc376[IU376].astype(np.float64), -0.9999, 0.9999))
    return float(np.dot(u, W['w_edge']) + W['b_eff'])

def eval_gec(gec_mat, freqs, T_len):
    gec_c = np.ascontiguousarray(gec_mat, dtype=np.float64)
    bas = []
    for seed in SEEDS:
        ts = np.asarray(hopf.simulate(gec_c, freqs, T_len, TR, SIGMA, A_PARAM, 1, seed), dtype=np.float64)
        fc = np.nan_to_num(np.corrcoef(ts), nan=0.0)
        np.fill_diagonal(fc, 0.0)
        bas.append(score_fc(fc))
    return float(np.mean(bas))

def worker_fig7(payload):
    eid, age, sex, gec, fc_emp, freqs, T_len = payload
    emp_ba = score_fc(fc_emp)
    base_ba = eval_gec(gec, freqs, T_len)

    gec_comp = gec.copy()
    neg_mask = gec_comp < 0.0
    removed_w = float(np.abs(gec_comp[neg_mask]).sum())
    gec_comp[neg_mask] = 0.0
    comp_ba = eval_gec(gec_comp, freqs, T_len)

    gec_coop = gec.copy()
    pos_mask = gec_coop > 0.0
    pos_tot = float(gec_coop[pos_mask].sum())
    frac = min(removed_w / max(pos_tot, 1e-12), 1.0)
    gec_coop[pos_mask] *= (1.0 - frac)
    coop_removed = float(pos_tot * frac)
    coop_ba = eval_gec(gec_coop, freqs, T_len)

    return [eid, age, sex, removed_w, coop_removed, emp_ba, base_ba, comp_ba, coop_ba,
            comp_ba - base_ba, coop_ba - base_ba, base_ba - emp_ba]

def worker_fig8(payload):
    eid, age, sex, gec, fc_emp, freqs, T_len = payload
    emp_ba = score_fc(fc_emp)
    base_ba = eval_gec(gec, freqs, T_len)
    w_neg_tot = float(np.abs(gec[gec < 0.0]).sum())
    target_075 = 0.075 * w_neg_tot

    res_ba = {}
    for sname, wmat in W['fig8_wmats'].items():
        gec_b, _ = boost_budget_matched(gec, wmat, target_075)
        res_ba[sname] = eval_gec(gec_b, freqs, T_len)

    return [eid, age, sex, emp_ba, base_ba, base_ba - emp_ba,
            res_ba['Global_Boost'], res_ba['Global_Boost'] - base_ba,
            res_ba['AssocHub'], res_ba['AssocHub'] - base_ba,
            res_ba['SensoryCtrl'], res_ba['SensoryCtrl'] - base_ba,
            res_ba['Lifestyle_28Blk'], res_ba['Lifestyle_28Blk'] - base_ba]

def main():
    t0 = time.time()
    m = np.load(f'{FIG7_DIR}/fc_brainage_unified70k_pca500_heldout700.npz')
    w_edge = m['w_edge'].astype(np.float64)
    b_eff  = float(m['b_eff'])
    bias_a = float(m['bias_a'])
    bias_b = float(m['bias_b'])
    print(f'Loaded saved unified 70k model: CV r={float(m["cv_r"]):.4f}, MAE={float(m["cv_mae_raw"]):.3f} yr (bias-corr {float(m["cv_mae_corr"]):.3f} yr)', flush=True)

    age_map, sex_map = {}, {}
    with open(f'{BASE}/production/qc_eids_inst2.csv') as f:
        for r in csv.DictReader(f):
            try:
                e = int(float(r['eid']))
                age_map[e] = float(r['AgeAttend_2_0'])
                sex_map[e] = float(r['Sex_0_0'])
            except Exception:
                pass

    fig7_set = {int(float(r['eid'])) for r in csv.DictReader(open(f'{FIG7_DIR}/ablation_young500_eids.csv'))}
    fig8_set = {int(float(r['eid'])) for r in csv.DictReader(open(f'{FIG8_DIR}/intervention_old200_eids.csv'))}

    # Build Fig 8 weight matrices (exact keys: tms_hub_mask, sens_ctrl_mask, W_life_blk28)
    meta8 = np.load(f'{FIG8_DIR}/fig8_intervention_meta.npz', allow_pickle=True)
    W_global = np.ones((376, 376), dtype=np.float64); np.fill_diagonal(W_global, 0.0)
    tms_hub = meta8['tms_hub_mask'].astype(bool)
    W_tms_hub = np.zeros((376, 376), dtype=np.float64)
    W_tms_hub[:360, :360] = np.logical_or(tms_hub[:, None], tms_hub[None, :]).astype(np.float64)
    np.fill_diagonal(W_tms_hub, 0.0)
    sens_ctrl = meta8['sens_ctrl_mask'].astype(bool)
    W_sens = np.zeros((376, 376), dtype=np.float64)
    W_sens[:360, :360] = np.logical_or(sens_ctrl[:, None], sens_ctrl[None, :]).astype(np.float64)
    np.fill_diagonal(W_sens, 0.0)
    W_life = np.zeros((376, 376), dtype=np.float64)
    blk28_path = f'{FIG8_DIR}/fig8_lifestyle_blk28_meta.npz'
    if os.path.exists(blk28_path):
        b28 = np.load(blk28_path, allow_pickle=True)
        W_life[:360, :360] = b28['W_life_blk28'][:360, :360].astype(np.float64)
    elif 'W_life_blk28' in meta8:
        W_life[:360, :360] = meta8['W_life_blk28'][:360, :360].astype(np.float64)
    else:
        lw = meta8['life_w'].astype(np.float64)
        W_life[:360, :360] = 0.5 * (lw[:, None] + lw[None, :])
    np.fill_diagonal(W_life, 0.0)
    fig8_wmats = {'Global_Boost': W_global, 'AssocHub': W_tms_hub, 'SensoryCtrl': W_sens, 'Lifestyle_28Blk': W_life}

    # Scan shards ONCE per shard (fast!) ONLY for the 700 target subjects
    shards = sorted(glob.glob(f'{SHARD_DIR}/shard_*_results.npz'))
    all_targets = list(fig7_set | fig8_set)
    fig7_cache, fig8_cache = {}, {}
    for sp in shards:
        with np.load(sp) as d:
            eids = d['eids'].astype(int)
            hits = np.flatnonzero(np.isin(eids, all_targets))
            if len(hits):
                gc_arr = d['GEC_competitive']
                fe_arr = d['FC_empirical']
                for i in hits:
                    eid = int(eids[i])
                    if eid in fig7_set:
                        fig7_cache[eid] = (gc_arr[i].astype(np.float64), fe_arr[i].astype(np.float64))
                    elif eid in fig8_set:
                        fig8_cache[eid] = (gc_arr[i].astype(np.float64), fe_arr[i].astype(np.float64))
        if len(fig7_cache) == len(fig7_set) and len(fig8_cache) == len(fig8_set):
            break
    print(f'Matched Fig7={len(fig7_cache)}, Fig8={len(fig8_cache)} ({time.time()-t0:.1f}s)', flush=True)

    p7, p8 = [], []
    with h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_glasser_ts_2_0.mat'), 'r') as f_ctx, \
         h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat'), 'r') as f_sub:
        ctx_map = {int(e): i for i, e in enumerate(np.asarray(f_ctx['fMRI_Glasser_eID_2_0'][()]).ravel().astype(np.int64))}
        ctx_refs = f_ctx['fMRI_Glasser_TS_2_0'][()].ravel()
        sub_eids = np.asarray(f_sub['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
        sub_irefs = f_sub['fMRI_Tian_Subcortex_ID'][()].ravel()
        sub_trefs = f_sub['fMRI_Tian_Subcortex_S1_TS'][()].ravel()

        def build_payloads(cache):
            pls = []
            for eid in sorted(cache.keys()):
                if eid not in ctx_map: continue
                tc = np.asarray(f_ctx[ctx_refs[ctx_map[eid]]][()], dtype=np.float64)
                if tc.shape[0] != 360 and tc.shape[1] == 360: tc = tc.T
                ts_s = None
                for p in np.where(sub_eids == eid)[0]:
                    s = ''.join(chr(int(c)) for c in f_sub[sub_irefs[p]][()].ravel())
                    if s.startswith(f'{eid}_') and s.endswith('_2_0'):
                        ts_s = np.asarray(f_sub[sub_trefs[p]][()], dtype=np.float64)
                        if ts_s.shape[0] != 16 and ts_s.shape[1] == 16: ts_s = ts_s.T
                        break
                if ts_s is None: continue
                ts = np.vstack([tc, ts_s])
                freqs = extract_frequencies(ts)
                gec, fc_emp = cache[eid]
                pls.append((eid, age_map[eid], sex_map.get(eid, np.nan), gec, fc_emp, freqs, int(ts.shape[1])))
            return pls

        p7 = build_payloads(fig7_cache)
        p8 = build_payloads(fig8_cache)
    print(f'Prepared Fig7={len(p7)}, Fig8={len(p8)} payloads ({time.time()-t0:.1f}s). Scoring on 64 cores...', flush=True)

    n_workers = min(64, os.cpu_count() or 32)
    with mp.Pool(n_workers, initializer=init_worker, initargs=(w_edge, b_eff, fig8_wmats)) as pool:
        rows7 = pool.map(worker_fig7, p7, chunksize=4)
        rows8 = pool.map(worker_fig8, p8, chunksize=2)

    rows7.sort(key=lambda r: r[0])
    out7 = f'{FIG7_DIR}/fig7_heldout_unified70k_brainage_500.csv'
    c7 = ['eid', 'age', 'sex', 'removed_w', 'coop_removed',
          'emp_ba', 'base_ba', 'comp_ba', 'coop_ba',
          'delta_comp', 'delta_coop', 'domain_shift', 'emp_bag_corr']
    with open(out7, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(c7)
        for r in rows7:
            w.writerow(r + [r[5] - (bias_a * r[1] + bias_b)])
    a7 = np.array(rows7, dtype=np.float64)
    dc7, dp7 = a7[:, 9], a7[:, 10]
    t7, p7_val = stats.ttest_rel(dc7, dp7)
    bag7 = a7[:, 5] - (bias_a * a7[:, 1] + bias_b)
    print('\n=== FIG 7 (N=500 YOUNG) UNIFIED 70k-EDGE HELD-OUT BRAIN-AGE ===', flush=True)
    print(f'  Raw Emp MAE = {np.mean(np.abs(a7[:,5]-a7[:,1])):.3f} yr | Bias-corr MAE = {np.mean(np.abs(bag7)):.3f} yr | DomainShift = {a7[:,11].mean():+.3f} yr')
    print(f'  Delta_Comp = {dc7.mean():+.3f} ± {dc7.std():.3f} yr | Delta_Coop = {dp7.mean():+.3f} ± {dp7.std():.3f} yr')
    print(f'  Paired Diff (Comp - Coop) = {(dc7-dp7).mean():+.3f} yr (t = {t7:.2f}, p = {p7_val:.3e})')

    rows8.sort(key=lambda r: r[0])
    out8 = f'{FIG8_DIR}/fig8_heldout_unified70k_brainage_200.csv'
    c8 = ['eid', 'age', 'sex', 'emp_ba', 'base_ba', 'domain_shift',
          'global075_ba', 'delta_global075',
          'assochub075_ba', 'delta_assochub075',
          'sensory075_ba', 'delta_sensory075',
          'life075_ba', 'delta_life075', 'emp_bag_corr']
    with open(out8, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(c8)
        for r in rows8:
            w.writerow(r + [r[3] - (bias_a * r[1] + bias_b)])
    a8 = np.array(rows8, dtype=np.float64)
    bag8 = a8[:, 3] - (bias_a * a8[:, 1] + bias_b)
    t8_hs, p8_hs = stats.ttest_rel(a8[:, 9], a8[:, 11])
    print('\n=== FIG 8 (N=200 OLDER, +7.5% DOSE) UNIFIED 70k-EDGE HELD-OUT BRAIN-AGE ===', flush=True)
    print(f'  Raw Emp MAE = {np.mean(np.abs(a8[:,3]-a8[:,1])):.3f} yr | Bias-corr MAE = {np.mean(np.abs(bag8)):.3f} yr | DomainShift = {a8[:,5].mean():+.3f} yr')
    for lbl, ci in [('Global +7.5%', 7), ('AssocHub +7.5%', 9), ('SensoryCtrl +7.5%', 11), ('Lifestyle 28-Blk +7.5%', 13)]:
        v = a8[:, ci]
        t1, p1 = stats.ttest_1samp(v, 0.0)
        print(f'  {lbl:24s}: Delta_BA = {v.mean():+.3f} ± {v.std():.3f} yr (t = {t1:.2f}, p = {p1:.3e})')
    print(f'  Paired Hub - Sensory = {(a8[:,9]-a8[:,11]).mean():+.3f} yr (t = {t8_hs:.2f}, p = {p8_hs:.3e})')
    print(f'  Saved {out7} & {out8} | Total elapsed: {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
