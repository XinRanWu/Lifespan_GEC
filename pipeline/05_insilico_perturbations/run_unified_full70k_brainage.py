#!/usr/bin/env python3
"""
Unified Strictly Held-Out Full-Connectome (70,500 Fisher-z edges) FC Brain Age
(Randomized PCA-500 + RidgeCV, pure NumPy/SciPy — zero pandas/sklearn dependency!)
for BOTH Figure 7 (N=500 young) and Figure 8 (N=200 older):
  1. Loads all 36,521 empirical 376x376 FC upper-triangular vectors (70,500 edges, Fisher-z)
     from production shard_*.npz files.
  2. Strictly excludes ALL 500 Fig. 7 young subjects AND ALL 200 Fig. 8 older subjects
     -> N = 35,821 strictly held-out training set (zero leakage for both Fig. 7 and Fig. 8!).
  3. Runs strict in-fold 5-fold CV (StandardScaler -> Randomized PCA k=500 -> RidgeCV via exact
     GCV over 25 alphas in [1, 1e6]) to report unbiased empirical UKB FC Brain Age accuracy
     (r, R^2, raw MAE, and Smith/Cole out-of-fold age-bias-corrected MAE).
  4. Refits on all N = 35,821 held-out subjects, folds the linear pipeline into exact
     (w_edge [70,500], b_eff), and saves fc_brainage_unified70k_pca500_heldout700.npz.
  5. Evaluates ALL N = 500 Fig. 7 younger subjects (Baseline, 100% Global Comp Abl,
     Weight-Matched Global Coop Abl) -> fig7_heldout_unified70k_brainage_500.csv.
  6. Evaluates ALL N = 200 Fig. 8 older subjects (Baseline, +7.5% Global Boost,
     +7.5% AssocHub, +7.5% SensoryCtrl, +7.5% Lifestyle 28-Blk via budget_v2)
     -> fig8_heldout_unified70k_brainage_200.csv.
"""
import os, sys, csv, glob, time, warnings
warnings.filterwarnings('ignore')
os.environ['OMP_NUM_THREADS'] = '32'
os.environ['OPENBLAS_NUM_THREADS'] = '32'
os.environ['MKL_NUM_THREADS'] = '32'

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
N_PCS = 500
ALPHAS = np.logspace(0, 6, 25)
IU376 = np.triu_indices(376, 1)
N_EDGES = len(IU376[0])  # 70,500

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

def randomized_pca_ridge(X_tr, y_tr, X_te=None, n_pcs=N_PCS, seed=42):
    """Exact StandardScaler -> Randomized PCA (Halko-Martinsson-Tropp) -> RidgeCV (exact LOO/GCV)."""
    n_samples, n_feat = X_tr.shape
    mu = X_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = X_tr.std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-8] = 1.0
    Z_tr = (X_tr - mu) / sd  # float32 (N, 70500)

    # Randomized range finder (oversampling=15, n_iter=4)
    rng = np.random.default_rng(seed)
    l = n_pcs + 15
    Omega = rng.standard_normal((n_feat, l), dtype=np.float32)
    Y = Z_tr @ Omega
    Q, _ = np.linalg.qr(Y, mode='reduced')
    for _ in range(4):
        Q, _ = np.linalg.qr(Z_tr.T @ Q, mode='reduced')
        Q, _ = np.linalg.qr(Z_tr @ Q, mode='reduced')
    B = (Q.T @ Z_tr).astype(np.float64)  # (l, 70500)
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    U = (Q.astype(np.float64) @ Ub)[:, :n_pcs]  # (N, k)
    S = S[:n_pcs]
    Vt = Vt[:n_pcs, :]  # (k, 70500)

    tot_var = float(np.sum(Z_tr.astype(np.float64)**2))
    var_exp = float(np.sum(S**2) / max(tot_var, 1e-12))

    # Closed-form RidgeCV in PC space (P_tr = U * S), centered y
    y_mean = float(y_tr.mean())
    yc = y_tr - y_mean
    Uty = U.T @ yc  # (k,)
    s2 = S**2
    best_alpha, best_gcv = ALPHAS[0], np.inf
    for alpha in ALPHAS:
        filt = s2 / (s2 + alpha)
        y_hat_c = U @ (filt * Uty)
        resid = yc - y_hat_c
        dof = float(np.sum(filt))
        gcv = float(np.mean(resid**2)) / ((1.0 - dof / n_samples)**2)
        if gcv < best_gcv:
            best_gcv = gcv
            best_alpha = float(alpha)

    # PC-space weights: beta_pc = (S / (S^2 + alpha)) * Uty
    beta_pc = (S / (s2 + best_alpha)) * Uty
    # Fold back to original Fisher-z edge space:
    w_z = Vt.T @ beta_pc  # (70500,)
    w_edge = w_z / sd.astype(np.float64)
    b_eff = float(y_mean - np.dot(mu.astype(np.float64), w_edge))
    pred_te = None
    if X_te is not None:
        pred_te = X_te.astype(np.float64) @ w_edge + b_eff
    return w_edge, b_eff, best_alpha, var_exp, pred_te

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
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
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
    print('=== Unified Strictly Held-Out Full-Connectome (70,500 Fisher-z edges) FC Brain Age ===', flush=True)

    age_map, sex_map = {}, {}
    with open(f'{BASE}/production/qc_eids_inst2.csv') as f:
        for r in csv.DictReader(f):
            try:
                e = int(float(r['eid']))
                age_map[e] = float(r['AgeAttend_2_0'])
                sex_map[e] = float(r['Sex_0_0'])
            except Exception:
                pass

    fig7_set = set()
    with open(f'{FIG7_DIR}/ablation_young500_eids.csv') as f:
        for r in csv.DictReader(f):
            fig7_set.add(int(float(r['eid'])))
    fig8_set = set()
    with open(f'{FIG8_DIR}/intervention_old200_eids.csv') as f:
        for r in csv.DictReader(f):
            fig8_set.add(int(float(r['eid'])))
    assert len(fig7_set & fig8_set) == 0
    print(f'Excluding Fig.7 (N={len(fig7_set)}) + Fig.8 (N={len(fig8_set)}) = {len(fig7_set)+len(fig8_set)} subjects.', flush=True)

    shards = sorted(glob.glob(f'{SHARD_DIR}/shard_*_results.npz'))
    X_chunks, y_chunks = [], []
    fig7_cache, fig8_cache = {}, {}
    for sp in shards:
        d = np.load(sp)
        eids = d['eids'].astype(int)
        fc_emp = d['FC_empirical']
        keep_idx, y_loc = [], []
        for i, eid in enumerate(eids):
            if eid in fig7_set:
                fig7_cache[eid] = (d['GEC_competitive'][i].astype(np.float64), fc_emp[i].astype(np.float64))
            elif eid in fig8_set:
                fig8_cache[eid] = (d['GEC_competitive'][i].astype(np.float64), fc_emp[i].astype(np.float64))
            elif eid in age_map and np.isfinite(age_map[eid]):
                keep_idx.append(i)
                y_loc.append(age_map[eid])
        if keep_idx:
            sub = fc_emp[keep_idx][:, IU376[0], IU376[1]].astype(np.float32)
            np.clip(sub, -0.9999, 0.9999, out=sub)
            np.arctanh(sub, out=sub)
            np.nan_to_num(sub, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            X_chunks.append(sub)
            y_chunks.append(np.array(y_loc, dtype=np.float64))

    X_train = np.vstack(X_chunks)
    y_train = np.concatenate(y_chunks)
    del X_chunks, y_chunks
    n_tr = len(y_train)
    print(f'Strictly held-out training set: X={X_train.shape} ({X_train.nbytes/1e9:.2f} GB), '
          f'Fig7={len(fig7_cache)}, Fig8={len(fig8_cache)} ({time.time()-t0:.1f}s)', flush=True)

    # Strict 5-fold CV
    rng_cv = np.random.default_rng(42)
    perm = rng_cv.permutation(n_tr)
    folds = np.array_split(perm, 5)
    oof_pred = np.empty(n_tr, dtype=np.float64)
    for fi in range(5):
        tf = time.time()
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        _, _, alpha_f, var_f, pred_te = randomized_pca_ridge(X_train[tr], y_train[tr], X_train[te], n_pcs=N_PCS, seed=42 + fi)
        oof_pred[te] = pred_te
        r_f = float(np.corrcoef(y_train[te], pred_te)[0, 1])
        mae_f = float(np.mean(np.abs(pred_te - y_train[te])))
        print(f'  Fold {fi+1}/5: r={r_f:.4f}, MAE={mae_f:.3f} yr, alpha={alpha_f:.1f}, PCA_var={var_f*100:.1f}% ({time.time()-tf:.1f}s)', flush=True)

    cv_r = float(np.corrcoef(y_train, oof_pred)[0, 1])
    cv_r2 = float(1.0 - np.sum((y_train - oof_pred)**2) / np.sum((y_train - y_train.mean())**2))
    cv_mae_raw = float(np.mean(np.abs(oof_pred - y_train)))
    bias_a, bias_b = np.polyfit(y_train, oof_pred, 1)
    oof_bag_corr = oof_pred - (bias_a * y_train + bias_b)
    cv_mae_corr = float(np.mean(np.abs(oof_bag_corr)))
    print(f'\n>>> STRICT 5-FOLD CV (N={n_tr}, 70,500 Fisher-z edges, PCA-{N_PCS} + RidgeCV):', flush=True)
    print(f'    r = {cv_r:.4f}, R2 = {cv_r2*100:.2f}%, Raw MAE = {cv_mae_raw:.3f} yr', flush=True)
    print(f'    Age-bias fit: pred = {bias_a:.4f}*Age + {bias_b:.3f} | Bias-corrected MAE = {cv_mae_corr:.3f} yr <<<\n', flush=True)

    # Refit on full N = 35,821 held-out set
    t_refit = time.time()
    w_edge, b_eff, full_alpha, full_var, _ = randomized_pca_ridge(X_train, y_train, None, n_pcs=N_PCS, seed=42)
    print(f'Refitted full held-out model: alpha={full_alpha:.1f}, PCA_var={full_var*100:.1f}% ({time.time()-t_refit:.1f}s)', flush=True)
    model_path = f'{FIG7_DIR}/fc_brainage_unified70k_pca500_heldout700.npz'
    np.savez(model_path, w_edge=w_edge, b_eff=b_eff, cv_r=cv_r, cv_r2=cv_r2,
             cv_mae_raw=cv_mae_raw, cv_mae_corr=cv_mae_corr, bias_a=bias_a, bias_b=bias_b,
             best_alpha=full_alpha, pca_var_explained=full_var, n_train=n_tr,
             n_edges=N_EDGES, n_pcs=N_PCS)
    print(f'Saved {model_path}', flush=True)
    del X_train, y_train

    # Build Fig 8 weight matrices
    meta8 = np.load(f'{FIG8_DIR}/fig8_intervention_meta.npz', allow_pickle=True)
    W_global = np.ones((376, 376), dtype=np.float64); np.fill_diagonal(W_global, 0.0)
    tms_hub = meta8['tms_hub_mask'].astype(bool)
    W_tms_hub = np.zeros((376, 376), dtype=np.float64)
    W_tms_hub[:360, :360] = np.logical_or(tms_hub[:, None], tms_hub[None, :]).astype(np.float64)
    np.fill_diagonal(W_tms_hub, 0.0)
    tms_sens = meta8['tms_sens_mask'].astype(bool)
    W_tms_sens = np.zeros((376, 376), dtype=np.float64)
    W_tms_sens[:360, :360] = np.logical_or(tms_sens[:, None], tms_sens[None, :]).astype(np.float64)
    np.fill_diagonal(W_tms_sens, 0.0)
    W_life = np.zeros((376, 376), dtype=np.float64)
    if 'W_life_blk28' in meta8:
        W_life[:360, :360] = meta8['W_life_blk28'][:360, :360].astype(np.float64)
    else:
        lw = meta8['life_w'].astype(np.float64)
        W_life[:360, :360] = 0.5 * (lw[:, None] + lw[None, :])
    np.fill_diagonal(W_life, 0.0)
    fig8_wmats = {
        'Global_Boost': W_global,
        'AssocHub': W_tms_hub,
        'SensoryCtrl': W_tms_sens,
        'Lifestyle_28Blk': W_life,
    }

    print('Loading Glasser + Tian BOLD for 700 held-out subjects (500 Fig7 + 200 Fig8)...', flush=True)
    f_gl = h5py.File(f'{UKB}/Glasser_TS/UKB_Glasser_TS_inst2.h5', 'r')
    f_ti = h5py.File(f'{UKB}/Tian_Subcortex_TS/UKB_Tian_S1_TS_inst2.h5', 'r')
    gl_keys = {int(k.split('_')[0]): k for k in f_gl.keys()}
    ti_keys = {int(k.split('_')[0]): k for k in f_ti.keys()}

    def build_payloads(cache):
        pls = []
        for eid in sorted(cache.keys()):
            if eid not in gl_keys or eid not in ti_keys: continue
            ts_c = np.asarray(f_gl[gl_keys[eid]][:], dtype=np.float64)
            ts_s = np.asarray(f_ti[ti_keys[eid]][:], dtype=np.float64)
            if ts_c.shape[0] != 360: ts_c = ts_c.T
            if ts_s.shape[0] != 16:  ts_s = ts_s.T
            ts = np.vstack([ts_c, ts_s])
            freqs = extract_frequencies(ts)
            gec, fc_emp = cache[eid]
            pls.append((eid, age_map[eid], sex_map.get(eid, np.nan), gec, fc_emp, freqs, ts.shape[1]))
        return pls

    p7 = build_payloads(fig7_cache)
    p8 = build_payloads(fig8_cache)
    f_gl.close(); f_ti.close()
    print(f'Prepared Fig7={len(p7)}, Fig8={len(p8)} payloads. Scoring in parallel on 64 cores...', flush=True)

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
