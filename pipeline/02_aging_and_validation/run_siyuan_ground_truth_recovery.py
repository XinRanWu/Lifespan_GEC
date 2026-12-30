#!/usr/bin/env python3
"""
Ground-Truth Parameter Recovery & Purely-Cooperative False-Negative Audit on Siyuan-1.
Sharded parallel version (3 x 64-core nodes = 192 cores, streaming flush per task).
  - Exp 2a (PureCoop_GT, N=60 stratified): True W >= 0 -> Clean BOLD + ObsSNR4 BOLD
    -> invert with production hopf.optimize(cooperative_only=0).
  - Exp 2b (KnownComp_GT, N=30 stratified): Baseline_GT vs FewerEdges(-30%) vs WeakerEdges(-30%).
  - Exp 2c (ObsMismatch_GT, N=30 stratified): Fixed Baseline_GT + LowSNR / HRF_Delay / ShortT=340 / Combined.
"""
import os, sys, csv, glob, time, hashlib, argparse, multiprocessing as mp
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, detrend
from scipy.stats import spearmanr

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
BASE = os.path.expanduser('~/WULab/Lifespan_GEC')
UKB  = os.path.expanduser('~/Data/UKBiobank')
SHARD_DIR = os.path.join(BASE, 'outputs/full_cohort_fbc376/inst2')
WORK_DIR  = os.path.join(BASE, 'validity_checks')
sys.path.insert(0, BASE)
import hopf

TR = 0.735
FILTER_LOW = 0.008
FILTER_HIGH = 0.09
LR_FC = 0.001
LR_FC_TAU = 0.0001
MAX_C = 0.15
MAX_ITER = 2000
CONV_THR = 0.0005
SIGMA = 0.001
A_PARAM = -0.02
TAU = 1
ALPHA_L1 = 0.0002
MAX_PATIENCE = 0
MATLAB_BURNIN = 0

G = {}

def extract_frequencies(ts):
    N, T = ts.shape
    fnq = 1.0 / (2.0 * TR)
    b, a = butter(2, [FILTER_LOW / fnq, FILTER_HIGH / fnq], btype='band')
    ts_f = filtfilt(b, a, detrend(ts, axis=1), axis=1)
    nf = T // 2
    freqs = np.arange(nf) / (T * TR)
    pw = np.abs(np.fft.fft(ts_f, axis=1)[:, :nf]) ** 2
    df = freqs[1] - freqs[0]
    grid = np.arange(nf)
    Ker = np.exp(-0.5 * ((grid[:, None] - grid[None, :]) / (0.01 / df)) ** 2)
    Ker /= Ker.sum(axis=1, keepdims=True)
    f_peak = freqs[np.argmax(pw @ Ker.T, axis=1)]
    if np.any(f_peak == 0):
        f_peak[f_peak == 0] = np.mean(f_peak[f_peak > 0])
    return np.ascontiguousarray(f_peak, dtype=np.float64)

def apply_hrf_delay(ts, rng):
    N, T = ts.shape
    shifts_tr = rng.uniform(-1.5, 1.5, size=N)
    freqs = np.fft.rfftfreq(T)
    spec = np.fft.rfft(ts, axis=1)
    phase = np.exp(-2j * np.pi * shifts_tr[:, None] * freqs[None, :])
    return np.fft.irfft(spec * phase, n=T, axis=1)

def summarize_recovery(w_hat, w_true, sc, mask_ctx, mask_fpn_dmn):
    ctx_sc = mask_ctx & (sc > 0)
    n_ctx_all = int(mask_ctx.sum())
    n_fd_all  = int(mask_fpn_dmn.sum())
    n_ctx_sc  = max(int(ctx_sc.sum()), 1)

    true_neg_sc = (w_true < -0.0002) & ctx_sc
    out = {}
    t_neg_ctx = np.where((w_true < -0.0002) & mask_ctx, -w_true, 0.0)
    t_neg_fd  = np.where((w_true < -0.0002) & mask_fpn_dmn, -w_true, 0.0)
    out['true_cortex_comp_w'] = float(t_neg_ctx.sum() / n_ctx_all)
    out['true_fpn_dmn_comp_w'] = float(t_neg_fd.sum() / n_fd_all)
    out['true_p_neg_given_sc'] = float(true_neg_sc.sum() / n_ctx_sc)
    out['true_cond_abs_w'] = float(np.abs(w_true[true_neg_sc]).mean()) if true_neg_sc.any() else 0.0

    for tag, thr in [('t0', 0.0), ('t0002', 0.0002), ('t0005', 0.0005)]:
        m_est = (w_hat < -thr) & mask_ctx
        m_est_sc = (w_hat < -thr) & ctx_sc
        m_est_fd = (w_hat < -thr) & mask_fpn_dmn
        out[f'cortex_comp_w_{tag}'] = float((-w_hat[m_est]).sum() / n_ctx_all)
        out[f'fpn_dmn_comp_w_{tag}'] = float((-w_hat[m_est_fd]).sum() / n_fd_all)
        out[f'fn_rate_sc_{tag}'] = float(m_est_sc.sum() / n_ctx_sc)
        out[f'est_cond_abs_w_{tag}'] = float((-w_hat[m_est_sc]).mean()) if m_est_sc.any() else 0.0

        tp = int((m_est_sc & true_neg_sc).sum())
        fp = int((m_est_sc & (~true_neg_sc)).sum())
        fn = int(((~m_est_sc) & true_neg_sc).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        rec  = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        f1   = (2 * prec * rec / (prec + rec)) if (np.isfinite(prec) and np.isfinite(rec) and (prec + rec) > 0) else np.nan
        out[f'neg_prec_{tag}'] = float(prec) if np.isfinite(prec) else np.nan
        out[f'neg_rec_{tag}']  = float(rec)  if np.isfinite(rec)  else np.nan
        out[f'neg_f1_{tag}']   = float(f1)   if np.isfinite(f1)   else np.nan

    if true_neg_sc.any():
        t_node = (np.where((w_true < -0.0002) & mask_ctx, -w_true, 0.0)[:360, :360]).sum(axis=1)
        e_node = (np.where((w_hat  < -0.0002) & mask_ctx, -w_hat,  0.0)[:360, :360]).sum(axis=1)
        rho = spearmanr(t_node, e_node).statistic
        out['node_comp_spearman'] = float(rho) if np.isfinite(rho) else np.nan
    else:
        out['node_comp_spearman'] = np.nan
    return out

def run_one_task(task):
    eid, exp_name, cond_name, seed, w_true, sc, freqs, T_len, obs_mode = task
    w_true = np.ascontiguousarray(w_true, dtype=np.float64)
    sc_c   = np.ascontiguousarray(sc, dtype=np.float64)
    freqs_c = np.ascontiguousarray(freqs, dtype=np.float64)

    ts_sim = np.asarray(hopf.simulate(w_true, freqs_c, int(T_len), TR, SIGMA, A_PARAM, 1, int(seed)), dtype=np.float64)
    rng = np.random.default_rng(int(seed) * 100003 + (int(eid) % 99991))

    if obs_mode == 'snr4':
        row_sd = np.maximum(ts_sim.std(axis=1, keepdims=True), 1e-8)
        ts_sim = ts_sim + rng.normal(0.0, 0.25 * row_sd, size=ts_sim.shape)
    elif obs_mode == 'low_snr':
        row_sd = np.maximum(ts_sim.std(axis=1, keepdims=True), 1e-8)
        ts_sim = ts_sim + rng.normal(0.0, 0.35 * row_sd, size=ts_sim.shape)
    elif obs_mode == 'hrf_delay':
        ts_sim = apply_hrf_delay(ts_sim, rng)
    elif obs_mode == 'short_t':
        ts_sim = ts_sim[:, :min(340, ts_sim.shape[1])].copy()
    elif obs_mode == 'combined':
        ts_sim = apply_hrf_delay(ts_sim, rng)
        row_sd = np.maximum(ts_sim.std(axis=1, keepdims=True), 1e-8)
        ts_sim = ts_sim + rng.normal(0.0, 0.35 * row_sd, size=ts_sim.shape)
        ts_sim = ts_sim[:, :min(340, ts_sim.shape[1])].copy()

    ts_sim = np.ascontiguousarray(ts_sim, dtype=np.float64)
    freqs_obs = extract_frequencies(ts_sim)

    gec_hat, r_fit, _, _, t_sec, conv = hopf.optimize(
        ts_sim, sc_c, freqs_obs, TR, 0, MATLAB_BURNIN,
        LR_FC, LR_FC_TAU, MAX_C, MAX_ITER, CONV_THR, SIGMA, A_PARAM, TAU, ALPHA_L1, MAX_PATIENCE
    )
    gec_hat = np.asarray(gec_hat, dtype=np.float64)

    met = summarize_recovery(gec_hat, w_true, sc_c, G['mask_ctx'], G['mask_fpn_dmn'])
    row = {
        'eid': int(eid), 'exp': exp_name, 'cond': cond_name, 'seed': int(seed),
        'T_obs': int(ts_sim.shape[1]), 'r_fit': float(r_fit), 'converged': int(bool(conv)),
        'time_s': round(float(t_sec), 2),
    }
    row.update(met)
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard_id', type=int, default=0)
    ap.add_argument('--n_shards', type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '64'))

    # Select 60 balanced subjects (from 80 stratified) and 30 balanced sub30 (from sub40)
    rows_m = list(csv.DictReader(open(os.path.join(WORK_DIR, 'stratified_80_eids.csv'))))
    # Keep 15 per age_bin (balanced sex) -> 60 subjects; and 30 for Exp 2b/2c
    by_bin = {}
    for r in rows_m:
        by_bin.setdefault(int(float(r['age_bin'])), []).append(r)
    meta = {}
    for ab in sorted(by_bin.keys()):
        sub = by_bin[ab][:15]
        for idx, r in enumerate(sub):
            e = int(float(r['eid']))
            meta[e] = 1 if idx < 8 else 0
    # Trim sub30 to exact 32 (8 per age bin)
    all_eids = sorted(meta.keys())
    shard_eids = [e for i, e in enumerate(all_eids) if (i % args.n_shards) == args.shard_id]
    target_eids = set(shard_eids)
    print(f'[Shard {args.shard_id}/{args.n_shards}] N={len(target_eids)} subjects (sub={sum(meta[e] for e in target_eids)}), workers={workers}')

    am = np.load(os.path.join(WORK_DIR, 'atlas_meta_376.npz'), allow_pickle=True)
    yeo7 = am['yeo7'].astype(np.int32)
    ctx_b = np.zeros(376, dtype=bool); ctx_b[:360] = True
    mask_ctx = np.outer(ctx_b, ctx_b); np.fill_diagonal(mask_ctx, False)
    fpn_b = np.zeros(376, dtype=bool); fpn_b[:360] = (yeo7 == 6)
    dmn_b = np.zeros(376, dtype=bool); dmn_b[:360] = (yeo7 == 7)
    mask_fpn_dmn = np.outer(fpn_b, dmn_b) | np.outer(dmn_b, fpn_b)
    G['mask_ctx'] = mask_ctx
    G['mask_fpn_dmn'] = mask_fpn_dmn

    gec_map = {}
    for sp in sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*_results.npz'))):
        d = np.load(sp)
        eids = d['eids']
        hits = [i for i, e in enumerate(eids) if int(e) in target_eids]
        if not hits: continue
        gc = d['GEC_competitive']; gp = d['GEC_cooperative']
        for i in hits:
            gec_map[int(eids[i])] = (gc[i].astype(np.float64).copy(), gp[i].astype(np.float64).copy())
        if len(gec_map) == len(target_eids): break

    f_dmri = h5py.File(os.path.join(UKB, 'dMRI/ukb_glasser+s1_tract_2_0_sift2_fbc.mat'), 'r')
    f_ctx  = h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_glasser_ts_2_0.mat'), 'r')
    f_sub  = h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat'), 'r')

    dmri_eids = np.asarray(f_dmri['dMRI_Glasser_S1_eID_2_0'][()]).ravel().astype(np.int64)
    dmri_refs = f_dmri['connectome_sift2_fbc_10M_2_0'][()].ravel()
    dmri_map  = {int(e): i for i, e in enumerate(dmri_eids)}

    ctx_eids = np.asarray(f_ctx['fMRI_Glasser_eID_2_0'][()]).ravel().astype(np.int64)
    ctx_refs = f_ctx['fMRI_Glasser_TS_2_0'][()].ravel()
    ctx_map  = {int(e): i for i, e in enumerate(ctx_eids)}

    sub_eids    = np.asarray(f_sub['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
    sub_id_refs = f_sub['fMRI_Tian_Subcortex_ID'][()].ravel()
    sub_ts_refs = f_sub['fMRI_Tian_Subcortex_S1_TS'][()].ravel()

    tasks = []
    for e in sorted(gec_map.keys()):
        if e not in dmri_map or e not in ctx_map: continue
        pos = np.where(sub_eids == e)[0]
        tian_p = None
        for p in pos:
            id_str = ''.join(chr(int(c)) for c in f_sub[sub_id_refs[p]][()].ravel())
            if id_str.startswith(f'{e}_') and id_str.endswith('_2_0'):
                tian_p = int(p); break
        if tian_p is None: continue

        sc = np.asarray(f_dmri[dmri_refs[dmri_map[e]]][()], dtype=np.float64).T
        sc = 0.5 * (sc + sc.T); np.fill_diagonal(sc, 0.0)
        ts_ctx = np.asarray(f_ctx[ctx_refs[ctx_map[e]]][()], dtype=np.float64).T
        ts_sub = np.asarray(f_sub[sub_ts_refs[tian_p]][()], dtype=np.float64).T
        if ts_ctx.shape[0] != 360 and ts_ctx.shape[1] == 360: ts_ctx = ts_ctx.T
        if ts_sub.shape[0] != 16  and ts_sub.shape[1] == 16:  ts_sub = ts_sub.T
        ts = np.vstack([ts_ctx, ts_sub])
        T_len = int(ts.shape[1])
        freqs = extract_frequencies(ts)
        gc, gp = gec_map[e]

        w_pure_coop = np.maximum(gp, 0.0)
        w_pure_coop[sc <= 0] = 0.0
        tasks.append((e, 'Exp2a_PureCoop', 'PureCoop_Clean_S1', 1001, w_pure_coop, sc, freqs, T_len, 'clean'))
        tasks.append((e, 'Exp2a_PureCoop', 'PureCoop_ObsSNR4',  1003, w_pure_coop, sc, freqs, T_len, 'snr4'))

        if meta[e] == 1:
            w_base = gc.copy()
            w_base[np.abs(w_base) <= 0.0002] = 0.0
            w_base[sc <= 0] = 0.0

            rng_e = np.random.default_rng(20000 + (e % 100000))
            w_fewer = w_base.copy()
            neg_idx = np.flatnonzero((w_fewer < -0.0002) & mask_ctx)
            if len(neg_idx) > 0:
                drop_sel = rng_e.choice(neg_idx, size=int(round(0.30 * len(neg_idx))), replace=False)
                w_fewer.ravel()[drop_sel] = 0.0

            w_weaker = w_base.copy()
            w_weaker[(w_weaker < -0.0002) & mask_ctx] *= 0.70

            tasks.append((e, 'Exp2b_KnownComp', 'Baseline_GT',       2001, w_base,   sc, freqs, T_len, 'clean'))
            tasks.append((e, 'Exp2b_KnownComp', 'FewerEdges_30pct',  2001, w_fewer,  sc, freqs, T_len, 'clean'))
            tasks.append((e, 'Exp2b_KnownComp', 'WeakerEdges_30pct', 2001, w_weaker, sc, freqs, T_len, 'clean'))

            tasks.append((e, 'Exp2c_ObsMismatch', 'Obs_LowSNR',      2001, w_base, sc, freqs, T_len, 'low_snr'))
            tasks.append((e, 'Exp2c_ObsMismatch', 'Obs_HRF_Delay',   2001, w_base, sc, freqs, T_len, 'hrf_delay'))
            tasks.append((e, 'Exp2c_ObsMismatch', 'Obs_ShortT_340',  2001, w_base, sc, freqs, T_len, 'short_t'))
            tasks.append((e, 'Exp2c_ObsMismatch', 'Obs_Combined',    2001, w_base, sc, freqs, T_len, 'combined'))

    f_dmri.close(); f_ctx.close(); f_sub.close()
    print(f'[Shard {args.shard_id}] Prepared {len(tasks)} tasks in {time.time()-t0:.1f}s. Streaming results...')

    out_csv = os.path.join(WORK_DIR, f'gt_recovery_shard_{args.shard_id}.csv')
    wrote_header = False
    done = 0
    with open(out_csv, 'w', newline='') as f:
        w = None
        with mp.Pool(workers) as pool:
            for row in pool.imap_unordered(run_one_task, tasks, chunksize=1):
                if not wrote_header:
                    w = csv.DictWriter(f, fieldnames=list(row.keys()))
                    w.writeheader()
                    wrote_header = True
                w.writerow(row)
                f.flush()
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f'[Shard {args.shard_id}] {done}/{len(tasks)} done ({time.time()-t0:.1f}s)')
    print(f'[Shard {args.shard_id}] ALL DONE ({done} rows) in {time.time()-t0:.1f}s.')

if __name__ == '__main__':
    main()
