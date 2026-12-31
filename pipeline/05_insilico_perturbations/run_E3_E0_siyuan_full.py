#!/usr/bin/env python3
"""
Full-Scale E3 (36-block bidirectional spatial aging alignment) + Full-Scale E0 (signed & rank-matched readouts)
on Siyuan-1 (64 cores, ~7-10 min wall time based on Job 52760165 benchmark of 0.45s/sim):
- Fig. 7 young subset (N = 100, sex-balanced 50F/50M): Baseline, Comp_50, Comp_100, Coop_Matched (400 sims)
- Fig. 8 older subset (N = 100, sex-balanced 50F/50M): Baseline, AssocHub +7.5%, SensoryCtrl +7.5%,
  Lifestyle 28-Blk +7.5%, Global +7.5% (500 sims)
Outputs:
  ./mechanism_e3/e3_fig7_100_blk36_and_e0.npz
  ./mechanism_e3/e3_fig8_100_blk36_and_e0.npz
"""
import os, sys, csv, glob, time, warnings
warnings.filterwarnings('ignore')
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
from scipy.stats import rankdata
from scipy.signal import butter, filtfilt, detrend
import h5py
import multiprocessing as mp

BASE = os.path.expanduser('.')
UKB  = os.path.expanduser('./ukb_data')
SHARD_DIR = f'{BASE}/outputs/full_cohort_fbc376/inst2'
FIG7_DIR  = f'{BASE}/fig7_ablation'
FIG8_DIR  = f'{BASE}/fig8_intervention'
OUT_DIR   = f'{BASE}/mechanism_e3'
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, BASE)
import hopf

TR = 0.735
FILTER_LOW, FILTER_HIGH = 0.008, 0.09
SIGMA, A_PARAM = 0.001, -0.02
SEEDS = (101, 202)
IU360 = np.triu_indices(360, 1)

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
        return out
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
    return out

W = {}
def init_worker(yeo7, net8, fig8_wmats):
    W['yeo7'] = yeo7
    W['net8'] = net8
    W['same_net'] = (yeo7[IU360[0]] == yeo7[IU360[1]])
    W['diff_net'] = ~W['same_net']
    W['net_masks'] = [yeo7 == k for k in range(1, 8)]
    W['net8_masks'] = [net8 == k for k in range(8)]
    W['fig8_wmats'] = fig8_wmats

def sim_fc(gec, freqs, T):
    gec_c = np.ascontiguousarray(gec, dtype=np.float64)
    fcs = []
    for sd in SEEDS:
        ts = np.asarray(hopf.simulate(gec_c, freqs, T, TR, SIGMA, A_PARAM, 1, sd), dtype=np.float64)
        fc_s = np.nan_to_num(np.corrcoef(ts), nan=0.0)
        np.fill_diagonal(fc_s, 1.0)
        fcs.append(fc_s)
    fc = np.mean(fcs, axis=0)
    np.fill_diagonal(fc, 1.0)
    return fc

def extract_blk36_and_e0(fc376, base_sorted_u=None):
    # 36 symmetric 8x8 block means: BOTH raw Pearson FC (exact match to UKB empirical blk_*_fc) AND Fisher-z
    fc_c = np.clip(fc376, -(1.0 - 1e-5), 1.0 - 1e-5)
    Z376 = np.arctanh(fc_c)
    blk36_raw = np.zeros(36, dtype=np.float64)
    blk36_z   = np.zeros(36, dtype=np.float64)
    idx = 0
    for i in range(8):
        mi = W['net8_masks'][i]
        for j in range(i, 8):
            mj = W['net8_masks'][j]
            if i == j:
                tri = np.triu_indices(mi.sum(), k=1)
                blk36_raw[idx] = float(fc_c[np.ix_(mi, mi)][tri].mean())
                blk36_z[idx]   = float(Z376[np.ix_(mi, mi)][tri].mean())
            else:
                blk36_raw[idx] = float(fc_c[np.ix_(mi, mj)].mean())
                blk36_z[idx]   = float(Z376[np.ix_(mi, mj)].mean())
            idx += 1

    # Cortical E0 metrics: edge-weighted signed z, network-equal-weighted signed z, rank-matched signed z, Chan Seg_All/Assoc
    fc360 = fc376[:360, :360]
    u = np.clip(fc360[IU360], -(1.0 - 1e-5), 1.0 - 1e-5)
    zu = np.arctanh(u)
    signed_edge_diff = float(zu[W['same_net']].mean() - zu[W['diff_net']].mean())

    Z360 = Z376[:360, :360]
    net_s_diffs = []
    Z_pos = np.arctanh(np.clip(fc360, 0.0, 0.9999))
    np.fill_diagonal(Z_pos, 0.0)
    seg_k = []
    for m in W['net_masks']:
        tri = np.triu_indices(m.sum(), k=1)
        net_s_diffs.append(float(Z360[np.ix_(m, m)][tri].mean() - Z360[np.ix_(m, ~m)].mean()))
        wm = float(Z_pos[np.ix_(m, m)][tri].mean())
        bm = float(Z_pos[np.ix_(m, ~m)].mean())
        seg_k.append((wm - bm) / (wm + 1e-12))
    signed_net_diff = float(np.mean(net_s_diffs))
    seg_all = float(np.mean(seg_k))
    seg_assoc = float(np.mean([seg_k[k - 1] for k in (3, 4, 6, 7)]))

    rm_diff = np.nan
    if base_sorted_u is not None:
        order = np.argsort(u, kind='mergesort')
        u_rm = np.empty_like(u)
        u_rm[order] = base_sorted_u
        z_rm = np.arctanh(np.clip(u_rm, -(1.0 - 1e-5), 1.0 - 1e-5))
        rm_diff = float(z_rm[W['same_net']].mean() - z_rm[W['diff_net']].mean())
    return blk36_raw, blk36_z, np.array([signed_edge_diff, signed_net_diff, rm_diff, seg_all, seg_assoc], dtype=np.float64)

def worker_fig7(args):
    eid, gec, freqs, T = args
    w_pos = np.maximum(gec, 0.0)
    w_neg = np.maximum(-gec, 0.0)
    tot_neg = float(w_neg.sum())
    tot_pos = float(w_pos.sum())
    coop_scale_50  = max(0.0, 1.0 - (0.5 * tot_neg) / (tot_pos + 1e-12))
    coop_scale_100 = max(0.0, 1.0 - tot_neg / (tot_pos + 1e-12))

    fc_b = sim_fc(gec, freqs, T)
    base_u = np.sort(np.clip(fc_b[:360, :360][IU360], -(1.0 - 1e-5), 1.0 - 1e-5))
    conds = [
        (fc_b, 0.0),
        (sim_fc(w_pos - 0.5 * w_neg, freqs, T), 0.5 * tot_neg),
        (sim_fc(coop_scale_50 * w_pos - w_neg, freqs, T), (1.0 - coop_scale_50) * tot_pos),
        (sim_fc(w_pos, freqs, T), tot_neg),
        (sim_fc(coop_scale_100 * w_pos - w_neg, freqs, T), (1.0 - coop_scale_100) * tot_pos),
    ]
    blks_raw = np.zeros((5, 36), dtype=np.float64)
    blks_z   = np.zeros((5, 36), dtype=np.float64)
    e0s      = np.zeros((5, 5), dtype=np.float64)
    budgets  = np.zeros(5, dtype=np.float64)
    for ci, (fc, bval) in enumerate(conds):
        blks_raw[ci], blks_z[ci], e0s[ci] = extract_blk36_and_e0(fc, base_sorted_u=base_u)
        budgets[ci] = bval
    return (eid, blks_raw, blks_z, e0s, budgets)

def worker_fig8(args):
    eid, gec, freqs, T = args
    tot_neg = float(np.sum(np.abs(gec[gec < 0])))
    target_w = 0.075 * tot_neg
    fc_b = sim_fc(gec, freqs, T)
    base_u = np.sort(np.clip(fc_b[:360, :360][IU360], -(1.0 - 1e-5), 1.0 - 1e-5))
    conds = [(fc_b, 0.0)]
    for sname in ['AssocHub', 'SensoryCtrl', 'Lifestyle', 'Global']:
        g_mod = boost_budget_matched(gec, W['fig8_wmats'][sname], target_w)
        added = float(np.sum(np.abs(g_mod - gec)))
        conds.append((sim_fc(g_mod, freqs, T), added))
    blks_raw = np.zeros((5, 36), dtype=np.float64)
    blks_z   = np.zeros((5, 36), dtype=np.float64)
    e0s      = np.zeros((5, 5), dtype=np.float64)
    budgets  = np.zeros(5, dtype=np.float64)
    for ci, (fc, bval) in enumerate(conds):
        blks_raw[ci], blks_z[ci], e0s[ci] = extract_blk36_and_e0(fc, base_sorted_u=base_u)
        budgets[ci] = bval
    return (eid, blks_raw, blks_z, e0s, budgets)

if __name__ == '__main__':
    t0 = time.time()
    # Load atlas meta
    atlas_p = f'{BASE}/atlas_meta_376.npz'
    if not os.path.exists(atlas_p):
        atlas_p = f'{FIG7_DIR}/atlas_meta_376.npz'
    atlas = np.load(atlas_p, allow_pickle=True)
    yeo7 = atlas['yeo7'].astype(np.int32)
    net8 = np.concatenate([yeo7 - 1, np.full(16, 7, dtype=np.int32)])

    # Select first 100 (50F/50M) from Fig 7 clean500 and first 100 (50F/50M) from Fig 8 200
    f7_eids = set()
    with open(f'{FIG7_DIR}/fig7_heldout_unified70k_brainage_500.csv') as f:
        r7 = list(csv.DictReader(f))
    f7_f = [int(r['eid']) for r in r7 if float(r['sex']) == 0.0][:50]
    f7_m = [int(r['eid']) for r in r7 if float(r['sex']) == 1.0][:50]
    fig7_set = set(f7_f + f7_m)

    with open(f'{FIG8_DIR}/fig8_heldout_unified70k_brainage_200.csv') as f:
        r8 = list(csv.DictReader(f))
    f8_f = [int(r['eid']) for r in r8 if float(r['sex']) == 0.0][:50]
    f8_m = [int(r['eid']) for r in r8 if float(r['sex']) == 1.0][:50]
    fig8_set = set(f8_f + f8_m)

    # Load Fig 8 masks (exact verified construction from score_fig7_fig8_unified70k_ba.py)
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
        print('Loaded exact W_life_blk28 from fig8_lifestyle_blk28_meta.npz', flush=True)
    elif 'W_life_blk28' in meta8:
        W_life[:360, :360] = meta8['W_life_blk28'][:360, :360].astype(np.float64)
        print('Loaded exact W_life_blk28 from fig8_intervention_meta.npz', flush=True)
    else:
        raise FileNotFoundError('W_life_blk28 not found — refusing silent fallback to life_w!')
    np.fill_diagonal(W_life, 0.0)
    fig8_wmats = {'AssocHub': W_tms_hub, 'SensoryCtrl': W_sens, 'Lifestyle': W_life, 'Global': W_global}

    shards = sorted(glob.glob(f'{SHARD_DIR}/shard_*_results.npz'))
    all_targets = list(fig7_set | fig8_set)
    fig7_cache, fig8_cache = {}, {}
    for sp in shards:
        with np.load(sp) as d:
            eids = d['eids'].astype(int)
            hits = np.flatnonzero(np.isin(eids, all_targets))
            if len(hits):
                gc_arr = d['GEC_competitive']
                for i in hits:
                    eid = int(eids[i])
                    if eid in fig7_set: fig7_cache[eid] = gc_arr[i].astype(np.float64)
                    elif eid in fig8_set: fig8_cache[eid] = gc_arr[i].astype(np.float64)
        if len(fig7_cache) == len(fig7_set) and len(fig8_cache) == len(fig8_set):
            break
    print(f'Matched Fig7={len(fig7_cache)}, Fig8={len(fig8_cache)} ({time.time()-t0:.1f}s)', flush=True)

    with h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_glasser_ts_2_0.mat'), 'r') as f_ctx, \
         h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat'), 'r') as f_sub:
        ctx_map = {int(e): i for i, e in enumerate(np.asarray(f_ctx['fMRI_Glasser_eID_2_0'][()]).ravel().astype(np.int64))}
        ctx_refs = f_ctx['fMRI_Glasser_TS_2_0'][()].ravel()
        sub_eids = np.asarray(f_sub['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
        sub_irefs = f_sub['fMRI_Tian_Subcortex_ID'][()].ravel()
        sub_trefs = f_sub['fMRI_Tian_Subcortex_S1_TS'][()].ravel()

        def build_pls(cache):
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
                pls.append((eid, cache[eid], extract_frequencies(ts), int(ts.shape[1])))
            return pls

        p7 = build_pls(fig7_cache)
        p8 = build_pls(fig8_cache)
    print(f'Prepared Fig7={len(p7)}, Fig8={len(p8)} ({time.time()-t0:.1f}s). Running on 64 cores...', flush=True)

    n_workers = min(64, os.cpu_count() or 32)
    with mp.Pool(n_workers, initializer=init_worker, initargs=(yeo7, net8, fig8_wmats)) as pool:
        res7 = pool.map(worker_fig7, p7, chunksize=2)
        res8 = pool.map(worker_fig8, p8, chunksize=2)

    res7.sort(key=lambda r: r[0])
    res8.sort(key=lambda r: r[0])
    np.savez_compressed(
        f'{OUT_DIR}/e3_fig7_100_blk36_and_e0.npz',
        eids=np.array([r[0] for r in res7], dtype=np.int64),
        conditions=np.array(['Baseline', 'Comp_50', 'Coop_Matched_50', 'Comp_100', 'Coop_Matched_100']),
        e0_names=np.array(['signed_edge_z', 'signed_net_z', 'rankmatch_z', 'chan_seg_all', 'chan_seg_assoc']),
        blk36_raw=np.stack([r[1] for r in res7], axis=0),
        blk36_z=np.stack([r[2] for r in res7], axis=0),
        e0=np.stack([r[3] for r in res7], axis=0),
        budgets=np.stack([r[4] for r in res7], axis=0),
    )
    np.savez_compressed(
        f'{OUT_DIR}/e3_fig8_100_blk36_and_e0.npz',
        eids=np.array([r[0] for r in res8], dtype=np.int64),
        conditions=np.array(['Baseline', 'AssocHub_075', 'SensoryCtrl_075', 'Lifestyle_075', 'Global_075']),
        e0_names=np.array(['signed_edge_z', 'signed_net_z', 'rankmatch_z', 'chan_seg_all', 'chan_seg_assoc']),
        blk36_raw=np.stack([r[1] for r in res8], axis=0),
        blk36_z=np.stack([r[2] for r in res8], axis=0),
        e0=np.stack([r[3] for r in res8], axis=0),
        budgets=np.stack([r[4] for r in res8], axis=0),
    )
    print(f'DONE! Total elapsed: {time.time()-t0:.1f}s', flush=True)
