#!/usr/bin/env python3
"""
Fast 1-Strategy Siyuan-1 Runner: Re-run ONLY Lifestyle_Healthy using the upgraded
Standard 5-Domain Healthy Lifestyle 28-block connection-matrix weights (W_life_blk28)
on the exact same N = 200 older UKB brains (age 70-81). (~1.5 min on 64 cores!)
"""
import os, sys, csv, glob, time, multiprocessing as mp
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, detrend, hilbert

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
BASE = os.path.expanduser('~/WULab/Lifespan_GEC')
UKB  = os.path.expanduser('~/Data/UKBiobank')
SHARD_DIR = os.path.join(BASE, 'outputs/full_cohort_fbc376/inst2')
WORK_DIR  = os.path.join(BASE, 'fig8_intervention')
sys.path.insert(0, BASE)
import hopf

TR = 0.735; FILTER_LOW = 0.008; FILTER_HIGH = 0.09
SIGMA = 0.001; A_PARAM = -0.02
DOSES = [0.0, 0.075, 0.15, 0.225, 0.30]
SEEDS = [101, 202]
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
    if np.any(f_peak == 0): f_peak[f_peak == 0] = np.mean(f_peak[f_peak > 0])
    return np.ascontiguousarray(f_peak, dtype=np.float64)

def compute_metastability(ts):
    fnq = 1.0 / (2.0 * TR)
    b, a = butter(2, [FILTER_LOW / fnq, FILTER_HIGH / fnq], btype='band')
    ts_f = filtfilt(b, a, ts, axis=1)
    phases = np.angle(hilbert(ts_f, axis=1))[:, 10:-10]
    return float(np.std(np.abs(np.mean(np.exp(1j * phases), axis=0))))

def compute_segregation(fc360, yeo7):
    z = np.arctanh(np.clip(fc360, 0.0, 0.9999))
    np.fill_diagonal(z, 0.0)
    segs, assoc_segs = [], []
    for k in range(1, 8):
        in_m = (yeo7 == k); out_m = ~in_m
        sub_w = z[np.ix_(in_m, in_m)]
        zw = sub_w[np.triu_indices(sub_w.shape[0], 1)].mean()
        zb = z[np.ix_(in_m, out_m)].mean()
        if zw > 1e-8:
            s = (zw - zb) / zw
            segs.append(s)
            if k in (3, 4, 6, 7): assoc_segs.append(s)
    return float(np.mean(segs)), float(np.mean(assoc_segs))

def compute_g1_sd_and_dfc(fc360):
    fc = fc360.copy().astype(np.float64); np.fill_diagonal(fc, 1.0)
    ev = np.maximum(np.linalg.eigvalsh(fc), 0.0)
    d_fc = float((ev.sum() ** 2) / max(np.sum(ev ** 2), 1e-12))
    W = fc360.copy().astype(np.float64); np.fill_diagonal(W, 0.0)
    W[W < np.percentile(W, 90.0, axis=1, keepdims=True)] = 0.0
    norms = np.linalg.norm(W, axis=1, keepdims=True); norms[norms < 1e-12] = 1.0
    Wn = W / norms; aff = np.clip(Wn @ Wn.T, 0.0, None)
    d_inv_a = np.power(np.maximum(aff.sum(axis=1), 1e-12), -0.5)
    aff_a = (aff * d_inv_a[:, None]) * d_inv_a[None, :]
    d2_inv_sqrt = np.power(np.maximum(aff_a.sum(axis=1), 1e-12), -0.5)
    M = (aff_a * d2_inv_sqrt[:, None]) * d2_inv_sqrt[None, :]
    ev_m, evec_m = np.linalg.eigh(M)
    g1 = evec_m[:, -2] * d2_inv_sqrt * float(max(ev_m[-2], 0.0))
    g2 = evec_m[:, -3] * d2_inv_sqrt * float(max(ev_m[-3], 0.0))
    return float(np.std(g1)), float(np.std(g2)), float(np.mean(np.sqrt((g1-g1.mean())**2 + (g2-g2.mean())**2))), d_fc

def score_fc_brainage(fc376, seg_all, seg_assoc):
    feats = np.empty(41, dtype=np.float64)
    for k, bm in enumerate(G['blk_masks']): feats[k] = float(fc376[bm].mean())
    fe_u = fc376[:360, :360][G['iu360']]
    feats[36] = float(fc376[G['iu376']].mean()); feats[37] = seg_all; feats[38] = seg_assoc
    feats[39] = float(np.maximum(fe_u, 0.0).mean()); feats[40] = float(np.maximum(-fe_u, 0.0).mean())
    return float(np.dot((feats - G['ba_mean']) / G['ba_scale'], G['ba_coef']) + G['ba_intercept'])

def eval_gec(gec_mat, freqs, T_len, fc_emp_u):
    gec_c = np.ascontiguousarray(gec_mat, dtype=np.float64)
    acc = np.zeros(9, dtype=np.float64)
    for sd in SEEDS:
        ts_sim = np.asarray(hopf.simulate(gec_c, freqs, T_len, TR, SIGMA, A_PARAM, 1, sd), dtype=np.float64)
        fc = np.nan_to_num(np.corrcoef(ts_sim), nan=0.0); np.fill_diagonal(fc, 0.0)
        seg_all, seg_assoc = compute_segregation(fc[:360, :360], G['yeo7'])
        g1, g2, g12, d_fc = compute_g1_sd_and_dfc(fc[:360, :360])
        acc += np.array([seg_all, seg_assoc, g1, g2, g12, d_fc, score_fc_brainage(fc, seg_all, seg_assoc),
                         compute_metastability(ts_sim), float(np.corrcoef(fc[G['iu376']], fc_emp_u)[0, 1])])
    return acc / len(SEEDS)

def boost_budget_matched(gec, weight_mat, target_added_w):
    """Add up to the requested mass on targeted existing negative edges.

    Redistribute around saturated edges in proportion to the original weights.
    Pre-existing values below -0.15 and all non-target edges remain unchanged.
    If capacity is insufficient, return the achieved amount for auditing.
    """
    out = np.asarray(gec, dtype=np.float64).copy()
    weights = np.asarray(weight_mat, dtype=np.float64)
    if weights.shape != out.shape or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('Intervention weights must match GEC and be finite and nonnegative')
    if not np.isfinite(out).all() or not np.isfinite(target_added_w):
        raise ValueError('GEC and target budget must be finite')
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

def worker(payload):
    eid, age, sex, gec_comp, fc_emp, freqs, T_len = payload
    gec_comp = gec_comp.astype(np.float64)
    fc_emp_u = fc_emp.astype(np.float64)[G['iu376']]
    w_neg_tot = float(np.abs(gec_comp[gec_comp < 0.0]).sum())
    rows = [(eid, age, sex, 'Lifestyle_Healthy', 0.0, 0.0, *eval_gec(gec_comp, freqs, T_len, fc_emp_u), 0.0)]
    for d in DOSES[1:]:
        gec_b, added_w = boost_budget_matched(gec_comp, G['W_life_blk28'], d * w_neg_tot)
        rows.append((eid, age, sex, 'Lifestyle_Healthy', d, added_w, *eval_gec(gec_b, freqs, T_len, fc_emp_u), d * w_neg_tot))
    return rows

def main():
    t0 = time.time()
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '64'))
    cohort = {int(float(r['eid'])): (float(r['AgeAttend_2_0']), float(r['Sex_0_0']))
              for r in csv.DictReader(open(os.path.join(WORK_DIR, 'intervention_old200_eids.csv')))}
    target_eids = set(cohort.keys())

    am = np.load(os.path.join(WORK_DIR, 'atlas_meta_376.npz'), allow_pickle=True)
    yeo7 = am['yeo7'].astype(np.int32)
    net8 = np.concatenate([yeo7, np.full(16, 8, dtype=np.int32)])
    blk_masks = []
    for i in range(8):
        mi = (net8 == (i + 1))
        for j in range(i, 8):
            mj = (net8 == (j + 1))
            m = np.outer(mi, mj)
            if i == j: np.fill_diagonal(m, False)
            else: m = m | np.outer(mj, mi)
            blk_masks.append(m)
    ba = np.load(os.path.join(WORK_DIR, 'fc_brainage_model_36k.npz'), allow_pickle=True)
    lm = np.load(os.path.join(WORK_DIR, 'fig8_lifestyle_blk28_meta.npz'), allow_pickle=True)

    G['yeo7'] = yeo7; G['blk_masks'] = blk_masks
    G['iu360'] = np.triu_indices(360, 1); G['iu376'] = np.triu_indices(376, 1)
    G['ba_mean'] = ba['mean'].astype(np.float64); G['ba_scale'] = ba['scale'].astype(np.float64)
    G['ba_coef'] = ba['coef'].astype(np.float64); G['ba_intercept'] = float(ba['intercept'])
    G['W_life_blk28'] = lm['W_life_blk28'].astype(np.float64)

    found = {}
    for sp in sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*_results.npz'))):
        d = np.load(sp); eids = d['eids']
        hits = [i for i, e in enumerate(eids) if int(e) in target_eids]
        if not hits: continue
        gc = d['GEC_competitive']; fe = d['FC_empirical']
        for i in hits: found[int(eids[i])] = (gc[i].copy(), fe[i].copy())
        if len(found) == len(target_eids): break

    f_ctx = h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_glasser_ts_2_0.mat'), 'r')
    f_sub = h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat'), 'r')
    ctx_map = {int(e): i for i, e in enumerate(np.asarray(f_ctx['fMRI_Glasser_eID_2_0'][()]).ravel().astype(np.int64))}
    ctx_refs = f_ctx['fMRI_Glasser_TS_2_0'][()].ravel()
    sub_eids = np.asarray(f_sub['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
    sub_id_refs = f_sub['fMRI_Tian_Subcortex_ID'][()].ravel()
    sub_ts_refs = f_sub['fMRI_Tian_Subcortex_S1_TS'][()].ravel()

    payloads = []
    for e in sorted(found.keys()):
        if e not in ctx_map: continue
        tian_p = None
        for p in np.where(sub_eids == e)[0]:
            s = ''.join(chr(int(c)) for c in f_sub[sub_id_refs[p]][()].ravel())
            if s.startswith(f'{e}_') and s.endswith('_2_0'): tian_p = int(p); break
        if tian_p is None: continue
        tc = np.asarray(f_ctx[ctx_refs[ctx_map[e]]][()], dtype=np.float64).T
        ts_s = np.asarray(f_sub[sub_ts_refs[tian_p]][()], dtype=np.float64).T
        if tc.shape[0] != 360 and tc.shape[1] == 360: tc = tc.T
        if ts_s.shape[0] != 16 and ts_s.shape[1] == 16: ts_s = ts_s.T
        ts = np.vstack([tc, ts_s])
        payloads.append((e, cohort[e][0], cohort[e][1], found[e][0], found[e][1], extract_frequencies(ts), int(ts.shape[1])))
    f_ctx.close(); f_sub.close()
    print(f'Loaded {len(payloads)} subjects in {time.time()-t0:.1f}s. Running 1-strategy Lifestyle_Healthy (blk28)...')

    with mp.Pool(workers) as pool:
        nested = pool.map(worker, payloads, chunksize=4)
    all_rows = [r for sub in nested for r in sub]

    out_csv = os.path.join(WORK_DIR, 'fig8_lifestyle_blk28_200_budget_v2.csv')
    cols = ['eid','age','sex','strategy','dose','added_w','Seg_All','Seg_Assoc','FC_G1_SD','FC_G2_SD','FC_G1G2_Disp','D_FC','BrainAge_FC','Metastability','FC_Emp_Corr','target_added_w']
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(all_rows)
    print(f'DONE! Saved {len(all_rows)} rows to {out_csv} in {time.time()-t0:.1f}s.')

if __name__ == '__main__':
    main()
