#!/usr/bin/env python3
"""
Figure 8: Individualized Virtual Intervention & Rejuvenation on Older UKB Brains (N = 200, Age 70-81).
Strategies target Delta|W| = dose * |W_neg_total|, for dose in
[0.0, 0.075, 0.15, 0.225, 0.30]. Saturated edges can make the target
unreachable; both the requested and achieved budgets are saved.

6 targeted strategies (restricted to existing competitive edges W_ij < 0):
  1. Global_Boost      : Uniform boost across all competitive edges (whole-brain reference)
  2. TMS_AssocHub      : Concentrated on competitive edges incident to 26 dlPFC/dmPFC/PCC/MI hubs
  3. TMS_SensoryCtrl   : Concentrated on competitive edges incident to 16 V1/V2/V3/M1/S1 sensory ROIs
  4. PET_a4b2          : Weighted by Glasser-360 nicotinic ACh receptor (alpha4beta2) PET density
  5. PET_SpinNull      : Weighted by permuted spatial control map
  6. Lifestyle_Healthy : Weighted by 36,521-subject empirical Healthy Lifestyle competitive GEC map

Computes all 9 readouts (Seg_All, Seg_Assoc, FC_G1_SD, FC_G2_SD, FC_G1G2_Disp, D_FC, BrainAge_FC,
Metastability, FC_Emp_Corr) averaged over 2 CRN seeds, with incremental CSV flushing.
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

TR = 0.735
FILTER_LOW = 0.008
FILTER_HIGH = 0.09
SIGMA = 0.001
A_PARAM = -0.02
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
    if np.any(f_peak == 0):
        f_peak[f_peak == 0] = np.mean(f_peak[f_peak > 0])
    return np.ascontiguousarray(f_peak, dtype=np.float64)

def compute_metastability(ts):
    fnq = 1.0 / (2.0 * TR)
    b, a = butter(2, [FILTER_LOW / fnq, FILTER_HIGH / fnq], btype='band')
    ts_f = filtfilt(b, a, ts, axis=1)
    phases = np.angle(hilbert(ts_f, axis=1))[:, 10:-10]
    kop = np.abs(np.mean(np.exp(1j * phases), axis=0))
    return float(np.std(kop))

def compute_segregation(fc360, yeo7):
    fc_pos = np.clip(fc360, 0.0, 0.9999)
    z = np.arctanh(fc_pos)
    np.fill_diagonal(z, 0.0)
    segs, assoc_segs = [], []
    for k in range(1, 8):
        in_m = (yeo7 == k); out_m = ~in_m
        sub_w = z[np.ix_(in_m, in_m)]
        iu = np.triu_indices(sub_w.shape[0], 1)
        zw = sub_w[iu].mean()
        zb = z[np.ix_(in_m, out_m)].mean()
        if zw > 1e-8:
            s = (zw - zb) / zw
            segs.append(s)
            if k in (3, 4, 6, 7): assoc_segs.append(s)
    return float(np.mean(segs)) if segs else np.nan, float(np.mean(assoc_segs)) if assoc_segs else np.nan

def compute_gradients_and_dfc(fc360):
    fc = fc360.copy().astype(np.float64)
    np.fill_diagonal(fc, 1.0)
    ev_pos = np.maximum(np.linalg.eigvalsh(fc), 0.0)
    d_fc = float((ev_pos.sum() ** 2) / max(np.sum(ev_pos ** 2), 1e-12))

    W = fc360.copy().astype(np.float64)
    np.fill_diagonal(W, 0.0)
    W[W < np.percentile(W, 90.0, axis=1, keepdims=True)] = 0.0
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    Wn = W / norms
    aff = np.clip(Wn @ Wn.T, 0.0, None)
    d = np.maximum(aff.sum(axis=1), 1e-12)
    d_inv_a = np.power(d, -0.5)
    aff_a = (aff * d_inv_a[:, None]) * d_inv_a[None, :]
    d2 = np.maximum(aff_a.sum(axis=1), 1e-12)
    d2_inv_sqrt = np.power(d2, -0.5)
    M = (aff_a * d2_inv_sqrt[:, None]) * d2_inv_sqrt[None, :]
    ev_m, evec_m = np.linalg.eigh(M)
    lam1 = float(max(ev_m[-2], 0.0))
    lam2 = float(max(ev_m[-3], 0.0))
    g1 = evec_m[:, -2] * d2_inv_sqrt * lam1
    g2 = evec_m[:, -3] * d2_inv_sqrt * lam2
    g1_sd = float(np.std(g1))
    g2_sd = float(np.std(g2))
    g12_disp = float(np.mean(np.sqrt((g1 - g1.mean())**2 + (g2 - g2.mean())**2)))
    return g1_sd, g2_sd, g12_disp, d_fc

def score_fc_brainage(fc376, seg_all, seg_assoc):
    feats = np.empty(41, dtype=np.float64)
    for k, bm in enumerate(G['blk_masks']):
        feats[k] = float(fc376[bm].mean())
    fe_u = fc376[:360, :360][G['iu360']]
    feats[36] = float(fc376[G['iu376']].mean())
    feats[37] = seg_all
    feats[38] = seg_assoc
    feats[39] = float(np.maximum(fe_u, 0.0).mean())
    feats[40] = float(np.maximum(-fe_u, 0.0).mean())
    z = (feats - G['ba_mean']) / G['ba_scale']
    return float(np.dot(z, G['ba_coef']) + G['ba_intercept'])

def eval_gec(gec_mat, freqs, T_len, fc_emp_u):
    gec_c = np.ascontiguousarray(gec_mat, dtype=np.float64)
    acc = np.zeros(9, dtype=np.float64)
    for sd in SEEDS:
        ts_sim = np.asarray(hopf.simulate(gec_c, freqs, T_len, TR, SIGMA, A_PARAM, 1, sd), dtype=np.float64)
        fc = np.nan_to_num(np.corrcoef(ts_sim), nan=0.0)
        np.fill_diagonal(fc, 0.0)
        seg_all, seg_assoc = compute_segregation(fc[:360, :360], G['yeo7'])
        g1_sd, g2_sd, g12_disp, d_fc = compute_gradients_and_dfc(fc[:360, :360])
        ba_fc = score_fc_brainage(fc, seg_all, seg_assoc)
        meta  = compute_metastability(ts_sim)
        r_emp = float(np.corrcoef(fc[G['iu376']], fc_emp_u)[0, 1])
        acc += np.array([seg_all, seg_assoc, g1_sd, g2_sd, g12_disp, d_fc, ba_fc, meta, r_emp])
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

def worker_one_subject(payload):
    eid, age, sex, gec_comp, fc_emp, freqs, T_len = payload
    gec_comp = gec_comp.astype(np.float64)
    fc_emp_u = fc_emp.astype(np.float64)[G['iu376']]
    w_neg_tot = float(np.abs(gec_comp[gec_comp < 0.0]).sum())

    base_met = eval_gec(gec_comp, freqs, T_len, fc_emp_u)
    rows = []
    strategies = [
        ('Global_Boost',      G['W_global']),
        ('TMS_AssocHub',      G['W_tms_hub']),
        ('TMS_SensoryCtrl',   G['W_tms_sens']),
        ('PET_a4b2',          G['W_a4b2']),
        ('PET_SpinNull',      G['W_a4b2_ctrl']),
        ('Lifestyle_Healthy', G['W_life']),
    ]
    for sname, wmat in strategies:
        rows.append((eid, age, sex, sname, 0.0, 0.0, *base_met, 0.0))
        for d in DOSES[1:]:
            gec_b, added_w = boost_budget_matched(gec_comp, wmat, d * w_neg_tot)
            met = eval_gec(gec_b, freqs, T_len, fc_emp_u)
            rows.append((eid, age, sex, sname, d, added_w, *met, d * w_neg_tot))
    return rows

def main():
    t0 = time.time()
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '64'))

    cohort = {}
    with open(os.path.join(WORK_DIR, 'intervention_old200_eids.csv')) as f:
        for r in csv.DictReader(f):
            cohort[int(float(r['eid']))] = (float(r['AgeAttend_2_0']), float(r['Sex_0_0']))
    target_eids = set(cohort.keys())
    print(f'Figure 8 Older-Brain Intervention: N = {len(target_eids)}, workers = {workers}')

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
    im = np.load(os.path.join(WORK_DIR, 'fig8_intervention_meta.npz'), allow_pickle=True)

    G['yeo7'] = yeo7; G['blk_masks'] = blk_masks
    G['iu360'] = np.triu_indices(360, 1); G['iu376'] = np.triu_indices(376, 1)
    G['ba_mean'] = ba['mean'].astype(np.float64); G['ba_scale'] = ba['scale'].astype(np.float64)
    G['ba_coef'] = ba['coef'].astype(np.float64); G['ba_intercept'] = float(ba['intercept'])

    # Build 376x376 spatial weight matrices for all 6 strategies
    W_global = np.ones((376, 376), dtype=np.float64); np.fill_diagonal(W_global, 0.0)

    def edge_from_node_mask(mask360):
        # Restrict to cortical-cortical edges (360x360) to match PET/Lifestyle spatial scope
        m376 = np.zeros(376, dtype=bool); m376[:360] = mask360
        ctx376 = np.zeros(376, dtype=bool); ctx376[:360] = True
        W = ((np.outer(m376, ctx376) | np.outer(ctx376, m376))).astype(np.float64)
        np.fill_diagonal(W, 0.0)
        return W

    def edge_from_node_weights(w360):
        w376 = np.zeros(376, dtype=np.float64); w376[:360] = w360
        W = 0.5 * (w376[:, None] + w376[None, :])
        W[360:, :] = 0.0; W[:, 360:] = 0.0
        np.fill_diagonal(W, 0.0)
        return W

    G['W_global']    = W_global
    G['W_tms_hub']   = edge_from_node_mask(im['tms_hub_mask'])
    G['W_tms_sens']  = edge_from_node_mask(im['sens_ctrl_mask'])
    G['W_a4b2']      = edge_from_node_weights(im['a4b2_w'])
    G['W_a4b2_ctrl'] = edge_from_node_weights(im['a4b2_ctrl'])
    # Prefer upgraded 5-domain 28-block Lifestyle matrix when available
    blk28_fp = os.path.join(WORK_DIR, 'fig8_lifestyle_blk28_meta.npz')
    if os.path.exists(blk28_fp):
        G['W_life'] = np.load(blk28_fp, allow_pickle=True)['W_life_blk28'].astype(np.float64)
        print('Loaded upgraded 28-block Healthy Lifestyle matrix (W_life_blk28).')
    else:
        G['W_life'] = edge_from_node_weights(im['life_w'])

    # Load GEC_comp & FC_emp for 200 older brains from Inst2 shards
    found = {}
    for sp in sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*_results.npz'))):
        d = np.load(sp)
        eids = d['eids']
        hits = [i for i, e in enumerate(eids) if int(e) in target_eids]
        if not hits: continue
        gc = d['GEC_competitive']; fe = d['FC_empirical']
        for i in hits:
            found[int(eids[i])] = (gc[i].copy(), fe[i].copy())
        if len(found) == len(target_eids): break
    print(f'Loaded GEC matrices for {len(found)}/{len(target_eids)} older subjects in {time.time()-t0:.1f}s.')

    f_ctx = h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_glasser_ts_2_0.mat'), 'r')
    f_sub = h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat'), 'r')
    ctx_eids = np.asarray(f_ctx['fMRI_Glasser_eID_2_0'][()]).ravel().astype(np.int64)
    ctx_refs = f_ctx['fMRI_Glasser_TS_2_0'][()].ravel()
    ctx_map  = {int(e): i for i, e in enumerate(ctx_eids)}
    sub_eids    = np.asarray(f_sub['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
    sub_id_refs = f_sub['fMRI_Tian_Subcortex_ID'][()].ravel()
    sub_ts_refs = f_sub['fMRI_Tian_Subcortex_S1_TS'][()].ravel()

    payloads = []
    for eid in sorted(found.keys()):
        gc, fe = found[eid]
        age, sex = cohort[eid]
        ts_c = np.asarray(f_ctx[ctx_refs[ctx_map[eid]]][()], dtype=np.float64)
        if ts_c.shape[0] != 360 and ts_c.shape[1] == 360: ts_c = ts_c.T
        pos = np.where(sub_eids == eid)[0]
        ts_s = None
        for p in pos:
            id_str = ''.join(chr(int(c)) for c in f_sub[sub_id_refs[p]][()].ravel())
            if id_str.startswith(f'{eid}_') and id_str.endswith('_2_0'):
                ts_s = np.asarray(f_sub[sub_ts_refs[p]][()], dtype=np.float64)
                if ts_s.shape[0] != 16 and ts_s.shape[1] == 16: ts_s = ts_s.T
                break
        if ts_s is None: continue
        ts = np.vstack([ts_c, ts_s])
        freqs = extract_frequencies(ts)
        payloads.append((eid, age, sex, gc, fe, freqs, int(ts.shape[1])))
    f_ctx.close(); f_sub.close()
    print(f'Prepared {len(payloads)} payloads in {time.time()-t0:.1f}s. Running CRN virtual intervention on {workers} cores...')

    t_sim = time.time()
    out_csv = os.path.join(WORK_DIR, 'fig8_intervention200_results_budget_v2.csv')
    hdr = ['eid', 'age', 'sex', 'strategy', 'dose', 'added_w',
           'Seg_All', 'Seg_Assoc', 'FC_G1_SD', 'FC_G2_SD', 'FC_G1G2_Disp', 'D_FC', 'BrainAge_FC', 'Metastability', 'FC_Emp_Corr', 'target_added_w']
    n_rows = 0
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr)
        with mp.Pool(processes=workers) as pool:
            for idx_done, res_rows in enumerate(pool.imap_unordered(worker_one_subject, payloads, chunksize=1), 1):
                w.writerows(res_rows); n_rows += len(res_rows)
                if idx_done % 25 == 0 or idx_done == 1 or idx_done == len(payloads):
                    f.flush()
                    el = time.time() - t_sim
                    print(f'  Progress: {idx_done}/{len(payloads)} subjects ({el:.1f}s elapsed, {el/idx_done*(len(payloads)-idx_done):.1f}s ETA)')
    print(f'DONE! Saved {n_rows} rows to {out_csv} (total {time.time()-t0:.1f}s).')

if __name__ == '__main__':
    main()
