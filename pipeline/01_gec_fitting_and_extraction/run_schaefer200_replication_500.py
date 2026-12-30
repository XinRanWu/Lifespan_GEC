#!/usr/bin/env python3
"""
Schaefer-200 + Tian-S16 (216-node) Parcellation Sensitivity Replication on Siyuan-1 (N = 500).
Runs BOTH Cooperative-only and Competitive+Cooperative Hopf GEC models using exact production
hyperparameters, with strict Inst-2 3-modality string-ID alignment and streaming CSV flush.
"""
import os, sys, csv, time, multiprocessing as mp
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, detrend, hilbert

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
BASE = os.path.expanduser('~/WULab/Lifespan_GEC')
UKB  = os.path.expanduser('~/Data/UKBiobank')
WORK_DIR = os.path.join(BASE, 'schaefer200_rep')
sys.path.insert(0, BASE)
import hopf

# Exact production hyperparameters matching Glasser-376
TR = 0.735; FILTER_LOW = 0.008; FILTER_HIGH = 0.09
LR_FC = 0.001; LR_FC_TAU = 0.0001; MAX_C = 0.15; MAX_ITER = 2000
CONV_THR = 0.0005; SIGMA = 0.001; A_PARAM = -0.02; TAU = 1
ALPHA_L1 = 0.0002; MAX_PATIENCE = 0; MATLAB_BURNIN = 0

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

def worker(payload):
    eid, sc, ts = payload
    t0 = time.time()
    sc = np.ascontiguousarray(sc, dtype=np.float64)
    ts = np.ascontiguousarray(ts, dtype=np.float64)
    freqs = extract_frequencies(ts)
    meta_emp = compute_metastability(ts)

    gec_coop, r_coop, _, bold_coop_flat, t_coop, conv_coop = hopf.optimize(
        ts, sc, freqs, TR, 1, MATLAB_BURNIN,
        LR_FC, LR_FC_TAU, MAX_C, MAX_ITER, CONV_THR, SIGMA, A_PARAM, TAU, ALPHA_L1, MAX_PATIENCE
    )
    gec_comp, r_comp, _, bold_comp_flat, t_comp, conv_comp = hopf.optimize(
        ts, sc, freqs, TR, 0, MATLAB_BURNIN,
        LR_FC, LR_FC_TAU, MAX_C, MAX_ITER, CONV_THR, SIGMA, A_PARAM, TAU, ALPHA_L1, MAX_PATIENCE
    )
    gc = np.asarray(gec_comp, dtype=np.float64)
    gp = np.asarray(gec_coop, dtype=np.float64)
    bc = np.asarray(bold_comp_flat, dtype=np.float64).reshape(ts.shape)
    bp = np.asarray(bold_coop_flat, dtype=np.float64).reshape(ts.shape)

    # 200-node cortical block (off-diagonal denominator = 200 * 199)
    ctx_c = gc[:200, :200].copy(); np.fill_diagonal(ctx_c, 0.0)
    ctx_p = gp[:200, :200].copy(); np.fill_diagonal(ctx_p, 0.0)
    denom = 200.0 * 199.0

    nz = sc[sc > 0]
    return {
        'eid': int(eid),
        'r_comp': float(r_comp),
        'r_coop': float(r_coop),
        'delta_r': float(r_comp - r_coop),
        'converged_comp': int(bool(conv_comp)),
        'converged_coop': int(bool(conv_coop)),
        'Cortex_Comp_W_thr0':    float((-ctx_c[ctx_c < 0.0]).sum() / denom),
        'Cortex_Comp_W':         float((-ctx_c[ctx_c < -0.0002]).sum() / denom),
        'Cortex_Comp_W_thr0005': float((-ctx_c[ctx_c < -0.0005]).sum() / denom),
        'Coop_Control_W':        float((ctx_c[ctx_c > 0.0002]).sum() / denom),
        'CoopModel_W':           float((ctx_p[ctx_p > 0.0002]).sum() / denom),
        'sc_nnz': int(nz.size // 2),
        'sc_max': float(sc.max()),
        'meta_emp': round(meta_emp, 6),
        'meta_comp': round(compute_metastability(bc), 6),
        'meta_coop': round(compute_metastability(bp), 6),
        'time_s': round(time.time() - t0, 2),
    }

def find_inst2_idx(f_h5, eid_arr, id_refs, eid):
    pos = np.where(eid_arr == eid)[0]
    for p in pos:
        s = ''.join(chr(int(c)) for c in f_h5[id_refs[p]][()].ravel())
        if s.startswith(f'{eid}_') and s.endswith('_2_0'):
            return int(p)
    return None

def main():
    t0 = time.time()
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '64'))
    eids = [int(float(r['eid'])) for r in csv.DictReader(open(os.path.join(WORK_DIR, 'schaefer200_500_eids.csv')))]
    print(f'Schaefer-200 + Tian-S16 Replication: target N={len(eids)}, workers={workers}')

    f_dmri = h5py.File(os.path.join(UKB, 'dMRI/ukb_Scheafer7n200p+s1_tract.mat'), 'r')
    f_ctx  = h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Scheafer7n200p_ts.mat'), 'r')
    f_sub  = h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat'), 'r')

    d_ids  = f_dmri['dMRI_Scheafer7n_S1_ID'][()].ravel()
    d_refs = f_dmri['connectome_sift2_fbc_10M'][()].ravel()
    # Build exact Inst-2 lookup from basename of d_ids (since dMRI_Scheafer7n_S1_eID is NaN)
    d_map = {}
    for p, ref in enumerate(d_ids):
        s = ''.join(chr(int(c)) for c in f_dmri[ref][()].ravel()).strip()
        bn = os.path.basename(s)
        if bn.endswith('_2_0'):
            try:
                d_map[int(bn.split('_')[0])] = p
            except ValueError:
                pass
    print(f'Indexed {len(d_map)} Inst-2 dMRI Schaefer-200 subjects in {time.time()-t0:.1f}s.')

    c_eids = np.asarray(f_ctx['fMRI_Scheafer_eID'][()]).ravel()
    c_ids  = f_ctx['fMRI_Scheafer_ID'][()].ravel()
    c_refs = f_ctx['fMRI_Scheafer7n200p_TS'][()].ravel()

    s_eids = np.asarray(f_sub['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
    s_ids  = f_sub['fMRI_Tian_Subcortex_ID'][()].ravel()
    s_refs = f_sub['fMRI_Tian_Subcortex_S1_TS'][()].ravel()

    payloads = []
    for e in eids:
        dp = d_map.get(e, None)
        cp = find_inst2_idx(f_ctx,  c_eids, c_ids, e)
        sp = find_inst2_idx(f_sub,  s_eids, s_ids, e)
        if dp is None or cp is None or sp is None:
            continue
        sc = np.asarray(f_dmri[d_refs[dp]][()], dtype=np.float64).T
        sc = 0.5 * (sc + sc.T); np.fill_diagonal(sc, 0.0)
        tc = np.asarray(f_ctx[c_refs[cp]][()], dtype=np.float64).T
        ts_s = np.asarray(f_sub[s_refs[sp]][()], dtype=np.float64).T
        if tc.shape[0] != 200 and tc.shape[1] == 200: tc = tc.T
        if ts_s.shape[0] != 16 and ts_s.shape[1] == 16: ts_s = ts_s.T
        if sc.shape != (216, 216) or tc.shape[0] != 200 or ts_s.shape[0] != 16 or tc.shape[1] != ts_s.shape[1]:
            continue
        ts = np.vstack([tc, ts_s])
        if np.all(np.isfinite(sc)) and np.all(np.isfinite(ts)) and np.count_nonzero(sc) > 0:
            payloads.append((e, sc, ts))
    f_dmri.close(); f_ctx.close(); f_sub.close()
    print(f'Aligned & loaded {len(payloads)}/{len(eids)} subjects in {time.time()-t0:.1f}s. Running pool...')

    out_csv = os.path.join(WORK_DIR, 'schaefer200_500_results.csv')
    done = 0
    with open(out_csv, 'w', newline='') as f:
        w = None
        with mp.Pool(workers) as pool:
            for row in pool.imap_unordered(worker, payloads, chunksize=2):
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row.keys()))
                    w.writeheader()
                w.writerow(row); f.flush()
                done += 1
                if done % 50 == 0 or done == len(payloads):
                    print(f'[Schaefer200] {done}/{len(payloads)} done ({time.time()-t0:.1f}s)')
    print(f'DONE! Saved {done} rows to {out_csv} in {time.time()-t0:.1f}s.')

if __name__ == '__main__':
    main()
