#!/usr/bin/env python3
"""
Extract baseline (Inst-2) lag-1 FC (exact C++ Hopf definition) and regional peak
frequencies f_diff for the N = 2,494 repeat UKB cohort on Siyuan-1.
"""
import os, sys, csv, time, multiprocessing as mp
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, detrend

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
BASE = os.path.expanduser('~/WULab/Lifespan_GEC')
UKB  = os.path.expanduser('~/Data/UKBiobank')
WORK_DIR = os.path.join(BASE, 'validity_checks')

TR = 0.735
FILTER_LOW = 0.008
FILTER_HIGH = 0.09
NET_NAMES = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN']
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
    return f_peak

def compute_segregation(mat360, yeo7):
    m_pos = np.clip(mat360, 0.0, 0.9999)
    z = np.arctanh(m_pos)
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
            if k in (3, 4, 6, 7):
                assoc_segs.append(s)
    return float(np.mean(segs)) if segs else np.nan, float(np.mean(assoc_segs)) if assoc_segs else np.nan

def worker(payload):
    eid, ts = payload
    N, T = ts.shape
    # Exact C++ Hopf compute_lagged_FC (tau = 1)
    Xc = ts - ts.mean(axis=1, keepdims=True)
    sd = np.sqrt(np.sum(Xc * Xc, axis=1) / (T - 1))
    sd[sd < 1e-12] = 1.0
    fc_lag = ((Xc[:, :-1] @ Xc[:, 1:].T) / T) / np.outer(sd, sd)
    fc_lag = np.nan_to_num(fc_lag, nan=0.0)
    np.fill_diagonal(fc_lag, 0.0)

    lag_sym = 0.5 * (fc_lag + fc_lag.T)
    lag_asym = 0.5 * (fc_lag - fc_lag.T)

    iu = G['iu360']
    yeo7 = G['yeo7']
    row = {
        'eid': int(eid),
        'T_inst2': int(T),
        'lag1_ctx_mean': float(lag_sym[iu].mean()),
        'lag1_ctx_abs_mean': float(np.abs(lag_sym[iu]).mean()),
        'lag1_ctx_asym_abs_mean': float(np.abs(lag_asym[iu]).mean()),
    }
    lseg_all, lseg_assoc = compute_segregation(lag_sym, yeo7)
    row['lag1_seg_all'] = lseg_all
    row['lag1_seg_assoc'] = lseg_assoc

    for bname, bmask in G['blk28']:
        row[f'blk_{bname}_lag1_sym'] = float(lag_sym[bmask].mean())
        row[f'blk_{bname}_lag1_asym'] = float(np.abs(lag_asym[bmask]).mean())

    freqs = extract_frequencies(ts)
    row['f_ctx_mean'] = float(freqs.mean())
    row['f_ctx_sd'] = float(freqs.std())
    for k, nm in enumerate(NET_NAMES, 1):
        row[f'f_net_{nm}'] = float(freqs[yeo7 == k].mean())
    return row

def main():
    t0 = time.time()
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '64'))
    with open(os.path.join(WORK_DIR, 'repeat_2494_eids.csv')) as f:
        eids = [int(float(r['eid'])) for r in csv.DictReader(f)]
    print(f'Extracting Inst-2 lag-1 FC & frequencies for N={len(eids)} repeat subjects (workers={workers})...')

    am = np.load(os.path.join(WORK_DIR, 'atlas_meta_376.npz'), allow_pickle=True)
    yeo7 = am['yeo7'].astype(np.int32)
    G['yeo7'] = yeo7
    G['iu360'] = np.triu_indices(360, 1)
    blk28 = []
    for i in range(7):
        mi = (yeo7 == (i + 1))
        for j in range(i, 7):
            mj = (yeo7 == (j + 1))
            m = np.outer(mi, mj)
            if i == j:
                np.fill_diagonal(m, False)
            else:
                m = m | np.outer(mj, mi)
            blk28.append((f'{NET_NAMES[i]}_{NET_NAMES[j]}', m))
    G['blk28'] = blk28

    f_ctx = h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_glasser_ts_2_0.mat'), 'r')
    ctx_eids = np.asarray(f_ctx['fMRI_Glasser_eID_2_0'][()]).ravel().astype(np.int64)
    ctx_refs = f_ctx['fMRI_Glasser_TS_2_0'][()].ravel()
    ctx_map = {int(e): i for i, e in enumerate(ctx_eids)}

    payloads = []
    for e in eids:
        if e not in ctx_map:
            continue
        ts = np.asarray(f_ctx[ctx_refs[ctx_map[e]]][()], dtype=np.float64).T
        if ts.shape[0] != 360 and ts.shape[1] == 360:
            ts = ts.T
        if ts.shape[0] == 360 and np.all(np.isfinite(ts)):
            payloads.append((e, ts))
    f_ctx.close()
    print(f'Loaded {len(payloads)}/{len(eids)} cortical TS in {time.time()-t0:.1f}s.')

    with mp.Pool(workers) as pool:
        rows = pool.map(worker, payloads, chunksize=8)

    out_csv = os.path.join(WORK_DIR, 'repeat2494_lag1_freq_inst2.csv')
    cols = list(rows[0].keys())
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f'Saved {len(rows)} rows to {out_csv} in {time.time()-t0:.1f}s.')

if __name__ == '__main__':
    main()
