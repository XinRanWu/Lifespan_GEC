#!/usr/bin/env python3
"""
Full-Cohort Production Runner for UKB 376-node (Glasser-360 + Tian S1) SIFT2 FBC GEC.
Runs BOTH models (Cooperative-only + Competitive+Cooperative) via direct C++ hopf.optimize.

Key guarantees:
  1. Strict 3-modality alignment: matches numeric eID in dMRI_FBC & Glasser_TS AND verifies
     exact string ID in Tian_Subcortex_TS (f'{eid}_*_{inst}_0').
  2. Pre-optimization integrity assertions (SC 376x376 finite/non-negative/non-zero;
     BOLD 376xT finite/non-constant; matching T across cortex & subcortex).
  3. Fault-tolerant error reporting: failed/skipped subjects never crash the shard; all
     issues are logged to shard_XXXX_errors.csv.
  4. Compact float32 storage: saves GEC_competitive, GEC_cooperative, FC_empirical,
     FC_sim_competitive, FC_sim_cooperative (~1.5 MB/subject, no bulky BOLD timeseries)
     plus scalar metastability & fit QC in shard_XXXX_qc.csv.
  5. Atomic writes & automatic resume if shard_XXXX_results.npz already exists.
"""
import os, sys, csv, time, argparse, multiprocessing as mp
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, detrend, hilbert

BASE = os.path.expanduser('~/WULab/Lifespan_GEC')
UKB  = os.path.expanduser('~/Data/UKBiobank')
sys.path.insert(0, BASE)
import hopf

# Exact hyperparameters matching fbc_pilot_config.json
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
    G = np.exp(-0.5 * ((grid[:, None] - grid[None, :]) / (0.01 / df)) ** 2)
    G /= G.sum(axis=1, keepdims=True)
    f_peak = freqs[np.argmax(pw @ G.T, axis=1)]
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

def process_one_subject(payload):
    """Run dual-model GEC optimization on pre-extracted & validated (eid, inst, tian_id, SC, TS)."""
    eid, inst, tian_id, sc, ts = payload
    try:
        sc = np.ascontiguousarray(sc, dtype=np.float64)
        ts = np.ascontiguousarray(ts, dtype=np.float64)
        freqs = extract_frequencies(ts)
        fc_emp = np.corrcoef(ts)
        fc_emp = np.nan_to_num(fc_emp, nan=0.0)
        np.fill_diagonal(fc_emp, 0.0)
        meta_emp = compute_metastability(ts)

        # 1. Cooperative-only model (cooperative_only = 1)
        gec_coop, r_coop, fcs_coop, bold_coop_flat, t_coop, conv_coop = hopf.optimize(
            ts, sc, freqs, TR, 1, MATLAB_BURNIN,
            LR_FC, LR_FC_TAU, MAX_C, MAX_ITER, CONV_THR, SIGMA, A_PARAM, TAU, ALPHA_L1, MAX_PATIENCE
        )
        bold_coop = np.asarray(bold_coop_flat, dtype=np.float64).reshape(ts.shape)
        meta_coop = compute_metastability(bold_coop)

        # 2. Competitive + Cooperative model (cooperative_only = 0)
        gec_comp, r_comp, fcs_comp, bold_comp_flat, t_comp, conv_comp = hopf.optimize(
            ts, sc, freqs, TR, 0, MATLAB_BURNIN,
            LR_FC, LR_FC_TAU, MAX_C, MAX_ITER, CONV_THR, SIGMA, A_PARAM, TAU, ALPHA_L1, MAX_PATIENCE
        )
        bold_comp = np.asarray(bold_comp_flat, dtype=np.float64).reshape(ts.shape)
        meta_comp = compute_metastability(bold_comp)

        if not (np.isfinite(r_comp) and np.isfinite(r_coop) and np.all(np.isfinite(gec_comp)) and np.all(np.isfinite(gec_coop))):
            return ('err', eid, inst, 'optimize', 'NonFiniteOutput', f'r_comp={r_comp}, r_coop={r_coop}')

        nz = sc[sc > 0]
        iu = np.triu_indices(376, 1)
        qc_row = {
            'eid': int(eid), 'instance': int(inst), 'tian_id_verified': tian_id,
            'T': int(ts.shape[1]),
            'r_comp': float(r_comp), 'r_coop': float(r_coop),
            'converged_comp': int(bool(conv_comp)), 'converged_coop': int(bool(conv_coop)),
            'time_comp_s': round(float(t_comp), 2), 'time_coop_s': round(float(t_coop), 2),
            'meta_emp': round(meta_emp, 6), 'meta_comp': round(meta_comp, 6), 'meta_coop': round(meta_coop, 6),
            'sc_nnz': int(nz.size // 2), 'sc_mean': round(float(nz.mean()), 6), 'sc_max': round(float(sc.max()), 6),
            'global_fc_emp': round(float(fc_emp[iu].mean()), 6),
            'global_fc_comp': round(float(np.asarray(fcs_comp)[iu].mean()), 6),
            'global_fc_coop': round(float(np.asarray(fcs_coop)[iu].mean()), 6),
        }
        return ('ok', int(eid),
                np.asarray(gec_comp, dtype=np.float32),
                np.asarray(gec_coop, dtype=np.float32),
                fc_emp.astype(np.float32),
                np.asarray(fcs_comp, dtype=np.float32),
                np.asarray(fcs_coop, dtype=np.float32),
                qc_row)
    except Exception as ex:
        return ('err', int(eid), int(inst), 'optimize', type(ex).__name__, str(ex)[:200])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--instance', type=int, choices=[2, 3], required=True)
    ap.add_argument('--cohort_csv', type=str, required=True)
    ap.add_argument('--out_dir', type=str, required=True)
    ap.add_argument('--shard_id', type=int, required=True)
    ap.add_argument('--shard_size', type=int, default=250)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '32')))
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f'shard_{args.shard_id:04d}'
    res_path = os.path.join(args.out_dir, f'{tag}_results.npz')
    qc_path  = os.path.join(args.out_dir, f'{tag}_qc.csv')
    err_path = os.path.join(args.out_dir, f'{tag}_errors.csv')

    if os.path.exists(res_path) and os.path.exists(qc_path):
        print(f'[{tag}] Already completed ({res_path}), skipping.')
        return

    with open(args.cohort_csv) as f:
        all_eids = [int(float(r['eid'])) for r in csv.DictReader(f)]
    start = args.shard_id * args.shard_size
    end = min(len(all_eids), start + args.shard_size)
    if start >= len(all_eids):
        print(f'[{tag}] Start index {start} >= cohort size {len(all_eids)}, nothing to do.')
        return
    shard_eids = all_eids[start:end]
    inst = args.instance
    suffix = f'_{inst}_0'
    print(f'[{tag}] Instance {inst}: loading {len(shard_eids)} subjects (rows {start}..{end-1}) with {args.workers} workers...')

    # Open HDF5 files once in main process (safe & fast, avoids concurrent HDF5 locks across workers)
    dmri_fp = os.path.join(UKB, f'dMRI/ukb_glasser+s1_tract_{inst}_0_sift2_fbc.mat')
    ctx_fp  = os.path.join(UKB, f'fMRI/BOLD/ukb_glasser_ts_{inst}_0.mat')
    sub_fp  = os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat')

    f_dmri = h5py.File(dmri_fp, 'r')
    f_ctx  = h5py.File(ctx_fp, 'r')
    f_sub  = h5py.File(sub_fp, 'r')

    dmri_eids = np.asarray(f_dmri[f'dMRI_Glasser_S1_eID_{inst}_0'][()]).ravel().astype(np.int64)
    dmri_refs = f_dmri[f'connectome_sift2_fbc_10M_{inst}_0'][()].ravel()
    dmri_map  = {int(e): i for i, e in enumerate(dmri_eids)}

    ctx_eids = np.asarray(f_ctx[f'fMRI_Glasser_eID_{inst}_0'][()]).ravel().astype(np.int64)
    ctx_refs = f_ctx[f'fMRI_Glasser_TS_{inst}_0'][()].ravel()
    ctx_map  = {int(e): i for i, e in enumerate(ctx_eids)}

    sub_eids    = np.asarray(f_sub['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
    sub_id_refs = f_sub['fMRI_Tian_Subcortex_ID'][()].ravel()
    sub_ts_refs = f_sub['fMRI_Tian_Subcortex_S1_TS'][()].ravel()

    payloads = []
    errors = []
    for e in shard_eids:
        if e not in dmri_map:
            errors.append({'eid': e, 'instance': inst, 'stage': 'align', 'error_type': 'MissingDMRI', 'detail': f'Not in dMRI_{inst}_0'})
            continue
        if e not in ctx_map:
            errors.append({'eid': e, 'instance': inst, 'stage': 'align', 'error_type': 'MissingGlasserTS', 'detail': f'Not in Glasser_TS_{inst}_0'})
            continue
        pos = np.where(sub_eids == e)[0]
        tian_p, tian_id = None, None
        for p in pos:
            id_str = ''.join(chr(int(c)) for c in f_sub[sub_id_refs[p]][()].ravel())
            if id_str.startswith(f'{e}_') and id_str.endswith(suffix):
                tian_p, tian_id = int(p), id_str
                break
        if tian_p is None:
            errors.append({'eid': e, 'instance': inst, 'stage': 'align', 'error_type': 'MissingTianTS', 'detail': f'No {e}_*{suffix} in Tian'})
            continue

        try:
            sc = np.asarray(f_dmri[dmri_refs[dmri_map[e]]][()], dtype=np.float64).T
            sc = 0.5 * (sc + sc.T)
            np.fill_diagonal(sc, 0.0)
            if sc.shape != (376, 376) or not np.all(np.isfinite(sc)) or np.any(sc < 0) or np.count_nonzero(sc) == 0:
                errors.append({'eid': e, 'instance': inst, 'stage': 'validate_sc', 'error_type': 'InvalidSC', 'detail': f'shape={sc.shape}, nnz={np.count_nonzero(sc)}'})
                continue

            ts_ctx = np.asarray(f_ctx[ctx_refs[ctx_map[e]]][()], dtype=np.float64).T
            ts_sub = np.asarray(f_sub[sub_ts_refs[tian_p]][()], dtype=np.float64).T
            if ts_ctx.shape[0] != 360 and ts_ctx.shape[1] == 360: ts_ctx = ts_ctx.T
            if ts_sub.shape[0] != 16  and ts_sub.shape[1] == 16:  ts_sub = ts_sub.T
            if ts_ctx.shape[0] != 360 or ts_sub.shape[0] != 16 or ts_ctx.shape[1] != ts_sub.shape[1]:
                errors.append({'eid': e, 'instance': inst, 'stage': 'validate_bold', 'error_type': 'ShapeMismatch', 'detail': f'ctx={ts_ctx.shape}, sub={ts_sub.shape}'})
                continue

            ts_all = np.vstack([ts_ctx, ts_sub])
            if not np.all(np.isfinite(ts_all)) or np.any(ts_all.std(axis=1) == 0):
                n_zero = int(np.sum(ts_all.std(axis=1) == 0))
                errors.append({'eid': e, 'instance': inst, 'stage': 'validate_bold', 'error_type': 'NaNOrZeroStdROI', 'detail': f'zero_std_rois={n_zero}'})
                continue

            payloads.append((e, inst, tian_id, sc.astype(np.float32), ts_all.astype(np.float32)))
        except Exception as ex:
            errors.append({'eid': e, 'instance': inst, 'stage': 'extract', 'error_type': type(ex).__name__, 'detail': str(ex)[:200]})

    f_dmri.close(); f_ctx.close(); f_sub.close()
    print(f'[{tag}] Aligned & validated {len(payloads)}/{len(shard_eids)} subjects ({len(errors)} pre-skipped) in {time.time()-t0:.1f}s. Running dual-model C++ Hopf...')

    t1 = time.time()
    n_w = min(max(1, len(payloads)), args.workers)
    with mp.Pool(n_w) as pool:
        results = pool.map(process_one_subject, payloads)

    ok_eids, gec_c_l, gec_p_l, fc_e_l, fcs_c_l, fcs_p_l, qc_rows = [], [], [], [], [], [], []
    for r in results:
        if r[0] == 'ok':
            ok_eids.append(r[1]); gec_c_l.append(r[2]); gec_p_l.append(r[3])
            fc_e_l.append(r[4]); fcs_c_l.append(r[5]); fcs_p_l.append(r[6]); qc_rows.append(r[7])
        else:
            errors.append({'eid': r[1], 'instance': r[2], 'stage': r[3], 'error_type': r[4], 'detail': r[5]})

    # Atomic save of NPZ
    if ok_eids:
        tmp_npz = res_path + '.tmp.npz'
        np.savez_compressed(
            tmp_npz,
            eids=np.array(ok_eids, dtype=np.int64),
            GEC_competitive=np.stack(gec_c_l, axis=0),
            GEC_cooperative=np.stack(gec_p_l, axis=0),
            FC_empirical=np.stack(fc_e_l, axis=0),
            FC_sim_competitive=np.stack(fcs_c_l, axis=0),
            FC_sim_cooperative=np.stack(fcs_p_l, axis=0),
        )
        os.replace(tmp_npz, res_path)
        with open(qc_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(qc_rows[0].keys()))
            w.writeheader(); w.writerows(qc_rows)

    with open(err_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['eid', 'instance', 'stage', 'error_type', 'detail'])
        w.writeheader(); w.writerows(errors)

    sz_mb = os.path.getsize(res_path) / 1e6 if os.path.exists(res_path) else 0.0
    print(f'[{tag}] DONE in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s): OK={len(ok_eids)}, Errors={len(errors)}, Size={sz_mb:.1f} MB ({sz_mb/max(len(ok_eids),1):.2f} MB/subj)')

if __name__ == '__main__':
    main()
