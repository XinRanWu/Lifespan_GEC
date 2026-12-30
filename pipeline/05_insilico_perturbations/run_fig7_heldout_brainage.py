#!/usr/bin/env python3
"""
Fast Siyuan-1 Held-Out FC Brain Age Audit for Figure 7 (N = 350 young subjects).
Uses fc_brainage_model_heldout350.npz (trained on N = 36,171 excluding all 350 subjects)
to score:
  1. Empirical FC brain age (Emp_BrainAge)
  2. Simulated 0% baseline FC brain age (Sim_Base_BrainAge) -> directly quantifies sim-vs-emp domain shift
  3. Global Competitive 100% ablation (Sim_Comp_BrainAge, Delta_Comp_BA)
  4. Global Cooperative weight-matched ablation (Sim_Coop_BrainAge, Delta_Coop_BA)
Averaged over CRN seeds (101, 202), zero pandas dependency.
"""
import os, sys, csv, glob, time, multiprocessing as mp
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, detrend

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

BASE = os.path.expanduser('~/WULab/Lifespan_GEC')
UKB  = os.path.expanduser('~/Data/UKBiobank')
SHARD_DIR = os.path.join(BASE, 'outputs/full_cohort_fbc376/inst2')
WORK_DIR  = os.path.join(BASE, 'fig7_ablation')
sys.path.insert(0, BASE)
import hopf

TR = 0.735; FILTER_LOW = 0.008; FILTER_HIGH = 0.09
SIGMA = 0.001; A_PARAM = -0.02
SEEDS = (101, 202)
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
            if k in (3, 4, 6, 7):
                assoc_segs.append(s)
    return float(np.mean(segs)), float(np.mean(assoc_segs))

def score_fc_brainage(fc376):
    seg_all, seg_assoc = compute_segregation(fc376[:360, :360], G['yeo7'])
    feats = np.empty(41, dtype=np.float64)
    for k, bm in enumerate(G['blk_masks']):
        feats[k] = float(fc376[bm].mean())
    fe_u = fc376[:360, :360][G['iu360']]
    feats[36] = float(fc376[G['iu376']].mean())
    feats[37] = seg_all
    feats[38] = seg_assoc
    feats[39] = float(np.maximum(fe_u, 0.0).mean())
    feats[40] = float(np.maximum(-fe_u, 0.0).mean())
    ba = float(np.dot((feats - G['ba_mean']) / G['ba_scale'], G['ba_coef']) + G['ba_intercept'])
    return ba, seg_all, seg_assoc

def eval_gec_ba(gec_mat, freqs, T_len):
    gec_c = np.ascontiguousarray(gec_mat, dtype=np.float64)
    bas, sas, sbs = [], [], []
    for seed in SEEDS:
        ts = np.asarray(hopf.simulate(gec_c, freqs, T_len, TR, SIGMA, A_PARAM, 1, seed), dtype=np.float64)
        fc = np.nan_to_num(np.corrcoef(ts), nan=0.0)
        np.fill_diagonal(fc, 0.0)
        ba, sa, sb = score_fc_brainage(fc)
        bas.append(ba); sas.append(sa); sbs.append(sb)
    return float(np.mean(bas)), float(np.mean(sas)), float(np.mean(sbs))

def worker(payload):
    eid, gec, fc_emp, freqs, T_len = payload
    emp_ba, emp_sa, emp_sb = score_fc_brainage(fc_emp)
    base_ba, base_sa, base_sb = eval_gec_ba(gec, freqs, T_len)

    # 100% Global Competitive ablation
    gec_comp = gec.copy()
    neg_mask = gec_comp < 0.0
    removed_w = float(np.abs(gec_comp[neg_mask]).sum())
    gec_comp[neg_mask] = 0.0
    comp_ba, comp_sa, comp_sb = eval_gec_ba(gec_comp, freqs, T_len)

    # Weight-matched Global Cooperative ablation (proportional reduction matching removed_w)
    gec_coop = gec.copy()
    pos_mask = gec_coop > 0.0
    pos_tot = float(gec_coop[pos_mask].sum())
    frac = min(removed_w / max(pos_tot, 1e-12), 1.0)
    gec_coop[pos_mask] *= (1.0 - frac)
    coop_removed = float(pos_tot * frac)
    coop_ba, coop_sa, coop_sb = eval_gec_ba(gec_coop, freqs, T_len)

    return [
        eid, removed_w, coop_removed,
        emp_ba, base_ba, comp_ba, coop_ba,
        comp_ba - base_ba, coop_ba - base_ba, base_ba - emp_ba,
        emp_sa, base_sa, comp_sa, coop_sa,
        emp_sb, base_sb, comp_sb, coop_sb,
    ]

def main():
    t0 = time.monotonic()
    with open(os.path.join(WORK_DIR, 'fig7_heldout350_eids.csv'), newline='') as f:
        wanted = {int(r['eid']) for r in csv.DictReader(f)}
    print(f'Target held-out Fig 7 subjects: {len(wanted)}', flush=True)

    meta = np.load(os.path.join(WORK_DIR, 'atlas_meta_376.npz'), allow_pickle=True)
    G['yeo7'] = meta['yeo7'].astype(np.int32)
    G['iu360'] = np.triu_indices(360, 1)
    G['iu376'] = np.triu_indices(376, 1)
    # Reconstruct exact 36 8x8 block masks matching fc_cols order
    ba = np.load(os.path.join(WORK_DIR, 'fc_brainage_model_heldout350.npz'), allow_pickle=True)
    G['ba_mean'] = ba['mean'].astype(np.float64)
    G['ba_scale'] = ba['scale'].astype(np.float64)
    G['ba_coef'] = ba['coef'].astype(np.float64)
    G['ba_intercept'] = float(ba['intercept'])

    net8 = np.concatenate([G['yeo7'], np.full(16, 8, dtype=np.int32)])
    net_map = {'Vis': 1, 'SMN': 2, 'DAN': 3, 'SN': 4, 'Lim': 5, 'FPN': 6, 'DMN': 7, 'Sub': 8}
    blk_masks = []
    for cname in ba['fc_cols'][:36]:
        # format: blk_Vis_SMN_fc
        parts = str(cname).split('_')
        n1, n2 = net_map[parts[1]], net_map[parts[2]]
        m = np.zeros((376, 376), dtype=bool)
        i1 = (net8 == n1); i2 = (net8 == n2)
        if n1 == n2:
            m[np.ix_(i1, i1)] = True
            np.fill_diagonal(m, False)
            m = np.triu(m, 1)
        else:
            m[np.ix_(i1, i2)] = True
        blk_masks.append(m)
    G['blk_masks'] = blk_masks

    found = {}
    for p in sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*_results.npz'))):
        with np.load(p) as z:
            ids = z['eids']
            idx = np.flatnonzero(np.isin(ids, list(wanted)))
            if len(idx):
                gecs = z['GEC_competitive']; fcs = z['FC_empirical']
                for i in idx:
                    found[int(ids[i])] = (gecs[i].astype(np.float64), fcs[i].astype(np.float64))
        if len(found) == len(wanted):
            break
    print(f'Matched GEC {len(found)}/{len(wanted)} in {time.monotonic()-t0:.1f}s', flush=True)

    payloads = []
    with h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_glasser_ts_2_0.mat'), 'r') as a, \
         h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat'), 'r') as b:
        ids = np.asarray(a['fMRI_Glasser_eID_2_0'][()]).ravel().astype(np.int64)
        refs = a['fMRI_Glasser_TS_2_0'][()].ravel()
        idx_map = {int(e): i for i, e in enumerate(ids)}
        si = np.asarray(b['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
        sr = b['fMRI_Tian_Subcortex_ID'][()].ravel()
        tr = b['fMRI_Tian_Subcortex_S1_TS'][()].ravel()
        for eid in sorted(found):
            ctx = np.asarray(a[refs[idx_map[eid]]][()], dtype=np.float64)
            ctx = ctx.T if ctx.shape[0] != 360 and ctx.shape[1] == 360 else ctx
            sub = None
            for pos in np.where(si == eid)[0]:
                name = ''.join(chr(int(c)) for c in b[sr[pos]][()].ravel())
                if name.startswith(f'{eid}_') and name.endswith('_2_0'):
                    sub = np.asarray(b[tr[pos]][()], dtype=np.float64)
                    sub = sub.T if sub.shape[0] != 16 and sub.shape[1] == 16 else sub
                    break
            ts = np.vstack([ctx, sub])
            freqs = extract_frequencies(ts)
            gmat, fc_emp = found[eid]
            payloads.append((eid, gmat, fc_emp, freqs, ts.shape[1]))
    print(f'Prepared {len(payloads)} payloads in {time.monotonic()-t0:.1f}s', flush=True)

    ncpu = min(int(os.getenv('SLURM_CPUS_PER_TASK', '16')), len(payloads))
    out_csv = os.path.join(WORK_DIR, 'fig7_heldout_brainage_350.csv')
    cols = [
        'eid', 'comp_removed_w', 'coop_removed_w',
        'Emp_BrainAge', 'Sim_Base_BrainAge', 'Sim_Comp_BrainAge', 'Sim_Coop_BrainAge',
        'Delta_Comp_BrainAge', 'Delta_Coop_BrainAge', 'DomainShift_SimMinusEmp',
        'Emp_Seg_All', 'Sim_Base_Seg_All', 'Sim_Comp_Seg_All', 'Sim_Coop_Seg_All',
        'Emp_Seg_Assoc', 'Sim_Base_Seg_Assoc', 'Sim_Comp_Seg_Assoc', 'Sim_Coop_Seg_Assoc',
    ]
    rows = []
    with mp.Pool(ncpu) as pool:
        for i, row in enumerate(pool.imap_unordered(worker, payloads, chunksize=2), 1):
            rows.append(row)
            if i % 50 == 0 or i == len(payloads):
                print(f'Done {i}/{len(payloads)} elapsed={time.monotonic()-t0:.1f}s', flush=True)
    rows.sort(key=lambda r: r[0])
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)
    arr = np.array([r[3:10] for r in rows], dtype=float)
    print(f'ALL_DONE saved {out_csv}: Delta_Comp_BA={arr[:,4].mean():+.3f} yr, Delta_Coop_BA={arr[:,5].mean():+.3f} yr, DomainShift(Sim-Emp)={arr[:,6].mean():+.3f} yr', flush=True)

if __name__ == '__main__':
    main()
