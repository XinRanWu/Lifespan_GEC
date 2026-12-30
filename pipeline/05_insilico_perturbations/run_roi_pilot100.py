#!/usr/bin/env python3
"""
100-subject (50F/50M) 360-ROI virtual stimulation target scan.
Reuses the 20 already-completed subject CSVs in results/ with the exact same
fixed budget_fraction = 0.0001937509 so all 100 subjects are 100% harmonized.
"""
import os, sys, csv, time, importlib.util
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
import numpy as np
import h5py
from multiprocessing import Pool
from pathlib import Path

HOME   = Path.home()
BASE   = HOME / 'WULab/Lifespan_GEC'
UKB    = HOME / 'Data/UKBiobank'
WORK   = BASE / 'virtual_roi_pilot20'
SHARDS = BASE / 'outputs/full_cohort_fbc376/inst2'

sys.path.insert(0, str(BASE))
spec = importlib.util.spec_from_file_location('fig8_pilot', WORK / 'fig8_reference.py')
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

SEEDS = (101, 202)
FIXED_BUDGET_FRAC = 0.0001937509

def masks(roi):
    m = np.zeros((376, 376), bool)
    m[roi, :] = True; m[:, roi] = True
    np.fill_diagonal(m, False)
    return m

def capacity(g, roi):
    mask = masks(roi)
    valid = mask & (g < 0) & (g > -0.15)
    w = -g[valid]
    return float(np.minimum(w.sum(), (0.15 - w).sum())), int(valid.sum()), int(np.sum(mask & (g <= -0.15)))

def eval_minimal(g, freq, n, emp_u):
    x = []
    for seed in SEEDS:
        ts = np.asarray(ref.hopf.simulate(np.ascontiguousarray(g, dtype=np.float64), freq, n,
                                          ref.TR, ref.SIGMA, ref.A_PARAM, 1, seed), dtype=np.float64)
        fc = np.nan_to_num(np.corrcoef(ts), nan=0.0)
        np.fill_diagonal(fc, 0)
        sa, sb = ref.compute_segregation(fc[:360, :360], ref.G['yeo7'])
        r = float(np.corrcoef(fc[ref.G['iu376']], emp_u)[0, 1])
        x.append((sa, sb, ref.compute_metastability(ts), r))
    return np.array(x)

def one(payload):
    eid, g, fc, freq, T, b = payload
    outfile = WORK / 'results' / f'{eid}.csv'
    if outfile.exists():
        return (eid, 'exists', 0.0)
    start = time.monotonic()
    total = float(np.abs(g[g < 0]).sum())
    target = b * total
    emp_u = fc[ref.G['iu376']]
    base = eval_minimal(g, freq, T, emp_u)
    rows = []
    for j in range(360):
        cap, nedge, nlim = capacity(g, j)
        achieved = 0.0; status = 'infeasible'
        if target > 0 and cap >= target * (1 - 1e-9):
            mod, achieved = ref.boost_budget_matched(g, masks(j).astype(float), target)
            vals = eval_minimal(mod, freq, T, emp_u)
            status = 'ok'
        else:
            vals = np.full((len(SEEDS), 4), np.nan)
        for k, seed in enumerate(SEEDS):
            rows.append([eid, j, seed, b, total, target, achieved, cap, nedge, nlim, status,
                         *base[k], *vals[k], *(vals[k] - base[k])])
    cols = ['eid', 'roi_index', 'seed', 'budget_fraction', 'negative_total', 'target_added', 'actual_added',
            'capacity', 'n_edges', 'n_preexisting_below_limit', 'status',
            'base_seg_all', 'base_seg_assoc', 'base_meta', 'base_fc_corr',
            'seg_all', 'seg_assoc', 'meta', 'fc_corr',
            'delta_seg_all', 'delta_seg_assoc', 'delta_meta', 'delta_fc_corr']
    tmp = outfile.with_suffix('.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)
    os.replace(tmp, outfile)
    return (eid, 'done', round(time.monotonic() - start, 2))

def main():
    (WORK / 'results').mkdir(exist_ok=True)
    t = time.monotonic()
    with open(WORK / 'pilot100_subjects.csv', newline='') as f:
        all100 = [int(r['eid']) for r in csv.DictReader(f)]
    todo = {e for e in all100 if not (WORK / 'results' / f'{e}.csv').exists()}
    print(f'Total 100 subjects: {len(all100) - len(todo)} already done, {len(todo)} to run.', flush=True)
    if not todo:
        print('ALL_DONE (already 100/100)', flush=True)
        return

    found = {}
    for path in sorted(SHARDS.glob('shard_*_results.npz')):
        with np.load(path) as z:
            ids = z['eids']
            idx = np.flatnonzero(np.isin(ids, list(todo)))
            if len(idx):
                g = z['GEC_competitive']; f = z['FC_empirical']
                for i in idx:
                    found[int(ids[i])] = (g[i].astype(np.float64), f[i].astype(np.float64))
        if len(found) == len(todo):
            break
    print(f'GEC matched {len(found)}/{len(todo)} elapsed={time.monotonic()-t:.1f}s', flush=True)
    ref.G['yeo7'] = np.load(WORK / 'atlas_meta_376.npz', allow_pickle=True)['yeo7'].astype(np.int32)
    ref.G['iu376'] = np.triu_indices(376, 1)

    payloads = []
    with h5py.File(UKB / 'fMRI/BOLD/ukb_glasser_ts_2_0.mat', 'r') as a, \
         h5py.File(UKB / 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat', 'r') as b:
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
            for p in np.where(si == eid)[0]:
                name = ''.join(chr(int(c)) for c in b[sr[p]][()].ravel())
                if name.startswith(f'{eid}_') and name.endswith('_2_0'):
                    sub = np.asarray(b[tr[p]][()], dtype=np.float64)
                    sub = sub.T if sub.shape[0] != 16 and sub.shape[1] == 16 else sub
                    break
            ts = np.vstack([ctx, sub])
            freq = ref.extract_frequencies(ts)
            gmat, fc = found[eid]
            payloads.append((eid, gmat, fc, freq, ts.shape[1], FIXED_BUDGET_FRAC))
    print(f'Prepared {len(payloads)} payloads elapsed={time.monotonic()-t:.1f}s', flush=True)

    workers = min(int(os.getenv('SLURM_CPUS_PER_TASK', '64')), len(payloads))
    with Pool(workers) as pool:
        for i, (eid, state, sec) in enumerate(pool.imap_unordered(one, payloads, chunksize=1), 1):
            print(f'[{i}/{len(payloads)}] completed {eid} {state} seconds={sec}', flush=True)
    print(f'ALL_DONE seconds={time.monotonic()-t:.1f}', flush=True)

if __name__ == '__main__':
    main()
