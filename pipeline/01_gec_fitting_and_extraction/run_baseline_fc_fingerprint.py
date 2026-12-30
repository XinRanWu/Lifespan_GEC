#!/usr/bin/env python3
"""
Exact Full-Cohort (N = 36,521) Baseline Cross-Modal Brain Fingerprinting:
  Does subject i's simulated FC (FC_sim_comp or FC_sim_coop) match subject i's own
  empirical FC (FC_emp) better than all other 36,520 subjects?

Also computes exact N = 2,494 cross-year longitudinal model-to-empirical fingerprinting:
  FC_sim_comp(Inst2) -> FC_emp(Inst3) and FC_sim_coop(Inst2) -> FC_emp(Inst3).
"""
import os, glob, time, csv
import multiprocessing as mp
import numpy as np

BASE = os.path.expanduser('~/WULab/Lifespan_GEC')
OUT_BASE = os.path.join(BASE, 'outputs/full_cohort_fbc376')
STEP1_DIR = os.path.join(OUT_BASE, 'step1_extracted')
IU = np.triu_indices(376, 1)

def _load_shard_normed(npz_path):
    d = np.load(npz_path)
    eids = d['eids'].astype(np.int64)
    out = {}
    for k in ['FC_empirical', 'FC_sim_competitive', 'FC_sim_cooperative']:
        arr = d[k][:, IU[0], IU[1]].astype(np.float32)  # N x 70500
        arr -= arr.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr /= norms
        out[k] = arr
    return eids, out['FC_empirical'], out['FC_sim_competitive'], out['FC_sim_cooperative']

def chunked_fingerprint(A, B, chunk=1024):
    """Exact N x N cross-modal identification A -> B (both row-normalized float32)."""
    N = A.shape[0]
    top1 = 0
    top5 = 0
    self_sum = 0.0
    other_sum = 0.0
    self_corrs = np.empty(N, dtype=np.float32)
    ranks = np.empty(N, dtype=np.int32)
    BT = B.T  # 70500 x N view
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        C = A[s:e] @ BT  # (e-s) x N
        idx = np.arange(s, e)
        sc = C[np.arange(e - s), idx]
        self_corrs[s:e] = sc
        self_sum += float(sc.sum())
        other_sum += float(C.sum() - sc.sum())
        # Rank (1 = best)
        rk = np.sum(C > sc[:, None], axis=1) + 1
        ranks[s:e] = rk
        top1 += int(np.sum(rk == 1))
        top5 += int(np.sum(rk <= 5))
    i_self = self_sum / N
    i_others = other_sum / (N * (N - 1))
    return {
        'N': N,
        'top1_acc': top1 / N,
        'top5_acc': top5 / N,
        'median_rank': float(np.median(ranks)),
        'i_self': i_self,
        'i_others': i_others,
        'i_diff': 100.0 * (i_self - i_others),
    }

def main():
    t0 = time.time()
    shards2 = sorted(glob.glob(os.path.join(OUT_BASE, 'inst2/shard_*_results.npz')))
    shards3 = sorted(glob.glob(os.path.join(OUT_BASE, 'inst3/shard_*_results.npz')))
    print(f'Loading {len(shards2)} Inst2 shards and {len(shards3)} Inst3 shards with 16 workers...')

    with mp.Pool(16) as pool:
        r2 = pool.map(_load_shard_normed, shards2)
        r3 = pool.map(_load_shard_normed, shards3)

    e2 = np.concatenate([x[0] for x in r2])
    fe2 = np.vstack([x[1] for x in r2])
    fc2 = np.vstack([x[2] for x in r2])
    fp2 = np.vstack([x[3] for x in r2])
    del r2

    e3 = np.concatenate([x[0] for x in r3])
    fe3 = np.vstack([x[1] for x in r3])
    fc3 = np.vstack([x[2] for x in r3])
    fp3 = np.vstack([x[3] for x in r3])
    del r3

    print(f'Loaded Inst2 N={len(e2)} and Inst3 N={len(e3)} in {time.time()-t0:.1f}s. Running exact chunked matmul...')

    rows = []
    # 1. Full-cohort baseline cross-modal (N = 36,521)
    for label, A, B in [
        ('Baseline_FCsim_comp_to_FCemp_36k', fc2, fe2),
        ('Baseline_FCemp_to_FCsim_comp_36k', fe2, fc2),
        ('Baseline_FCsim_coop_to_FCemp_36k', fp2, fe2),
        ('Baseline_FCemp_to_FCsim_coop_36k', fe2, fp2),
    ]:
        t1 = time.time()
        res = chunked_fingerprint(A, B, chunk=1024)
        res['comparison'] = label
        rows.append(res)
        print(f"  {label:36s}: Top1={res['top1_acc']*100:.2f}%, Top5={res['top5_acc']*100:.2f}%, I_self={res['i_self']:.3f}, I_others={res['i_others']:.3f}, I_diff={res['i_diff']:.2f}% ({time.time()-t1:.1f}s)")

    # 2. Longitudinal paired N = 2,494 cross-year & same-year model fingerprinting
    m2 = {int(e): i for i, e in enumerate(e2)}
    m3 = {int(e): i for i, e in enumerate(e3)}
    common = sorted(set(m2.keys()) & set(m3.keys()))
    i2 = [m2[e] for e in common]
    i3 = [m3[e] for e in common]
    for label, A, B in [
        ('Paired2494_Baseline_FCsim_comp_to_FCemp', fc2[i2], fe2[i2]),
        ('Paired2494_Baseline_FCsim_coop_to_FCemp', fp2[i2], fe2[i2]),
        ('Paired2494_CrossYr_FCsim_comp2_to_FCemp3', fc2[i2], fe3[i3]),
        ('Paired2494_CrossYr_FCsim_coop2_to_FCemp3', fp2[i2], fe3[i3]),
        ('Paired2494_CrossYr_FCsim_comp2_to_FCsim_comp3', fc2[i2], fc3[i3]),
    ]:
        res = chunked_fingerprint(A, B, chunk=512)
        res['comparison'] = label
        rows.append(res)
        print(f"  {label:46s}: Top1={res['top1_acc']*100:.2f}%, Top5={res['top5_acc']*100:.2f}%, I_diff={res['i_diff']:.2f}%")

    out_fp = os.path.join(STEP1_DIR, 'ukb_gec_baseline_fc_fingerprint.csv')
    cols = ['comparison', 'N', 'top1_acc', 'top5_acc', 'median_rank', 'i_self', 'i_others', 'i_diff']
    with open(out_fp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    print(f'Done in {time.time()-t0:.1f}s! Saved to {out_fp}')

if __name__ == '__main__':
    main()
