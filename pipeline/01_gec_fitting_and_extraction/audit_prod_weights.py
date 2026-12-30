#!/usr/bin/env python3
"""Audit production GEC weight bounds (max/min, |W|>0.15 rate, near-zero neg rate) & exact 3-factor FPN-DMN decomposition across thresholds 0 / 0.0002 / 0.0005."""
import glob, os, csv
import numpy as np

SHARD_DIR = os.path.expanduser('~/WULab/Lifespan_GEC/outputs/full_cohort_fbc376/inst2')
am = np.load(os.path.expanduser('~/WULab/Lifespan_GEC/fig7_ablation/atlas_meta_376.npz'), allow_pickle=True)
yeo7 = am['yeo7'].astype(int)
fpn = np.zeros(376, dtype=bool); fpn[:360] = (yeo7 == 6)
dmn = np.zeros(376, dtype=bool); dmn[:360] = (yeo7 == 7)
m_fd = np.outer(fpn, dmn) | np.outer(dmn, fpn)

# Load age map for FPN-DMN decomposition aging check
age_map = {}
with open(os.path.expanduser('~/WULab/Lifespan_GEC/production/qc_eids_inst2.csv')) as f:
    for r in csv.DictReader(f):
        try: age_map[int(float(r['eid']))] = float(r['AgeAttend_2_0'])
        except: pass

shards = sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*_results.npz')))[:15]
max_p, min_n = [], []
over15_pos = over15_neg = tot_edges = tot_neg = near0_neg = 0
fd_rows = []

for sp in shards:
    d = np.load(sp)
    eids = d['eids']
    gc = d['GEC_competitive']
    max_p.extend(gc.max(axis=(1, 2)).tolist())
    min_n.extend(gc.min(axis=(1, 2)).tolist())
    over15_pos += int((gc > 0.150001).sum())
    over15_neg += int((gc < -0.150001).sum())
    tot_edges  += int(gc.size)
    neg = gc < 0
    tot_neg    += int(neg.sum())
    near0_neg  += int((neg & (np.abs(gc) <= 0.0002)).sum())
    # Exact 3-factor FPN-DMN decomposition per subject across thresholds 0, 0.0002, 0.0005
    for i, eid in enumerate(eids):
        eid = int(eid)
        if eid not in age_map: continue
        g = gc[i][m_fd]
        sc_pos = (g != 0.0)
        p_sc = float(sc_pos.mean())
        row = [eid, age_map[eid], p_sc]
        for thr in (0.0, 0.0002, 0.0005):
            neg_t = (g < -thr)
            p_neg_given_sc = float(neg_t.sum()) / max(int(sc_pos.sum()), 1)
            w_mean_neg = float(np.abs(g[neg_t]).mean()) if neg_t.any() else 0.0
            full_mean = float(np.where(neg_t, np.abs(g), 0.0).mean())
            # Exact product identity check: p_sc * p_neg_given_sc * w_mean_neg == full_mean!
            row.extend([p_neg_given_sc, w_mean_neg, full_mean])
        fd_rows.append(row)

print(f'=== Production Weight Bounds Audit ({len(max_p)} subjects, 15 shards) ===')
print(f'  max_pos: max={np.max(max_p):.5f}, p99={np.percentile(max_p,99):.5f}, median={np.median(max_p):.5f}')
print(f'  min_neg: min={np.min(min_n):.5f}, p01={np.percentile(min_n,1):.5f}, median={np.median(min_n):.5f}')
print(f'  Edges > +0.15: {over15_pos}/{tot_edges} ({over15_pos/tot_edges*100:.6f}%) | Edges < -0.15: {over15_neg}/{tot_edges} ({over15_neg/tot_edges*100:.6f}%)')
print(f'  Near-zero neg (0 < |W| <= 0.0002): {near0_neg}/{tot_neg} ({near0_neg/max(tot_neg,1)*100:.2f}%)')

arr = np.array(fd_rows, dtype=np.float64)
age = arr[:, 1]
print(f'\n=== Exact 3-Factor FPN-DMN Decomposition (N={len(arr)}) ===')
print(f'  Factor 1 [SC support density p_sc]: mean={arr[:,2].mean():.4f}, r(age)={np.corrcoef(age, arr[:,2])[0,1]:+.4f}')
for k, thr in enumerate((0.0, 0.0002, 0.0005)):
    c0 = 3 + 3*k
    p_neg, w_neg, f_mean = arr[:, c0], arr[:, c0+1], arr[:, c0+2]
    max_err = np.max(np.abs(arr[:, 2] * p_neg * w_neg - f_mean))
    print(f'  Thr={thr:.4f} (product err={max_err:.1e}):')
    print(f'    Factor 2 [Neg-edge fraction | SC>0]: mean={p_neg.mean():.4f}, r(age)={np.corrcoef(age, p_neg)[0,1]:+.4f}')
    print(f'    Factor 3 [Mean |W-| on neg edges]  : mean={w_neg.mean():.5f}, r(age)={np.corrcoef(age, w_neg)[0,1]:+.4f}')
    print(f'    Combined [FPN-DMN |W-| block mean] : mean={f_mean.mean():.6f}, r(age)={np.corrcoef(age, f_mean)[0,1]:+.4f}')
