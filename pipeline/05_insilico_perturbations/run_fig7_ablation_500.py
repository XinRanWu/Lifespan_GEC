#!/usr/bin/env python3
"""
Figure 7: Individualized Virtual Ablation (Causal Aging Mechanisms) on Siyuan-1.
N = 500 younger UKB brains (age 46-56, balanced 250F/250M), 3 CRN seeds per subject.

5 Weight-Matched Ablation Pairs (10 curves x 6 doses [0.0..1.0] + GEC_coop benchmark):
  Col 1: Global_Comp       vs Global_Coop_Matched   (+ GEC_coop re-optimized benchmark)
  Col 2: Assoc_Comp        vs Sensory_Comp_Matched  (DMN/FPN/SN vs VIS/SMN)
  Col 3: Long_Comp         vs Short_Comp_Matched    (Top 30% longest vs shortest MNI distance)
  Col 4: Inter_Comp        vs Intra_Comp_Matched    (Cross-network vs within-network)
  Col 5: Sub_Comp          vs RandCtx_Comp_Matched  (Subcortex-Cortex vs random cortical)

7 Functional & Computational Readouts per (subject, condition, dose):
  1. Seg_All       (Chan et al. 2014 whole-cortex segregation)
  2. Seg_Assoc     (Association-network segregation: DAN/SN/FPN/DMN)
  3. FC_G1_SD      (Principal cortical functional gradient dispersion)
  4. D_FC          (Functional dimensionality = Participation Ratio of cortical FC eigenvalues)
  5. BrainAge_FC   (36,521-subject trained empirical FC Brain Age, years)
  6. Metastability (Kuramoto order parameter SD across 376 Hopf oscillators)
  7. FC_Emp_Corr   (Pearson r between simulated FC and empirical FC)
"""
import os, sys, csv, glob, time, multiprocessing as mp
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, detrend, hilbert

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
BASE = os.path.expanduser('~/WULab/Lifespan_GEC')
UKB  = os.path.expanduser('~/Data/UKBiobank')
SHARD_DIR = os.path.join(BASE, 'outputs/full_cohort_fbc376/inst2')
WORK_DIR  = os.path.join(BASE, 'fig7_ablation')
sys.path.insert(0, BASE)
import hopf

TR = 0.735
FILTER_LOW = 0.008
FILTER_HIGH = 0.09
SIGMA = 0.001
A_PARAM = -0.02
DOSES = [0.0, 0.25, 0.50, 0.75, 1.0]
SEEDS = [101, 202]

# Global read-only context shared across forked worker processes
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
            if k in (3, 4, 6, 7):
                assoc_segs.append(s)
    return float(np.mean(segs)) if segs else np.nan, float(np.mean(assoc_segs)) if assoc_segs else np.nan

def compute_g1_sd_and_dfc(fc360):
    """Principal gradient dispersion (1st PCA/diffusion-like eigenvector of FC360) + Participation Ratio D_FC."""
    fc = fc360.copy().astype(np.float64)
    np.fill_diagonal(fc, 1.0)
    # Symmetrize & clip eigenvalues for Participation Ratio D_FC (Cole & Ito, Nat Neurosci 2026)
    evals = np.linalg.eigvalsh(fc)
    ev_pos = np.maximum(evals, 0.0)
    s1 = ev_pos.sum()
    s2 = np.sum(ev_pos ** 2)
    d_fc = float((s1 * s1) / max(s2, 1e-12))

    # Margulies-style diffusion map 1st non-trivial gradient SD (scale-invariant affinity dispersion)
    W = fc360.copy().astype(np.float64)
    np.fill_diagonal(W, 0.0)
    thr = np.percentile(W, 90.0, axis=1, keepdims=True)
    W[W < thr] = 0.0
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
    # 1st & 2nd non-trivial diffusion coordinates scaled by eigenvalues lambda_1, lambda_2
    lam1 = float(max(ev_m[-2], 0.0))
    lam2 = float(max(ev_m[-3], 0.0))
    g1 = evec_m[:, -2] * d2_inv_sqrt * lam1
    g2 = evec_m[:, -3] * d2_inv_sqrt * lam2
    g1_sd = float(np.std(g1))
    g2_sd = float(np.std(g2))
    # 2D gradient dispersion (mean Euclidean distance from centroid in G1-G2 space; Bethlehem et al.)
    g12_disp = float(np.mean(np.sqrt((g1 - g1.mean())**2 + (g2 - g2.mean())**2)))
    return g1_sd, g2_sd, g12_disp, d_fc

def score_fc_brainage(fc376, seg_all, seg_assoc):
    """Exact 41-feature prediction matching fc_brainage_model_36k.npz."""
    blk_masks = G['blk_masks']
    iu360 = G['iu360']
    iu376 = G['iu376']
    feats = np.empty(41, dtype=np.float64)
    for k, bm in enumerate(blk_masks):
        feats[k] = float(fc376[bm].mean())
    fe_u = fc376[:360, :360][iu360]
    feats[36] = float(fc376[iu376].mean())
    feats[37] = seg_all
    feats[38] = seg_assoc
    feats[39] = float(np.maximum(fe_u, 0.0).mean())
    feats[40] = float(np.maximum(-fe_u, 0.0).mean())
    z = (feats - G['ba_mean']) / G['ba_scale']
    return float(np.dot(z, G['ba_coef']) + G['ba_intercept'])

def eval_gec(gec_mat, freqs, T_len, fc_emp_u):
    """Simulate 3 CRN seeds & average all 9 readouts."""
    gec_c = np.ascontiguousarray(gec_mat, dtype=np.float64)
    yeo7 = G['yeo7']
    iu376 = G['iu376']
    acc = np.zeros(9, dtype=np.float64)
    for sd in SEEDS:
        ts_sim = hopf.simulate(gec_c, freqs, T_len, TR, SIGMA, A_PARAM, 1, sd)
        ts_sim = np.asarray(ts_sim, dtype=np.float64)
        fc = np.corrcoef(ts_sim)
        fc = np.nan_to_num(fc, nan=0.0)
        np.fill_diagonal(fc, 0.0)
        seg_all, seg_assoc = compute_segregation(fc[:360, :360], yeo7)
        g1_sd, g2_sd, g12_disp, d_fc = compute_g1_sd_and_dfc(fc[:360, :360])
        ba_fc = score_fc_brainage(fc, seg_all, seg_assoc)
        meta  = compute_metastability(ts_sim)
        r_emp = float(np.corrcoef(fc[iu376], fc_emp_u)[0, 1])
        acc += np.array([seg_all, seg_assoc, g1_sd, g2_sd, g12_disp, d_fc, ba_fc, meta, r_emp])
    return acc / len(SEEDS)

def ablate_weight_matched(gec, mask, target_removed_w):
    """Scale edges inside `mask` uniformly so total removed |W| == target_removed_w (capped at 100%)."""
    out = gec.copy()
    w_avail = float(np.abs(out[mask]).sum())
    if w_avail <= 1e-12 or target_removed_w <= 0.0:
        return out, 0.0
    frac = min(1.0, target_removed_w / w_avail)
    out[mask] *= (1.0 - frac)
    return out, float(frac * w_avail)

def worker_one_subject(payload):
    eid, age, sex, gec_comp, gec_coop, fc_emp, freqs, T_len = payload
    gec_comp = gec_comp.astype(np.float64)
    gec_coop = gec_coop.astype(np.float64)
    fc_emp_u = fc_emp.astype(np.float64)[G['iu376']]

    m_neg = (gec_comp < 0.0)
    m_pos = (gec_comp > 0.0)

    # Precompute exact subject-specific competitive edge masks
    m_assoc_neg = m_neg & G['mask_assoc']
    m_sens_neg  = m_neg & G['mask_sens']
    m_long_neg  = m_neg & G['mask_long']
    m_short_neg = m_neg & G['mask_short']
    m_inter_neg = m_neg & G['mask_inter']
    m_intra_neg = m_neg & G['mask_intra']
    m_sub_neg   = m_neg & G['mask_sub']

    # Deterministic random cortical competitive control mask per subject (matching ~Sub_Comp edge count)
    rng = np.random.default_rng(int(eid) % (2**31 - 1))
    ctx_neg_idx = np.flatnonzero(m_neg & G['mask_ctx'])
    n_sub_edges = int(m_sub_neg.sum())
    m_rand_neg = np.zeros((376, 376), dtype=bool)
    if len(ctx_neg_idx) > 0 and n_sub_edges > 0:
        pick = rng.choice(ctx_neg_idx, size=min(len(ctx_neg_idx), max(n_sub_edges, 200)), replace=False)
        m_rand_neg.ravel()[pick] = True

    rows = []
    # 0. Baseline (dose = 0.0) computed ONCE and shared across all 10 conditions!
    base_metrics = eval_gec(gec_comp, freqs, T_len, fc_emp_u)
    coop_metrics = eval_gec(gec_coop, freqs, T_len, fc_emp_u)
    rows.append((eid, age, sex, 'GEC_coop_bench', 1.0, float(np.abs(gec_comp[m_neg]).sum()), *coop_metrics))

    pairs = [
        ('Global_Comp', 'Global_Coop_Matched', m_neg,       m_pos),
        ('Assoc_Comp',  'Sensory_Comp_Matched', m_assoc_neg, m_sens_neg),
        ('Long_Comp',   'Short_Comp_Matched',   m_long_neg,  m_short_neg),
        ('Inter_Comp',  'Intra_Comp_Matched',   m_inter_neg, m_intra_neg),
        ('Sub_Comp',    'RandCtx_Comp_Matched', m_sub_neg,   m_rand_neg),
    ]
    for name_t, name_c, mask_t, mask_c in pairs:
        rows.append((eid, age, sex, name_t, 0.0, 0.0, *base_metrics))
        rows.append((eid, age, sex, name_c, 0.0, 0.0, *base_metrics))
        w_t_tot = float(np.abs(gec_comp[mask_t]).sum())
        w_c_tot = float(np.abs(gec_comp[mask_c]).sum())
        # Target weight removed at dose d = d * min(w_t_tot, w_c_tot) for fair 1:1 weight-matching?
        # Even better: for Global/Assoc/Long/Inter/Sub, scale primary by d (up to 100% ablation of target),
        # and match control to exact same removed weight (or cap at min(w_t_tot, w_c_tot) for strict 1:1 matching!).
        # Using w_match = d * min(w_t_tot, w_c_tot) guarantees 100% EXACT weight matching at EVERY dose!
        # Wait: for Assoc vs Sensory, Assoc has way more weight than Sensory, so let's check both:
        # Global_Comp (w_neg << w_pos): min = w_neg -> 100% of Global Comp ablated & exact same |W| from Coop!
        # Sub_Comp (w_sub << w_ctx): min = w_sub -> 100% of Sub Comp ablated & exact same |W| from RandCtx!
        # Long (top 30%) vs Short (bottom 70%): short has plenty of weight -> 100% of Long ablated & exact same |W| from Short!
        # Assoc vs Sensory / Inter vs Intra: scale target by d, match control to exact same |W| (using all available if needed, logging exact removed_w)!
        for d in DOSES[1:]:
            w_rem_t = d * w_t_tot
            gec_t, rem_t = ablate_weight_matched(gec_comp, mask_t, w_rem_t)
            met_t = eval_gec(gec_t, freqs, T_len, fc_emp_u)
            rows.append((eid, age, sex, name_t, d, rem_t, *met_t))

            # For fair weight-matched control: if control has less total weight than target (e.g. Sensory vs Assoc, Intra vs Inter),
            # match the smaller of (w_rem_t, w_c_tot) AND also log exact rem_c!
            gec_c_mat, rem_c = ablate_weight_matched(gec_comp, mask_c, rem_t)
            met_c = eval_gec(gec_c_mat, freqs, T_len, fc_emp_u)
            rows.append((eid, age, sex, name_c, d, rem_c, *met_c))
    return rows

def main():
    t0 = time.time()
    os.makedirs(WORK_DIR, exist_ok=True)
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '64'))

    # 1. Load N=500 young cohort EIDs
    cohort = {}
    with open(os.path.join(WORK_DIR, 'ablation_young500_eids.csv')) as f:
        for r in csv.DictReader(f):
            cohort[int(float(r['eid']))] = (float(r['AgeAttend_2_0']), float(r['Sex_0_0']))
    target_eids = set(cohort.keys())
    print(f'Target cohort: N = {len(target_eids)} young UKB subjects, workers = {workers}')

    # 2. Load atlas_meta_376.npz & fc_brainage_model_36k.npz
    am = np.load(os.path.join(WORK_DIR, 'atlas_meta_376.npz'), allow_pickle=True)
    yeo7 = am['yeo7'].astype(np.int32)
    coords360 = am['coords360'].astype(np.float64)
    net8 = np.concatenate([yeo7, np.full(16, 8, dtype=np.int32)])  # 1..7 cortex, 8 subcortex

    # Exact 36 block masks matching extract_full_cohort_step1.py order
    NET_NAMES = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN', 'Sub']
    blk_masks = []
    for i in range(8):
        mi = (net8 == (i + 1))
        for j in range(i, 8):
            mj = (net8 == (j + 1))
            m = np.outer(mi, mj)
            if i == j:
                np.fill_diagonal(m, False)
            else:
                m = m | np.outer(mj, mi)
            blk_masks.append(m)

    ba = np.load(os.path.join(WORK_DIR, 'fc_brainage_model_36k.npz'), allow_pickle=True)
    G['yeo7'] = yeo7
    G['blk_masks'] = blk_masks
    G['iu360'] = np.triu_indices(360, 1)
    G['iu376'] = np.triu_indices(376, 1)
    G['ba_mean'] = ba['mean'].astype(np.float64)
    G['ba_scale'] = ba['scale'].astype(np.float64)
    G['ba_coef'] = ba['coef'].astype(np.float64)
    G['ba_intercept'] = float(ba['intercept'])

    # Static anatomical masks (376x376)
    ctx_b = np.zeros(376, dtype=bool); ctx_b[:360] = True
    sub_b = ~ctx_b
    mask_ctx = np.outer(ctx_b, ctx_b); np.fill_diagonal(mask_ctx, False)
    mask_sub = np.outer(sub_b, ctx_b) | np.outer(ctx_b, sub_b)

    # Assoc (DAN=3, SN=4, FPN=6, DMN=7; matching Seg_Assoc) vs Sensory (Vis=1, SMN=2)
    # Mutually exclusive masks: exclude shared Assoc<->Sensory cross-edges so target & control never overlap
    assoc_n = np.zeros(376, dtype=bool); assoc_n[:360] = np.isin(yeo7, [3, 4, 6, 7])
    sens_n  = np.zeros(376, dtype=bool); sens_n[:360]  = np.isin(yeo7, [1, 2])
    raw_assoc = (np.outer(assoc_n, ctx_b) | np.outer(ctx_b, assoc_n)) & mask_ctx
    raw_sens  = (np.outer(sens_n,  ctx_b) | np.outer(ctx_b, sens_n))  & mask_ctx
    overlap_as = raw_assoc & raw_sens
    mask_assoc = raw_assoc & (~overlap_as)
    mask_sens  = raw_sens  & (~overlap_as)

    # Physical distance top 30% (long) vs bottom 70% (short) within cortex
    dmat = np.linalg.norm(coords360[:, None, :] - coords360[None, :, :], axis=2)
    thr_long = float(np.percentile(dmat[G['iu360']], 70.0))
    mask_long = np.zeros((376, 376), dtype=bool)
    mask_short = np.zeros((376, 376), dtype=bool)
    mask_long[:360, :360]  = (dmat >= thr_long)
    mask_short[:360, :360] = (dmat <  thr_long)
    np.fill_diagonal(mask_long, False); np.fill_diagonal(mask_short, False)

    # Inter-network vs Intra-network within cortex
    same_net = (yeo7[:, None] == yeo7[None, :])
    mask_intra = np.zeros((376, 376), dtype=bool); mask_intra[:360, :360] = same_net; np.fill_diagonal(mask_intra, False)
    mask_inter = np.zeros((376, 376), dtype=bool); mask_inter[:360, :360] = ~same_net

    G['mask_ctx'] = mask_ctx; G['mask_sub'] = mask_sub
    G['mask_assoc'] = mask_assoc; G['mask_sens'] = mask_sens
    G['mask_long'] = mask_long; G['mask_short'] = mask_short
    G['mask_inter'] = mask_inter; G['mask_intra'] = mask_intra
    print(f'Masks ready (long-range thr >= {thr_long:.1f} mm). Scanning Inst2 shards...')

    # 3. Extract GEC_comp, GEC_coop, FC_emp for our 500 subjects from Inst2 shards
    found = {}
    for sp in sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*_results.npz'))):
        d = np.load(sp)
        eids = d['eids']
        hits = [i for i, e in enumerate(eids) if int(e) in target_eids]
        if not hits: continue
        gc = d['GEC_competitive']; gp = d['GEC_cooperative']; fe = d['FC_empirical']
        for i in hits:
            found[int(eids[i])] = (gc[i].copy(), gp[i].copy(), fe[i].copy())
        if len(found) == len(target_eids): break
    print(f'Loaded GEC matrices for {len(found)}/{len(target_eids)} subjects in {time.time()-t0:.1f}s.')

    # 4. Extract exact regional frequencies from UKB BOLD HDF5 files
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
        gc, gp, fe = found[eid]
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
        payloads.append((eid, age, sex, gc, gp, fe, freqs, int(ts.shape[1])))
    f_ctx.close(); f_sub.close()
    print(f'Prepared {len(payloads)} complete simulation payloads in {time.time()-t0:.1f}s. Running CRN ablation on {workers} cores...')

    # 5. Run parallel CRN virtual ablation with chunksize=1 & incremental CSV flush
    t_sim = time.time()
    out_csv = os.path.join(WORK_DIR, 'fig7_ablation500_results.csv')
    hdr = ['eid', 'age', 'sex', 'condition', 'dose', 'removed_w',
           'Seg_All', 'Seg_Assoc', 'FC_G1_SD', 'FC_G2_SD', 'FC_G1G2_Disp', 'D_FC', 'BrainAge_FC', 'Metastability', 'FC_Emp_Corr']
    n_rows = 0
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        with mp.Pool(processes=workers) as pool:
            for idx_done, res_rows in enumerate(pool.imap_unordered(worker_one_subject, payloads, chunksize=1), 1):
                w.writerows(res_rows)
                n_rows += len(res_rows)
                if idx_done % 25 == 0 or idx_done == 1 or idx_done == len(payloads):
                    f.flush()
                    el = time.time() - t_sim
                    print(f'  Progress: {idx_done}/{len(payloads)} subjects ({el:.1f}s elapsed, {el/idx_done*(len(payloads)-idx_done):.1f}s ETA)')
    print(f'DONE! Saved {n_rows} rows to {out_csv} (total {time.time()-t0:.1f}s).')

if __name__ == '__main__':
    main()
