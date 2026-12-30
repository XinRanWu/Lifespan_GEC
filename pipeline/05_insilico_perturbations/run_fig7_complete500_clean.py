#!/usr/bin/env python3
"""
Smart Incremental Completion of Figure 7 to Strictly Clean N = 500 (Siyuan-1):
  1. Reuses clean Col 1 (Global), Col 3 (Long/Short), Col 4 (Inter/Intra), Col 5 (Sub/RandCtx),
     Baseline (dose=0), and GEC_coop_bench from existing 350 subjects in fig7_ablation500_results.csv.
  2. Re-simulates ONLY Col 2 (Assoc_Comp vs Sensory_Comp_Matched, doses 0.25..1.0) for those 350 subjects
     using the fixed mutually exclusive masks (Assoc = DAN/SN/FPN/DMN vs Sensory = Vis/SMN, zero overlap).
  3. Simulates ALL 5 pairs + GEC_coop_bench using the fixed masks for the remaining 150 subjects.
  4. Writes complete 500-subject table (25,500 rows) to fig7_ablation500_results_clean500.csv.
  5. While all 500 payloads are in memory, also scores strictly held-out FC Brain Age (N = 36,021 model,
     fc_brainage_model_heldout500.npz) for all 500 subjects -> fig7_heldout_brainage_500.csv.
"""
import os, sys, csv, glob, time, multiprocessing as mp
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, detrend, hilbert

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

TR = 0.735
FILTER_LOW = 0.008
FILTER_HIGH = 0.09
SIGMA = 0.001
A_PARAM = -0.02
DOSES = [0.0, 0.25, 0.50, 0.75, 1.0]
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
            if k in (3, 4, 6, 7):
                assoc_segs.append(s)
    return float(np.mean(segs)) if segs else np.nan, float(np.mean(assoc_segs)) if assoc_segs else np.nan


def compute_g1_sd_and_dfc(fc360):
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
    d_inv_a = np.power(np.maximum(aff.sum(axis=1), 1e-12), -0.5)
    aff_a = (aff * d_inv_a[:, None]) * d_inv_a[None, :]
    d2_inv_sqrt = np.power(np.maximum(aff_a.sum(axis=1), 1e-12), -0.5)
    M = (aff_a * d2_inv_sqrt[:, None]) * d2_inv_sqrt[None, :]
    ev_m, evec_m = np.linalg.eigh(M)
    g1 = evec_m[:, -2] * d2_inv_sqrt * float(max(ev_m[-2], 0.0))
    g2 = evec_m[:, -3] * d2_inv_sqrt * float(max(ev_m[-3], 0.0))
    return float(np.std(g1)), float(np.std(g2)), float(np.mean(np.sqrt((g1 - g1.mean())**2 + (g2 - g2.mean())**2))), d_fc


def score_fc_brainage(fc376, seg_all, seg_assoc, prefix='ba'):
    feats = np.empty(41, dtype=np.float64)
    for k, bm in enumerate(G['blk_masks']):
        feats[k] = float(fc376[bm].mean())
    fe_u = fc376[:360, :360][G['iu360']]
    feats[36] = float(fc376[G['iu376']].mean())
    feats[37] = seg_all
    feats[38] = seg_assoc
    feats[39] = float(np.maximum(fe_u, 0.0).mean())
    feats[40] = float(np.maximum(-fe_u, 0.0).mean())
    z = (feats - G[f'{prefix}_mean']) / G[f'{prefix}_scale']
    return float(np.dot(z, G[f'{prefix}_coef']) + G[f'{prefix}_intercept'])


def eval_gec(gec_mat, freqs, T_len, fc_emp_u):
    gec_c = np.ascontiguousarray(gec_mat, dtype=np.float64)
    acc = np.zeros(9, dtype=np.float64)
    ho_ba_acc = 0.0
    for sd in SEEDS:
        ts_sim = np.asarray(hopf.simulate(gec_c, freqs, T_len, TR, SIGMA, A_PARAM, 1, sd), dtype=np.float64)
        fc = np.nan_to_num(np.corrcoef(ts_sim), nan=0.0)
        np.fill_diagonal(fc, 0.0)
        seg_all, seg_assoc = compute_segregation(fc[:360, :360], G['yeo7'])
        g1_sd, g2_sd, g12_disp, d_fc = compute_g1_sd_and_dfc(fc[:360, :360])
        ba_fc = score_fc_brainage(fc, seg_all, seg_assoc, prefix='ba')
        ho_ba = score_fc_brainage(fc, seg_all, seg_assoc, prefix='ho')
        meta  = compute_metastability(ts_sim)
        r_emp = float(np.corrcoef(fc[G['iu376']], fc_emp_u)[0, 1])
        acc += np.array([seg_all, seg_assoc, g1_sd, g2_sd, g12_disp, d_fc, ba_fc, meta, r_emp])
        ho_ba_acc += ho_ba
    return acc / len(SEEDS), ho_ba_acc / len(SEEDS)


def ablate_weight_matched(gec, mask, target_removed_w):
    out = gec.copy()
    w_avail = float(np.abs(out[mask]).sum())
    if w_avail <= 1e-12 or target_removed_w <= 0.0:
        return out, 0.0
    frac = min(1.0, target_removed_w / w_avail)
    out[mask] *= (1.0 - frac)
    return out, float(frac * w_avail)


def worker_subject(payload):
    eid, age, sex, gec_comp, gec_coop, fc_emp, freqs, T_len, is_existing350 = payload
    gec_comp = gec_comp.astype(np.float64)
    gec_coop = gec_coop.astype(np.float64)
    fc_emp = fc_emp.astype(np.float64)
    fc_emp_u = fc_emp[G['iu376']]

    m_neg = (gec_comp < 0.0)
    m_pos = (gec_comp > 0.0)
    m_assoc_neg = m_neg & G['mask_assoc']
    m_sens_neg  = m_neg & G['mask_sens']

    # Held-out Brain Age (N=36,021 model) for ALL 500 subjects: Emp, Sim_Base, Global_Comp 100%, Global_Coop matched
    emp_sa, emp_sb = compute_segregation(fc_emp[:360, :360], G['yeo7'])
    emp_ho_ba = score_fc_brainage(fc_emp, emp_sa, emp_sb, prefix='ho')
    base_metrics, base_ho_ba = eval_gec(gec_comp, freqs, T_len, fc_emp_u)

    w_neg_tot = float(np.abs(gec_comp[m_neg]).sum())
    gec_gcomp, rem_gcomp = ablate_weight_matched(gec_comp, m_neg, w_neg_tot)
    gcomp_met, gcomp_ho_ba = eval_gec(gec_gcomp, freqs, T_len, fc_emp_u)
    gec_gcoop, rem_gcoop = ablate_weight_matched(gec_comp, m_pos, rem_gcomp)
    gcoop_met, gcoop_ho_ba = eval_gec(gec_gcoop, freqs, T_len, fc_emp_u)

    ho_row = (
        eid, rem_gcomp, rem_gcoop,
        emp_ho_ba, base_ho_ba, gcomp_ho_ba, gcoop_ho_ba,
        gcomp_ho_ba - base_ho_ba, gcoop_ho_ba - base_ho_ba, base_ho_ba - emp_ho_ba,
        emp_sa, base_metrics[0], gcomp_met[0], gcoop_met[0],
        emp_sb, base_metrics[1], gcomp_met[1], gcoop_met[1],
    )

    new_rows = []
    if is_existing350:
        # Only re-simulate Col 2 (Assoc_Comp vs Sensory_Comp_Matched) for doses > 0 with fixed mutually exclusive masks!
        w_t_tot = float(np.abs(gec_comp[m_assoc_neg]).sum())
        for d in DOSES[1:]:
            gec_t, rem_t = ablate_weight_matched(gec_comp, m_assoc_neg, d * w_t_tot)
            met_t, _ = eval_gec(gec_t, freqs, T_len, fc_emp_u)
            new_rows.append((eid, age, sex, 'Assoc_Comp', d, rem_t, *met_t))

            gec_c_mat, rem_c = ablate_weight_matched(gec_comp, m_sens_neg, rem_t)
            met_c, _ = eval_gec(gec_c_mat, freqs, T_len, fc_emp_u)
            new_rows.append((eid, age, sex, 'Sensory_Comp_Matched', d, rem_c, *met_c))
        return new_rows, ho_row

    # Remaining 150 subjects: simulate ALL 5 pairs + GEC_coop_bench cleanly!
    m_long_neg  = m_neg & G['mask_long']
    m_short_neg = m_neg & G['mask_short']
    m_inter_neg = m_neg & G['mask_inter']
    m_intra_neg = m_neg & G['mask_intra']
    m_sub_neg   = m_neg & G['mask_sub']

    rng = np.random.default_rng(int(eid) % (2**31 - 1))
    ctx_neg_idx = np.flatnonzero(m_neg & G['mask_ctx'])
    n_sub_edges = int(m_sub_neg.sum())
    m_rand_neg = np.zeros((376, 376), dtype=bool)
    if len(ctx_neg_idx) > 0 and n_sub_edges > 0:
        pick = rng.choice(ctx_neg_idx, size=min(len(ctx_neg_idx), max(n_sub_edges, 200)), replace=False)
        m_rand_neg.ravel()[pick] = True

    coop_metrics, _ = eval_gec(gec_coop, freqs, T_len, fc_emp_u)
    new_rows.append((eid, age, sex, 'GEC_coop_bench', 1.0, w_neg_tot, *coop_metrics))

    pairs = [
        ('Global_Comp', 'Global_Coop_Matched',  m_neg,       m_pos),
        ('Assoc_Comp',  'Sensory_Comp_Matched', m_assoc_neg, m_sens_neg),
        ('Long_Comp',   'Short_Comp_Matched',   m_long_neg,  m_short_neg),
        ('Inter_Comp',  'Intra_Comp_Matched',   m_inter_neg, m_intra_neg),
        ('Sub_Comp',    'RandCtx_Comp_Matched', m_sub_neg,   m_rand_neg),
    ]
    for name_t, name_c, mask_t, mask_c in pairs:
        new_rows.append((eid, age, sex, name_t, 0.0, 0.0, *base_metrics))
        new_rows.append((eid, age, sex, name_c, 0.0, 0.0, *base_metrics))
        w_t_tot = float(np.abs(gec_comp[mask_t]).sum())
        for d in DOSES[1:]:
            if name_t == 'Global_Comp' and d == 1.0:
                new_rows.append((eid, age, sex, name_t, d, rem_gcomp, *gcomp_met))
                new_rows.append((eid, age, sex, name_c, d, rem_gcoop, *gcoop_met))
            else:
                gec_t, rem_t = ablate_weight_matched(gec_comp, mask_t, d * w_t_tot)
                met_t, _ = eval_gec(gec_t, freqs, T_len, fc_emp_u)
                new_rows.append((eid, age, sex, name_t, d, rem_t, *met_t))

                gec_c_mat, rem_c = ablate_weight_matched(gec_comp, mask_c, rem_t)
                met_c, _ = eval_gec(gec_c_mat, freqs, T_len, fc_emp_u)
                new_rows.append((eid, age, sex, name_c, d, rem_c, *met_c))
    return new_rows, ho_row


def main():
    t0 = time.monotonic()
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '64'))

    # 1. Load target 500 EIDs & existing 350 CSV
    cohort = {}
    with open(os.path.join(WORK_DIR, 'ablation_young500_eids.csv')) as f:
        for r in csv.DictReader(f):
            cohort[int(float(r['eid']))] = (float(r['AgeAttend_2_0']), float(r['Sex_0_0']))
    target_eids = set(cohort.keys())

    old_csv = os.path.join(WORK_DIR, 'fig7_ablation500_results.csv')
    kept_rows = []
    existing_eids = set()
    with open(old_csv) as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        for row in rdr:
            eid = int(float(row[0]))
            cond = row[3]
            dose = float(row[4])
            existing_eids.add(eid)
            # Drop ONLY old Col 2 non-zero doses; keep everything else 100% intact!
            if cond in ('Assoc_Comp', 'Sensory_Comp_Matched') and dose > 0.0:
                continue
            kept_rows.append(row)
    print(f'Target N={len(target_eids)} | Existing N={len(existing_eids)} (kept {len(kept_rows)} clean rows) | Remaining N={len(target_eids - existing_eids)}', flush=True)

    # 2. Load atlas & both brain-age models (36k for ablation CSV compatibility + heldout500 for strict audit)
    am = np.load(os.path.join(WORK_DIR, 'atlas_meta_376.npz'), allow_pickle=True)
    yeo7 = am['yeo7'].astype(np.int32)
    coords360 = am['coords360'].astype(np.float64)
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
    ho = np.load(os.path.join(WORK_DIR, 'fc_brainage_model_heldout500.npz'), allow_pickle=True)
    G['yeo7'] = yeo7; G['blk_masks'] = blk_masks
    G['iu360'] = np.triu_indices(360, 1); G['iu376'] = np.triu_indices(376, 1)
    G['ba_mean'] = ba['mean'].astype(np.float64); G['ba_scale'] = ba['scale'].astype(np.float64)
    G['ba_coef'] = ba['coef'].astype(np.float64); G['ba_intercept'] = float(ba['intercept'])
    G['ho_mean'] = ho['mean'].astype(np.float64); G['ho_scale'] = ho['scale'].astype(np.float64)
    G['ho_coef'] = ho['coef'].astype(np.float64); G['ho_intercept'] = float(ho['intercept'])

    # Static anatomical masks (FIXED: Assoc includes DAN [3,4,6,7], mutually exclusive with Sensory [1,2])
    ctx_b = np.zeros(376, dtype=bool); ctx_b[:360] = True
    sub_b = ~ctx_b
    mask_ctx = np.outer(ctx_b, ctx_b); np.fill_diagonal(mask_ctx, False)
    mask_sub = np.outer(sub_b, ctx_b) | np.outer(ctx_b, sub_b)

    assoc_n = np.zeros(376, dtype=bool); assoc_n[:360] = np.isin(yeo7, [3, 4, 6, 7])
    sens_n  = np.zeros(376, dtype=bool); sens_n[:360]  = np.isin(yeo7, [1, 2])
    raw_assoc = (np.outer(assoc_n, ctx_b) | np.outer(ctx_b, assoc_n)) & mask_ctx
    raw_sens  = (np.outer(sens_n,  ctx_b) | np.outer(ctx_b, sens_n))  & mask_ctx
    overlap_as = raw_assoc & raw_sens
    mask_assoc = raw_assoc & (~overlap_as)
    mask_sens  = raw_sens  & (~overlap_as)

    dmat = np.linalg.norm(coords360[:, None, :] - coords360[None, :, :], axis=2)
    thr_long = float(np.percentile(dmat[G['iu360']], 70.0))
    mask_long = np.zeros((376, 376), dtype=bool); mask_long[:360, :360] = (dmat >= thr_long); np.fill_diagonal(mask_long, False)
    mask_short = np.zeros((376, 376), dtype=bool); mask_short[:360, :360] = (dmat < thr_long); np.fill_diagonal(mask_short, False)

    same_net = (yeo7[:, None] == yeo7[None, :])
    mask_intra = np.zeros((376, 376), dtype=bool); mask_intra[:360, :360] = same_net; np.fill_diagonal(mask_intra, False)
    mask_inter = np.zeros((376, 376), dtype=bool); mask_inter[:360, :360] = ~same_net

    G['mask_ctx'] = mask_ctx; G['mask_sub'] = mask_sub
    G['mask_assoc'] = mask_assoc; G['mask_sens'] = mask_sens
    G['mask_long'] = mask_long; G['mask_short'] = mask_short
    G['mask_inter'] = mask_inter; G['mask_intra'] = mask_intra
    print(f'Mutually exclusive masks ready: Assoc edges={mask_assoc.sum()}, Sens edges={mask_sens.sum()}, overlap={(mask_assoc & mask_sens).sum()}', flush=True)

    # 3. Load GEC & BOLD for all 500 subjects
    found = {}
    for sp in sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*_results.npz'))):
        with np.load(sp) as d:
            eids = d['eids']
            hits = np.flatnonzero(np.isin(eids, list(target_eids)))
            if len(hits):
                gc = d['GEC_competitive']; gp = d['GEC_cooperative']; fe = d['FC_empirical']
                for i in hits:
                    found[int(eids[i])] = (gc[i].copy(), gp[i].copy(), fe[i].copy())
        if len(found) == len(target_eids):
            break
    print(f'Matched GEC for {len(found)}/{len(target_eids)} subjects in {time.monotonic()-t0:.1f}s', flush=True)

    payloads = []
    with h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_glasser_ts_2_0.mat'), 'r') as f_ctx, \
         h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat'), 'r') as f_sub:
        ctx_map = {int(e): i for i, e in enumerate(np.asarray(f_ctx['fMRI_Glasser_eID_2_0'][()]).ravel().astype(np.int64))}
        ctx_refs = f_ctx['fMRI_Glasser_TS_2_0'][()].ravel()
        sub_eids = np.asarray(f_sub['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
        sub_irefs = f_sub['fMRI_Tian_Subcortex_ID'][()].ravel()
        sub_trefs = f_sub['fMRI_Tian_Subcortex_S1_TS'][()].ravel()
        for eid in sorted(found):
            gc, gp, fe = found[eid]
            age, sex = cohort[eid]
            tc = np.asarray(f_ctx[ctx_refs[ctx_map[eid]]][()], dtype=np.float64)
            if tc.shape[0] != 360 and tc.shape[1] == 360: tc = tc.T
            ts_s = None
            for p in np.where(sub_eids == eid)[0]:
                s = ''.join(chr(int(c)) for c in f_sub[sub_irefs[p]][()].ravel())
                if s.startswith(f'{eid}_') and s.endswith('_2_0'):
                    ts_s = np.asarray(f_sub[sub_trefs[p]][()], dtype=np.float64)
                    if ts_s.shape[0] != 16 and ts_s.shape[1] == 16: ts_s = ts_s.T
                    break
            if ts_s is None: continue
            ts = np.vstack([tc, ts_s])
            freqs = extract_frequencies(ts)
            payloads.append((eid, age, sex, gc, gp, fe, freqs, int(ts.shape[1]), eid in existing_eids))
    print(f'Prepared {len(payloads)} payloads in {time.monotonic()-t0:.1f}s. Running on {workers} cores...', flush=True)

    t_sim = time.monotonic()
    all_new_rows, all_ho_rows = [], []
    with mp.Pool(processes=workers) as pool:
        for idx_done, (nrows, hrow) in enumerate(pool.imap_unordered(worker_subject, payloads, chunksize=1), 1):
            all_new_rows.extend(nrows)
            all_ho_rows.append(hrow)
            if idx_done % 50 == 0 or idx_done == len(payloads):
                el = time.monotonic() - t_sim
                print(f'  Progress: {idx_done}/{len(payloads)} subjects ({el:.1f}s elapsed)', flush=True)

    # 4. Write complete 500-subject clean CSV + held-out brain age 500 CSV
    out_csv = os.path.join(WORK_DIR, 'fig7_ablation500_results_clean500.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(kept_rows)
        w.writerows(all_new_rows)

    all_ho_rows.sort(key=lambda r: r[0])
    ho_csv = os.path.join(WORK_DIR, 'fig7_heldout_brainage_500.csv')
    ho_hdr = [
        'eid', 'comp_removed_w', 'coop_removed_w',
        'Emp_BrainAge', 'Sim_Base_BrainAge', 'Sim_Comp_BrainAge', 'Sim_Coop_BrainAge',
        'Delta_Comp_BrainAge', 'Delta_Coop_BrainAge', 'DomainShift_SimMinusEmp',
        'Emp_Seg_All', 'Sim_Base_Seg_All', 'Sim_Comp_Seg_All', 'Sim_Coop_Seg_All',
        'Emp_Seg_Assoc', 'Sim_Base_Seg_Assoc', 'Sim_Comp_Seg_Assoc', 'Sim_Coop_Seg_Assoc',
    ]
    with open(ho_csv, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(ho_hdr); w.writerows(all_ho_rows)

    arr = np.array([r[3:10] for r in all_ho_rows], dtype=float)
    print(f'ALL_DONE in {time.monotonic()-t0:.1f}s! Clean500 rows={len(kept_rows)+len(all_new_rows)} -> {out_csv}', flush=True)
    print(f'HeldOut500 (N={len(all_ho_rows)}): Delta_Comp_BA={arr[:,4].mean():+.3f} yr, Delta_Coop_BA={arr[:,5].mean():+.3f} yr, DomainShift={arr[:,6].mean():+.3f} yr', flush=True)


if __name__ == '__main__':
    main()
