#!/usr/bin/env python3
"""
Step 1: Full-Cohort Streaming Feature Extraction (39,346 UKB scans: Inst2 36,521 + Inst3 2,825).

2-Pass Parallel Design (runs in ~3-5 min on 64c512g):
  Pass 1: Aggregate group-mean 376x376 matrices (Inst2 all, 4 age bins, 2 sexes),
          exact 376-node regional model-fit fidelity r_region (Inst2 & Inst3),
          exact SC_prevalence -> Consensus SC Mask (>=50%),
          canonical 36,521-subject Diffusion-Map S-A Axis (10 decile bins),
          and 10 physical Euclidean distance decile bins.
  Pass 2: Extract full subject-level feature tables (Parquet + CSV),
          376-node individual strength arrays (float32),
          exact N~2,700 paired Inst2<->Inst3 cross-year fingerprinting (Top-1 Acc & I_diff)
          and ICC(2,1) across all macro/network/subcortical/bin features,
          plus merged QC & error tables.
"""
import os, sys, glob, time, csv, argparse
import multiprocessing as mp
import numpy as np
import h5py
from scipy.spatial.distance import pdist, squareform

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

BASE = os.path.expanduser('~/WULab/Lifespan_GEC')
UKB  = os.path.expanduser('~/Data/UKBiobank')
OUT_BASE = os.path.join(BASE, 'outputs/full_cohort_fbc376')
STEP1_DIR = os.path.join(OUT_BASE, 'step1_extracted')
PROD_DIR = os.path.join(BASE, 'production')

THR_COMP = 0.0002
NET_NAMES = ['Vis', 'SMN', 'DAN', 'SN', 'Lim', 'FPN', 'DMN', 'Sub']

SUB_CIRCUITS = {
    'Hipp':     [360, 368],
    'Thalamus': [362, 363, 370, 371],
    'Striatum': [366, 367, 374, 375],
    'Amygdala': [361, 369],
    'GP_NAc':   [364, 365, 372, 373],
    'SubHi':    [360, 362, 363, 366, 367, 368, 370, 371, 374, 375],
}

# Global state for worker processes (fork-inherited on Linux, zero-copy)
G_CTX = {}

def load_dmri_map(inst):
    fp = os.path.join(UKB, f'dMRI/ukb_glasser+s1_tract_{inst}_0_sift2_fbc.mat')
    f = h5py.File(fp, 'r')
    eids = np.asarray(f[f'dMRI_Glasser_S1_eID_{inst}_0'][()]).ravel().astype(np.int64)
    refs = f[f'connectome_sift2_fbc_10M_{inst}_0'][()].ravel()
    emap = {int(e): i for i, e in enumerate(eids)}
    return f, refs, emap

def row_offdiag_corr(A, B):
    """Exact row-wise Pearson correlation between 376x376 matrices A and B excluding diagonal j==i."""
    n = A.shape[0]
    mask = ~np.eye(n, dtype=bool)
    a = A[mask].reshape(n, n - 1).astype(np.float64)
    b = B[mask].reshape(n, n - 1).astype(np.float64)
    am = a - a.mean(axis=1, keepdims=True)
    bm = b - b.mean(axis=1, keepdims=True)
    num = np.sum(am * bm, axis=1)
    den = np.sqrt(np.sum(am * am, axis=1) * np.sum(bm * bm, axis=1))
    out = np.zeros(n, dtype=np.float64)
    ok = den > 1e-12
    out[ok] = num[ok] / den[ok]
    return out

def compute_canonical_sa_axis(fc360, yeo7):
    """Compute canonical Diffusion Map S-A Axis (unimodal Vis/SMN -> transmodal FPN/DMN) on 360x360 FC."""
    n = 360
    W = fc360.copy().astype(np.float64)
    np.fill_diagonal(W, 0.0)
    # Row-wise top 10% thresholding (Margulies et al., 2016)
    for i in range(n):
        thr = np.percentile(W[i], 90.0)
        W[i, W[i] < thr] = 0.0
    # Cosine similarity affinity
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Wn = W / norms
    aff = Wn @ Wn.T
    aff = np.clip(aff, 0.0, None)
    # Diffusion map (alpha = 0.5)
    d = aff.sum(axis=1)
    d_inv_a = np.power(d, -0.5)
    aff_a = (aff * d_inv_a[:, None]) * d_inv_a[None, :]
    d2 = aff_a.sum(axis=1)
    d2_inv_sqrt = np.power(d2, -0.5)
    M = (aff_a * d2_inv_sqrt[:, None]) * d2_inv_sqrt[None, :]
    evals, evecs = np.linalg.eigh(M)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]
    # Top 3 non-trivial gradients (indices 1, 2, 3)
    grads = (evecs[:, 1:4] * d2_inv_sqrt[:, None])
    vis_m = (yeo7 == 1); smn_m = (yeo7 == 2); assoc_m = np.isin(yeo7, [6, 7])
    best_k, best_score, best_sign = 0, -1e9, 1.0
    for k in range(3):
        g = grads[:, k]
        g = (g - g.mean()) / (g.std() + 1e-12)
        for sgn in (1.0, -1.0):
            gs = g * sgn
            # Canonical S-A axis places BOTH Vis and SMN below FPN/DMN
            score = min(gs[assoc_m].mean() - gs[vis_m].mean(),
                        gs[assoc_m].mean() - gs[smn_m].mean())
            if score > best_score:
                best_score = score
                best_k = k
                best_sign = sgn
    sa = grads[:, best_k] * best_sign
    sa = (sa - sa.mean()) / (sa.std() + 1e-12)
    return sa, grads, evals[1:6], best_k + 1

def pass1_worker(args):
    inst, npz_path = args
    d = np.load(npz_path)
    eids = d['eids']
    gec_c = d['GEC_competitive']
    gec_p = d['GEC_cooperative']
    fc_e  = d['FC_empirical']
    fcs_c = d['FC_sim_competitive']
    N = len(eids)

    f_dmri, dmri_refs, dmri_map = load_dmri_map(inst)

    sum_pos = np.zeros((376, 376), dtype=np.float64)
    sum_neg = np.zeros((376, 376), dtype=np.float64)
    sum_coop = np.zeros((376, 376), dtype=np.float64)
    sum_fc_e = np.zeros((376, 376), dtype=np.float64)
    sum_fcs_c = np.zeros((376, 376), dtype=np.float64)
    sum_fbc = np.zeros((376, 376), dtype=np.float64)
    sum_sc_pres = np.zeros((376, 376), dtype=np.float64)
    sum_rreg = np.zeros(376, dtype=np.float64)
    sum_rreg2 = np.zeros(376, dtype=np.float64)

    # Age-bin (4) and Sex (2) accumulators for Inst2 only
    do_strata = (inst == 2)
    age_map = G_CTX['age_map']
    sex_map = G_CTX['sex_map']
    if do_strata:
        age_cnt = np.zeros(4, dtype=np.int64)
        age_pos = np.zeros((4, 376, 376), dtype=np.float64)
        age_neg = np.zeros((4, 376, 376), dtype=np.float64)
        age_fc  = np.zeros((4, 376, 376), dtype=np.float64)
        sex_cnt = np.zeros(2, dtype=np.int64)
        sex_pos = np.zeros((2, 376, 376), dtype=np.float64)
        sex_neg = np.zeros((2, 376, 376), dtype=np.float64)
    else:
        age_cnt = age_pos = age_neg = age_fc = sex_cnt = sex_pos = sex_neg = None

    for i in range(N):
        eid = int(eids[i])
        gc = gec_c[i]
        gp = gec_p[i]
        fe = fc_e[i]
        fsc = fcs_c[i]
        wpos = np.maximum(gc, 0.0)
        wneg = np.maximum(-gc, 0.0)

        sum_pos += wpos
        sum_neg += wneg
        sum_coop += gp
        sum_fc_e += fe
        sum_fcs_c += fsc

        sc = np.asarray(f_dmri[dmri_refs[dmri_map[eid]]][()], dtype=np.float64).T
        sc = 0.5 * (sc + sc.T)
        np.fill_diagonal(sc, 0.0)
        sum_fbc += sc
        sum_sc_pres += (sc > 0).astype(np.float64)

        rr = row_offdiag_corr(fe, fsc)
        sum_rreg += rr
        sum_rreg2 += rr * rr

        if do_strata:
            ag = age_map.get(eid, np.nan)
            if np.isfinite(ag):
                b = 0 if ag < 55 else (1 if ag < 65 else (2 if ag < 75 else 3))
                age_cnt[b] += 1
                age_pos[b] += wpos
                age_neg[b] += wneg
                age_fc[b]  += fe
            sx = sex_map.get(eid, -1)
            if sx in (0, 1):
                sex_cnt[sx] += 1
                sex_pos[sx] += wpos
                sex_neg[sx] += wneg

    f_dmri.close()
    return (inst, N, sum_pos, sum_neg, sum_coop, sum_fc_e, sum_fcs_c, sum_fbc,
            sum_sc_pres, sum_rreg, sum_rreg2,
            age_cnt, age_pos, age_neg, age_fc, sex_cnt, sex_pos, sex_neg)

def compute_emp_segregation(fc360, yeo7):
    """Chan et al. (2014) system segregation on positive Fisher-z cortical FC."""
    fc_pos = np.clip(fc360, 0.0, 0.9999)
    z = np.arctanh(fc_pos)
    np.fill_diagonal(z, 0.0)
    segs = []
    assoc_segs = []
    for k in range(1, 8):
        in_m = (yeo7 == k)
        out_m = ~in_m
        # Within (upper tri)
        sub_w = z[np.ix_(in_m, in_m)]
        iu = np.triu_indices(sub_w.shape[0], 1)
        zw = sub_w[iu].mean()
        zb = z[np.ix_(in_m, out_m)].mean()
        if zw > 1e-8:
            s = (zw - zb) / zw
            segs.append(s)
            if k in (3, 4, 6, 7):  # DAN, SN, FPN, DMN
                assoc_segs.append(s)
    return float(np.mean(segs)) if segs else np.nan, float(np.mean(assoc_segs)) if assoc_segs else np.nan

def pass2_worker(args):
    inst, npz_path = args
    d = np.load(npz_path)
    eids = d['eids']
    gec_c = d['GEC_competitive']
    gec_p = d['GEC_cooperative']
    fc_e  = d['FC_empirical']
    fcs_c = d['FC_sim_competitive']
    N = len(eids)

    qc_path = npz_path.replace('_results.npz', '_qc.csv')
    qc_map = {}
    with open(qc_path, 'r', newline='') as fq:
        for r in csv.DictReader(fq):
            qc_map[int(float(r['eid']))] = r

    f_dmri, dmri_refs, dmri_map = load_dmri_map(inst)

    yeo7 = G_CTX['yeo7']
    net8 = G_CTX['net8']
    cons_mask = G_CTX['cons_mask']
    cons_ctx_mask = G_CTX['cons_ctx_mask']
    blk_masks = G_CTX['blk_masks']
    blk_cons_masks = G_CTX['blk_cons_masks']
    dist_masks = G_CTX['dist_masks']
    sa_bins = G_CTX['sa_bins']
    paired_set = G_CTX['paired_eids']
    iu376 = G_CTX['iu376']
    iu360 = G_CTX['iu360']
    off360 = G_CTX['off360']
    off376 = G_CTX['off376']
    inter_mask = G_CTX['inter_mask']
    intra_mask = G_CTX['intra_mask']
    sub_idx = np.arange(360, 376)
    ctx_idx = np.arange(0, 360)

    rows = []
    node_comp = np.zeros((N, 376), dtype=np.float32)
    node_coop = np.zeros((N, 376), dtype=np.float32)

    paired_vecs = {}

    for i in range(N):
        eid = int(eids[i])
        gc = gec_c[i].astype(np.float64)
        gp = gec_p[i].astype(np.float64)
        fe = fc_e[i].astype(np.float64)
        fsc = fcs_c[i].astype(np.float64)

        sc = np.asarray(f_dmri[dmri_refs[dmri_map[eid]]][()], dtype=np.float64).T
        sc = 0.5 * (sc + sc.T)
        np.fill_diagonal(sc, 0.0)
        sc_pos = (sc > 0)

        wpos = np.maximum(gc, 0.0)
        wneg_raw = np.maximum(-gc, 0.0)
        wneg = np.where(wneg_raw > THR_COMP, wneg_raw, 0.0)

        # Regional fit
        rr = row_offdiag_corr(fe, fsc)
        r_ctx = float(rr[:360].mean())
        r_sub = float(rr[360:].mean())

        # Node strength (376)
        nc = 0.5 * (wneg.sum(axis=1) + wneg.sum(axis=0)) / 375.0
        np_s = 0.5 * (wpos.sum(axis=1) + wpos.sum(axis=0)) / 375.0
        node_comp[i] = nc.astype(np.float32)
        node_coop[i] = np_s.astype(np.float32)

        # Start row with QC columns
        qrow = qc_map[eid]
        row = {
            'eid': eid, 'instance': inst,
            'r_comp': float(qrow['r_comp']),
            'r_coop': float(qrow['r_coop']),
            'delta_r': float(qrow['r_comp']) - float(qrow['r_coop']),
            'r_comp_cortex': r_ctx,
            'r_comp_subcort': r_sub,
            'converged_comp': int(qrow['converged_comp']),
            'converged_coop': int(qrow['converged_coop']),
            'meta_emp': float(qrow['meta_emp']),
            'meta_comp': float(qrow['meta_comp']),
            'meta_coop': float(qrow['meta_coop']),
            'sc_nnz': int(qrow['sc_nnz']),
            'sc_mean': float(qrow['sc_mean']),
            'sc_max': float(qrow['sc_max']),
            'sc_sum': float(sc[iu376].sum()),
            'global_fc_emp': float(qrow['global_fc_emp']),
            'global_fc_comp': float(qrow['global_fc_comp']),
            'global_fc_coop': float(qrow['global_fc_coop']),
        }

        # --- Macro 5 core endophenotypes + sensitivities ---
        wneg_ctx = wneg[:360, :360]
        wpos_ctx = wpos[:360, :360]
        wneg_raw_ctx = wneg_raw[:360, :360]
        sc_ctx = sc_pos[:360, :360]

        ctx_comp_w = float(wneg_ctx[off360].mean())
        ctx_coop_w = float(wpos_ctx[off360].mean())
        ctx_comp_thr0 = float(wneg_raw_ctx[off360].mean())
        ctx_comp_thr0005 = float(np.where(wneg_raw_ctx > 0.0005, wneg_raw_ctx, 0.0)[off360].mean())
        sc_ctx_nz = sc_ctx & off360
        n_sc_ctx = int(sc_ctx_nz.sum())
        ctx_comp_p = float((wneg_ctx[sc_ctx_nz] > 0).mean()) if n_sc_ctx > 0 else np.nan
        ctx_comp_cond = float(wneg_ctx[sc_ctx_nz].mean()) if n_sc_ctx > 0 else np.nan
        ctx_comp_cons = float(wneg_ctx[cons_ctx_mask].mean())
        ctx_coop_cons = float(wpos_ctx[cons_ctx_mask].mean())

        # Edge-level competitive asymmetry on cortex
        aij = wneg_ctx[iu360]
        aji = wneg_ctx.T[iu360]
        s_pair = aij + aji
        valid_p = s_pair > (2.0 * THR_COMP)
        comp_asym = float((np.abs(aij[valid_p] - aji[valid_p]) / s_pair[valid_p]).mean()) if np.any(valid_p) else np.nan

        # Whole-brain asymmetry
        aij_w = wneg[iu376]
        aji_w = wneg.T[iu376]
        sp_w = aij_w + aji_w
        vp_w = sp_w > (2.0 * THR_COMP)
        wb_asym = float((np.abs(aij_w[vp_w] - aji_w[vp_w]) / sp_w[vp_w]).mean()) if np.any(vp_w) else np.nan

        inter_comp = float(wneg_ctx[inter_mask].mean())
        intra_comp = float(wneg_ctx[intra_mask].mean())

        row.update({
            'Cortex_Comp_W': ctx_comp_w,
            'Comp_Asymmetry': comp_asym,
            'Comp_Coop_Balance': ctx_comp_w / (ctx_coop_w + ctx_comp_w + 1e-12),
            'Inter_Comp_W': inter_comp,
            'Intra_Comp_W': intra_comp,
            'Inter_vs_Intra_Comp': inter_comp / (intra_comp + 1e-12),
            'Coop_Control_W': ctx_coop_w,
            'CoopModel_W': float(np.maximum(gp[:360, :360], 0.0)[off360].mean()),
            'Cortex_Comp_P': ctx_comp_p,
            'Cortex_Comp_W_cond': ctx_comp_cond,
            'Cortex_Comp_W_thr0': ctx_comp_thr0,
            'Cortex_Comp_W_thr0005': ctx_comp_thr0005,
            'Cortex_Comp_Consensus': ctx_comp_cons,
            'Cortex_Coop_Consensus': ctx_coop_cons,
            'WholeBrain_Comp_W': float(wneg[off376].mean()),
            'WholeBrain_Coop_W': float(wpos[off376].mean()),
            'WholeBrain_Comp_Asym': wb_asym,
            'WholeBrain_Comp_Consensus': float(wneg[cons_mask].mean()),
        })

        # --- 36 symmetric 8x8 network blocks ---
        for (a, b), m in blk_masks.items():
            key = f'blk_{NET_NAMES[a]}_{NET_NAMES[b]}'
            row[f'{key}_comp_w'] = float(wneg[m].mean())
            row[f'{key}_coop_w'] = float(wpos[m].mean())
            m_sc = m & sc_pos
            row[f'{key}_comp_cond'] = float(wneg[m_sc].mean()) if np.any(m_sc) else 0.0
            mc = blk_cons_masks[(a, b)]
            row[f'{key}_comp_cons'] = float(wneg[mc].mean()) if np.any(mc) else np.nan
            row[f'{key}_fbc'] = float(sc[m].mean())
            row[f'{key}_fc'] = float(fe[m].mean())

        # Directed Subcortex -> Cortex net flow (all 16 nuclei)
        sub_out_comp = float(wneg[np.ix_(sub_idx, ctx_idx)].mean())
        sub_in_comp  = float(wneg[np.ix_(ctx_idx, sub_idx)].mean())
        sub_out_coop = float(wpos[np.ix_(sub_idx, ctx_idx)].mean())
        sub_in_coop  = float(wpos[np.ix_(ctx_idx, sub_idx)].mean())
        row['Sub_to_Cortex_NetFlow_comp'] = sub_out_comp - sub_in_comp
        row['Sub_to_Cortex_NetFlow_coop'] = sub_out_coop - sub_in_coop

        # --- 5 intact anatomical subcortical sub-circuits + SubHi sensitivity ---
        for sname, sidx in SUB_CIRCUITS.items():
            s_out_c = float(wneg[np.ix_(sidx, ctx_idx)].mean())
            s_in_c  = float(wneg[np.ix_(ctx_idx, sidx)].mean())
            s_out_p = float(wpos[np.ix_(sidx, ctx_idx)].mean())
            s_in_p  = float(wpos[np.ix_(ctx_idx, sidx)].mean())
            row[f'sub_{sname}_comp_w'] = 0.5 * (s_out_c + s_in_c)
            row[f'sub_{sname}_coop_w'] = 0.5 * (s_out_p + s_in_p)
            row[f'sub_{sname}_netflow_comp'] = s_out_c - s_in_c
            row[f'sub_{sname}_fbc'] = float(sc[np.ix_(sidx, ctx_idx)].mean())
            row[f'sub_{sname}_fc']  = float(fe[np.ix_(sidx, ctx_idx)].mean())

        # --- 10 physical distance bins ---
        for k, dm in enumerate(dist_masks, 1):
            row[f'dist{k:02d}_comp_w'] = float(wneg_ctx[dm].mean())
            row[f'dist{k:02d}_coop_w'] = float(wpos_ctx[dm].mean())
            row[f'dist{k:02d}_fbc'] = float(sc[:360, :360][dm].mean())
            row[f'dist{k:02d}_fc'] = float(fe[:360, :360][dm].mean())

        # --- 10 canonical S-A axis bins ---
        wneg_in_ctx = wneg_ctx.sum(axis=0) / 359.0
        wneg_out_ctx = wneg_ctx.sum(axis=1) / 359.0
        wpos_node_ctx = 0.5 * (wpos_ctx.sum(axis=0) + wpos_ctx.sum(axis=1)) / 359.0
        for k, b_idx in enumerate(sa_bins, 1):
            row[f'sa{k:02d}_comp_node'] = float(0.5 * (wneg_in_ctx[b_idx].mean() + wneg_out_ctx[b_idx].mean()))
            row[f'sa{k:02d}_comp_in']   = float(wneg_in_ctx[b_idx].mean())
            row[f'sa{k:02d}_comp_out']  = float(wneg_out_ctx[b_idx].mean())
            row[f'sa{k:02d}_coop_node'] = float(wpos_node_ctx[b_idx].mean())

        # --- Empirical FC topology controls ---
        fe_ctx = fe[:360, :360]
        seg_all, seg_assoc = compute_emp_segregation(fe_ctx, yeo7)
        fe_u = fe_ctx[iu360]
        row['Emp_Seg_All'] = seg_all
        row['Emp_Seg_Assoc'] = seg_assoc
        row['Emp_FC_Pos_Mean'] = float(np.maximum(fe_u, 0.0).mean())
        row['Emp_FC_Neg_Mean'] = float(np.maximum(-fe_u, 0.0).mean())
        row['Emp_FBC_Cortex_Mean'] = float(sc[:360, :360][iu360].mean())

        rows.append(row)

        # Save compact upper-tri vectors for paired Inst2<->Inst3 fingerprinting
        if eid in paired_set:
            # Symmetrized GEC_comp (for edge-level fingerprint) + directed? Use upper tri of symmetrized + raw offdiag?
            # Using upper triangle of 0.5*(M+M.T) for GEC matches FC/FBC dimension (70,500) cleanly;
            # also store full directed GEC_comp_neg? Actually 70,500 float32 = 282 KB/subj -> 2700 = 760 MB!
            # Keep directed GEC_comp as upper+lower? Let's keep symmetrized (0.5*(gc+gc.T))[iu376] AND directed!
            # Better yet: 0.5*(gc+gc.T)[iu376] is standard; let's check both directed (full offdiag? 141k -> 1.5 GB, totally fine in 512 GB RAM!)
            paired_vecs[eid] = (
                (0.5 * (gc + gc.T))[iu376].astype(np.float32),
                (0.5 * (gp + gp.T))[iu376].astype(np.float32),
                fe[iu376].astype(np.float32),
                sc[iu376].astype(np.float32),
            )

    f_dmri.close()
    return (inst, eids.astype(np.int64), rows, node_comp, node_coop, paired_vecs)

def compute_fingerprint(V2, V3):
    """Exact cross-year Top-1 accuracy and I_diff (Finn et al. / Amico & Goni)."""
    # Row-standardize
    v2 = V2 - V2.mean(axis=1, keepdims=True)
    v2 /= (np.linalg.norm(v2, axis=1, keepdims=True) + 1e-12)
    v3 = V3 - V3.mean(axis=1, keepdims=True)
    v3 /= (np.linalg.norm(v3, axis=1, keepdims=True) + 1e-12)
    C = v2 @ v3.T  # N x N
    n = C.shape[0]
    acc_2to3 = float(np.mean(np.argmax(C, axis=1) == np.arange(n)))
    acc_3to2 = float(np.mean(np.argmax(C, axis=0) == np.arange(n)))
    i_self = float(np.diag(C).mean())
    mask = ~np.eye(n, dtype=bool)
    i_others = float(C[mask].mean())
    i_diff = 100.0 * (i_self - i_others)
    return {'acc_2to3': acc_2to3, 'acc_3to2': acc_3to2, 'acc_mean': 0.5*(acc_2to3+acc_3to2),
            'i_self': i_self, 'i_others': i_others, 'i_diff': i_diff}

def compute_icc21(x, y):
    """Two-way random effects, single measures, absolute agreement ICC(2,1)."""
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 10:
        return np.nan, np.nan, n
    Y = np.column_stack([x, y])
    k = 2.0
    grand = Y.mean()
    row_means = Y.mean(axis=1)
    col_means = Y.mean(axis=0)
    ssr = k * np.sum((row_means - grand) ** 2)
    ssc = n * np.sum((col_means - grand) ** 2)
    sst = np.sum((Y - grand) ** 2)
    sse = sst - ssr - ssc
    msr = ssr / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    icc = (msr - mse) / den if den > 1e-15 else np.nan
    r_pearson = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else np.nan
    return float(icc), r_pearson, int(n)

def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=32)
    args = ap.parse_args()

    os.makedirs(STEP1_DIR, exist_ok=True)
    atlas = np.load(os.path.join(PROD_DIR, 'atlas_meta_376.npz'), allow_pickle=True)
    yeo7 = atlas['yeo7'].astype(np.int32)
    roi_names = atlas['roi_names'].astype(str)
    coords360 = atlas['coords360'].astype(np.float64)
    net8 = np.concatenate([yeo7 - 1, np.full(16, 7, dtype=np.int32)])  # 0..7

    # Load Age/Sex map from qc_eids_inst2.csv
    age_map, sex_map = {}, {}
    with open(os.path.join(PROD_DIR, 'qc_eids_inst2.csv'), 'r', newline='') as fq2:
        for r in csv.DictReader(fq2):
            e = int(float(r['eid']))
            age_map[e] = float(r['AgeAttend_2_0']) if r['AgeAttend_2_0'] != '' else np.nan
            sex_map[e] = int(float(r['Sex_0_0'])) if r['Sex_0_0'] != '' else -1

    shards_inst2 = sorted(glob.glob(os.path.join(OUT_BASE, 'inst2/shard_*_results.npz')))
    shards_inst3 = sorted(glob.glob(os.path.join(OUT_BASE, 'inst3/shard_*_results.npz')))
    print(f'Found {len(shards_inst2)} Inst2 shards and {len(shards_inst3)} Inst3 shards. Workers={args.workers}')

    # Merge QC & Error logs first
    def merge_csvs(paths, out_fp):
        rows_all, header = [], None
        for p in paths:
            with open(p, 'r', newline='') as f:
                rd = csv.reader(f)
                h = next(rd, None)
                if h is None: continue
                if header is None: header = h
                for row in rd:
                    if row: rows_all.append(row)
        with open(out_fp, 'w', newline='') as f:
            w = csv.writer(f)
            if header: w.writerow(header)
            w.writerows(rows_all)
        return len(rows_all), header, rows_all

    eids_by_inst = {}
    for inst_name in ['inst2', 'inst3']:
        qcs = sorted(glob.glob(os.path.join(OUT_BASE, f'{inst_name}/shard_*_qc.csv')))
        errs = sorted(glob.glob(os.path.join(OUT_BASE, f'{inst_name}/shard_*_errors.csv')))
        nq, hq, rq = merge_csvs(qcs, os.path.join(STEP1_DIR, f'full_cohort_qc_{inst_name}.csv'))
        ne, _, _ = merge_csvs(errs, os.path.join(STEP1_DIR, f'full_cohort_errors_{inst_name}.csv'))
        eid_idx = hq.index('eid')
        eids_by_inst[inst_name] = set(int(float(r[eid_idx])) for r in rq)
        print(f'  [{inst_name}] Merged QC={nq}, Errors={ne}')

    paired_eids = sorted(eids_by_inst['inst2'] & eids_by_inst['inst3'])
    print(f'  Paired longitudinal Inst2<->Inst3 subjects: N = {len(paired_eids)}')

    # ================== PASS 1 ==================
    print('\n--- [Pass 1] Group matrices, SC prevalence, r_region, S-A axis, Distance bins ---')
    t1 = time.time()
    G_CTX['age_map'] = age_map
    G_CTX['sex_map'] = sex_map
    jobs1 = [(2, p) for p in shards_inst2] + [(3, p) for p in shards_inst3]
    with mp.Pool(args.workers) as pool:
        res1 = pool.map(pass1_worker, jobs1)

    n2 = 0
    s_pos2 = np.zeros((376, 376)); s_neg2 = np.zeros((376, 376)); s_coop2 = np.zeros((376, 376))
    s_fce2 = np.zeros((376, 376)); s_fsc2 = np.zeros((376, 376)); s_fbc2 = np.zeros((376, 376))
    s_pres2 = np.zeros((376, 376)); s_rr2 = np.zeros(376); s_rr2_sq = np.zeros(376)
    age_cnt = np.zeros(4, dtype=np.int64)
    age_pos = np.zeros((4, 376, 376)); age_neg = np.zeros((4, 376, 376)); age_fc = np.zeros((4, 376, 376))
    sex_cnt = np.zeros(2, dtype=np.int64)
    sex_pos = np.zeros((2, 376, 376)); sex_neg = np.zeros((2, 376, 376))

    n3 = 0
    s_rr3 = np.zeros(376); s_rr3_sq = np.zeros(376)

    for r in res1:
        inst, N, sp, sn, sc_m, sfe, sfsc, sfbc, spres, srr, srr2, ac, ap_m, an_m, afc, sxc, sxp, sxn = r
        if inst == 2:
            n2 += N
            s_pos2 += sp; s_neg2 += sn; s_coop2 += sc_m
            s_fce2 += sfe; s_fsc2 += sfsc; s_fbc2 += sfbc
            s_pres2 += spres; s_rr2 += srr; s_rr2_sq += srr2
            age_cnt += ac; age_pos += ap_m; age_neg += an_m; age_fc += afc
            sex_cnt += sxc; sex_pos += sxp; sex_neg += sxn
        else:
            n3 += N
            s_rr3 += srr; s_rr3_sq += srr2

    mean_pos2 = s_pos2 / n2
    mean_neg2 = s_neg2 / n2
    mean_coop2 = s_coop2 / n2
    mean_fce2 = s_fce2 / n2
    mean_fsc2 = s_fsc2 / n2
    mean_fbc2 = s_fbc2 / n2
    sc_prev2  = s_pres2 / n2

    r_reg2_mean = s_rr2 / n2
    r_reg2_sd   = np.sqrt(np.maximum(s_rr2_sq / n2 - r_reg2_mean**2, 0.0))
    r_reg3_mean = s_rr3 / n3
    r_reg3_sd   = np.sqrt(np.maximum(s_rr3_sq / n3 - r_reg3_mean**2, 0.0))

    for b in range(4):
        if age_cnt[b] > 0:
            age_pos[b] /= age_cnt[b]; age_neg[b] /= age_cnt[b]; age_fc[b] /= age_cnt[b]
    for sx in range(2):
        if sex_cnt[sx] > 0:
            sex_pos[sx] /= sex_cnt[sx]; sex_neg[sx] /= sex_cnt[sx]

    # Canonical 36,521-subject S-A axis
    sa_axis, fc_grads3, sa_evals, sa_comp_idx = compute_canonical_sa_axis(mean_fce2[:360, :360], yeo7)
    sa_order = np.argsort(sa_axis)
    sa_bins = [sa_order[k*36:(k+1)*36] for k in range(10)]
    print(f'  Pass 1 done in {time.time()-t1:.1f}s | Inst2 N={n2}, Inst3 N={n3}')
    print(f'  Canonical S-A axis selected: Diffusion Comp {sa_comp_idx} (evals={np.round(sa_evals[:3], 4)})')
    for k in range(1, 8):
        print(f'    Yeo {k} ({NET_NAMES[k-1]:3s}): mean S-A = {sa_axis[yeo7==k].mean():+.3f}')
    print('  Subcortical r_region (Inst2 N=36,521):')
    for i in range(360, 376):
        print(f'    {roi_names[i]:10s}: {r_reg2_mean[i]:.3f} +/- {r_reg2_sd[i]:.3f}')

    # Consensus SC mask (>= 50% prevalence, off-diagonal)
    off376 = ~np.eye(376, dtype=bool)
    off360 = ~np.eye(360, dtype=bool)
    cons_mask = (sc_prev2 >= 0.50) & off376
    cons_ctx_mask = (sc_prev2[:360, :360] >= 0.50) & off360
    print(f'  Consensus SC Mask (>=50%): {cons_mask.sum()//2} undirected edges ({cons_ctx_mask.sum()//2} cortical)')

    # 10 Physical Distance Decile Bins on cortical edges with SC_prevalence >= 0.10
    D360 = squareform(pdist(coords360))
    iu360 = np.triu_indices(360, 1)
    valid_d = (sc_prev2[:360, :360][iu360] >= 0.10)
    d_vals = D360[iu360][valid_d]
    dist_edges = np.quantile(d_vals, np.linspace(0, 1, 11))
    dist_masks = []
    for k in range(10):
        lo, hi = dist_edges[k], dist_edges[k+1]
        if k < 9:
            m = (D360 >= lo) & (D360 < hi) & (sc_prev2[:360, :360] >= 0.10) & off360
        else:
            m = (D360 >= lo) & (D360 <= hi) & (sc_prev2[:360, :360] >= 0.10) & off360
        dist_masks.append(m)
    print(f'  10 Distance bins (mm): {np.round(dist_edges, 1)}')

    # Save Group Matrices & Node Meta NPZ
    np.savez_compressed(
        os.path.join(STEP1_DIR, 'ukb_gec_group_matrices.npz'),
        n_inst2=n2, n_inst3=n3,
        GEC_comp_pos=mean_pos2.astype(np.float32),
        GEC_comp_neg=mean_neg2.astype(np.float32),
        GEC_coop=mean_coop2.astype(np.float32),
        FC_emp=mean_fce2.astype(np.float32),
        FC_sim_comp=mean_fsc2.astype(np.float32),
        FBC=mean_fbc2.astype(np.float32),
        SC_prevalence=sc_prev2.astype(np.float32),
        age_counts=age_cnt,
        age_GEC_comp_pos=age_pos.astype(np.float32),
        age_GEC_comp_neg=age_neg.astype(np.float32),
        age_FC_emp=age_fc.astype(np.float32),
        sex_counts=sex_cnt,
        sex_GEC_comp_pos=sex_pos.astype(np.float32),
        sex_GEC_comp_neg=sex_neg.astype(np.float32),
        r_region_inst2_mean=r_reg2_mean.astype(np.float32),
        r_region_inst2_sd=r_reg2_sd.astype(np.float32),
        r_region_inst3_mean=r_reg3_mean.astype(np.float32),
        r_region_inst3_sd=r_reg3_sd.astype(np.float32),
        sa_axis_360=sa_axis.astype(np.float32),
        fc_grads3_360=fc_grads3.astype(np.float32),
        sa_bin_indices=np.array(sa_bins, dtype=np.int32),
        dist_bin_edges_mm=dist_edges.astype(np.float32),
        yeo7=yeo7, net8=net8, roi_names=roi_names, coords360=coords360,
    )

    # ================== PASS 2 ==================
    print('\n--- [Pass 2] Subject-level feature extraction, 376-node strength, longitudinal fingerprint & ICC ---')
    t2 = time.time()

    blk_masks, blk_cons_masks = {}, {}
    for a in range(8):
        ia = (net8 == a)
        for b in range(a, 8):
            ib = (net8 == b)
            if a == b:
                m = np.outer(ia, ib) & off376
            else:
                m = (np.outer(ia, ib) | np.outer(ib, ia)) & off376
            blk_masks[(a, b)] = m
            blk_cons_masks[(a, b)] = m & cons_mask

    inter_mask = np.zeros((360, 360), dtype=bool)
    inter_mask[:180, 180:] = True
    inter_mask[180:, :180] = True
    intra_mask = (~inter_mask) & off360

    G_CTX.update({
        'yeo7': yeo7, 'net8': net8,
        'cons_mask': cons_mask, 'cons_ctx_mask': cons_ctx_mask,
        'blk_masks': blk_masks, 'blk_cons_masks': blk_cons_masks,
        'dist_masks': dist_masks, 'sa_bins': sa_bins,
        'paired_eids': set(paired_eids),
        'iu376': np.triu_indices(376, 1),
        'iu360': iu360, 'off360': off360, 'off376': off376,
        'inter_mask': inter_mask, 'intra_mask': intra_mask,
    })

    jobs2 = [(2, p) for p in shards_inst2] + [(3, p) for p in shards_inst3]
    with mp.Pool(args.workers) as pool:
        res2 = pool.map(pass2_worker, jobs2)

    rows2, rows3 = [], []
    eids2_l, nc2_l, np2_l = [], [], []
    eids3_l, nc3_l, np3_l = [], [], []
    pvec2, pvec3 = {}, {}

    for inst, eids_s, rows_s, nc_s, np_s, pvecs in res2:
        if inst == 2:
            rows2.extend(rows_s)
            eids2_l.append(eids_s); nc2_l.append(nc_s); np2_l.append(np_s)
            pvec2.update(pvecs)
        else:
            rows3.extend(rows_s)
            eids3_l.append(eids_s); nc3_l.append(nc_s); np3_l.append(np_s)
            pvec3.update(pvecs)

    rows2.sort(key=lambda r: r['eid'])
    rows3.sort(key=lambda r: r['eid'])
    cols_out = list(rows2[0].keys())
    for rlist, fname in [(rows2, 'ukb_gec_features_inst2.csv'), (rows3, 'ukb_gec_features_inst3.csv')]:
        with open(os.path.join(STEP1_DIR, fname), 'w', newline='') as fout:
            w = csv.DictWriter(fout, fieldnames=cols_out)
            w.writeheader()
            w.writerows(rlist)

    # Node strength arrays sorted by eid
    e2_arr = np.concatenate(eids2_l); o2 = np.argsort(e2_arr)
    e3_arr = np.concatenate(eids3_l); o3 = np.argsort(e3_arr)
    np.savez_compressed(
        os.path.join(STEP1_DIR, 'ukb_gec_node_strength_float32.npz'),
        eids_inst2=e2_arr[o2],
        node_comp_inst2=np.vstack(nc2_l)[o2],
        node_coop_inst2=np.vstack(np2_l)[o2],
        eids_inst3=e3_arr[o3],
        node_comp_inst3=np.vstack(nc3_l)[o3],
        node_coop_inst3=np.vstack(np3_l)[o3],
    )
    print(f'  Pass 2 extraction & save done in {time.time()-t2:.1f}s | Inst2=({len(rows2)}, {len(cols_out)}), Inst3=({len(rows3)}, {len(cols_out)})')

    # ================== LONGITUDINAL FINGERPRINTING & ICC ==================
    print('\n--- [Longitudinal] Cross-year Fingerprinting & ICC(2,1) ---')
    t3 = time.time()
    common_eids = sorted(set(pvec2.keys()) & set(pvec3.keys()))
    print(f'  Computing fingerprinting on N = {len(common_eids)} paired subjects...')
    fp_rows = []
    for midx, mname in enumerate(['GEC_comp', 'GEC_coop', 'FC_emp', 'FBC']):
        V2 = np.vstack([pvec2[e][midx] for e in common_eids])
        V3 = np.vstack([pvec3[e][midx] for e in common_eids])
        res_fp = compute_fingerprint(V2, V3)
        res_fp['modality'] = mname
        res_fp['N_pairs'] = len(common_eids)
        fp_rows.append(res_fp)
        print(f"    {mname:10s}: Top-1 Acc = {res_fp['acc_mean']*100:.2f}% (2->3: {res_fp['acc_2to3']*100:.2f}%, 3->2: {res_fp['acc_3to2']*100:.2f}%), I_diff = {res_fp['i_diff']:.2f}%")
    with open(os.path.join(STEP1_DIR, 'ukb_gec_longitudinal_fingerprint.csv'), 'w', newline='') as ffp:
        w = csv.DictWriter(ffp, fieldnames=['modality', 'N_pairs', 'acc_mean', 'acc_2to3', 'acc_3to2', 'i_self', 'i_others', 'i_diff'])
        w.writeheader(); w.writerows(fp_rows)

    # ICC(2,1) for all numeric features
    map2 = {r['eid']: r for r in rows2}
    map3 = {r['eid']: r for r in rows3}
    skip_cols = {'eid', 'instance', 'converged_comp', 'converged_coop'}
    feat_cols = [c for c in cols_out if c not in skip_cols]
    icc_rows = []
    icc_lookup = {}
    for col in feat_cols:
        x = np.array([float(map2[e][col]) for e in common_eids], dtype=np.float64)
        y = np.array([float(map3[e][col]) for e in common_eids], dtype=np.float64)
        icc, rp, n_ok = compute_icc21(x, y)
        rec = {'feature': col, 'N_pairs': n_ok, 'ICC_2_1': icc, 'Pearson_r': rp}
        icc_rows.append(rec)
        icc_lookup[col] = rec
    with open(os.path.join(STEP1_DIR, 'ukb_gec_longitudinal_icc.csv'), 'w', newline='') as ficc:
        w = csv.DictWriter(ficc, fieldnames=['feature', 'N_pairs', 'ICC_2_1', 'Pearson_r'])
        w.writeheader(); w.writerows(icc_rows)
    print(f'  Longitudinal summary done in {time.time()-t3:.1f}s. Top macro ICC(2,1):')
    for col in ['Cortex_Comp_W', 'Comp_Asymmetry', 'Comp_Coop_Balance', 'Inter_vs_Intra_Comp', 'Coop_Control_W', 'blk_FPN_DMN_comp_w', 'r_comp']:
        if col in icc_lookup:
            r = icc_lookup[col]
            print(f"    {col:24s}: ICC={r['ICC_2_1']:.3f}, r={r['Pearson_r']:.3f} (N={int(r['N_pairs'])})")

    print(f'\nALL STEP 1 EXTRACTION COMPLETE in {time.time()-t0:.1f}s! Output dir: {STEP1_DIR}')

if __name__ == '__main__':
    main()
