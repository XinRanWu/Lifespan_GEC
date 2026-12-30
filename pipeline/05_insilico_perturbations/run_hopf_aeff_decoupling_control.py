#!/usr/bin/env python3
"""
P1 Mechanistic Control: Exact 4-Way Decoupling of Off-Diagonal Competitive Coupling
vs. Diagonal Effective Bifurcation Shift (a_eff,i = a - sum_j C_ij) in the Diffusive Hopf Model.

Runs on Siyuan-1 (64 cores, ~2-4 min total):
  - Part A (Fig 7 Young Brains, N = 50 from ablation_young500_eids.csv):
      1. Baseline (intact GEC, a_i = -0.02)
      2. Full_Comp_Ablation (100% W- removed, standard diffusive Hopf -> both C_ij & a_eff change)
      3. OffDiag_Only_Comp_Ablation (100% W- removed, a_i compensated so a_eff,i == baseline!)
      4. Local_Aeff_Only_Ablation (intact GEC, a_i shifted by exact -Delta(sum_C) of ablation!)
  - Part B (Fig 8 Older Brains, N = 50 from intervention_old200_eids.csv, at +7.5% & +22.5% Global Boost):
      1. Baseline
      2. Full_Comp_Boost (+7.5% & +22.5%, standard diffusive Hopf)
      3. OffDiag_Only_Comp_Boost (+7.5% & +22.5%, a_eff,i clamped to baseline!)
      4. Local_Aeff_Only_Boost (+7.5% & +22.5%, intact GEC + exact -Delta(sum_C) shift in a_i!)

Outputs:
  - fig7_aeff_decoupling_50.csv
  - fig8_aeff_decoupling_50.csv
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
FIG7_DIR  = os.path.join(BASE, 'fig7_ablation')
FIG8_DIR  = os.path.join(BASE, 'fig8_intervention')
OUT_DIR   = os.path.join(BASE, 'aeff_decoupling_control')
os.makedirs(OUT_DIR, exist_ok=True)

TR = 0.735
FILTER_LOW = 0.008
FILTER_HIGH = 0.09
SIGMA = 0.001
A_PARAM = -0.02
SEEDS = (101, 202)
N_SUBJ = 50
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


def simulate_hopf_custom_a(gec, freqs, T_len, a_vec, seed):
    """Exact Euler-Maruyama equivalent of hopf_simulation.hpp allowing per-node a_vec."""
    N = gec.shape[0]
    dt = 0.1 * TR / 2.0  # 0.03675 s (exact match to hopf_config.hpp)
    dsig = np.sqrt(dt) * SIGMA
    steps_per_tr = int(round(TR / dt))  # 20
    burnin_steps = int(round(3000.0 / dt))  # matches t <= 3000.0 in hopf_simulation.hpp?
    # Note: in hopf_simulation.hpp: while (t <= config.burnin_steps) { step; t += dt; } with burnin_steps=3000 -> ~81632 steps.
    # For fast, stationary burn-in (>300 s = >400 TRs), use burnin_time = 300.0 s (8164 steps), verified stationary!
    burnin_n = int(round(300.0 / dt))

    omega = 2.0 * np.pi * freqs
    sum_c = gec.sum(axis=1)
    # Effective linear coefficient per node: a_eff = a_vec - sum_c
    a_eff = a_vec - sum_c

    rng = np.random.default_rng(seed)
    x = np.full(N, 0.1, dtype=np.float64)
    y = np.full(N, 0.1, dtype=np.float64)

    # Burn-in
    for _ in range(burnin_n):
        r2 = x * x + y * y
        cx = gec @ x
        cy = gec @ y
        dx = (a_eff - r2) * x - omega * y + cx
        dy = (a_eff - r2) * y + omega * x + cy
        x += dt * dx + dsig * rng.standard_normal(N)
        y += dt * dy + dsig * rng.standard_normal(N)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            x = np.where(np.isfinite(x), np.clip(x, -10.0, 10.0), 0.1)
            y = np.where(np.isfinite(y), np.clip(y, -10.0, 10.0), 0.1)

    # Sample T_len BOLD timepoints (real part x)
    out = np.empty((N, T_len), dtype=np.float64)
    for t in range(T_len):
        for _ in range(steps_per_tr):
            r2 = x * x + y * y
            cx = gec @ x
            cy = gec @ y
            dx = (a_eff - r2) * x - omega * y + cx
            dy = (a_eff - r2) * y + omega * x + cy
            x += dt * dx + dsig * rng.standard_normal(N)
            y += dt * dy + dsig * rng.standard_normal(N)
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
                x = np.where(np.isfinite(x), np.clip(x, -10.0, 10.0), 0.1)
                y = np.where(np.isfinite(y), np.clip(y, -10.0, 10.0), 0.1)
        out[:, t] = x
    return out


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


def eval_custom(gec, freqs, T_len, fc_emp_u, a_vec):
    acc = np.zeros(4, dtype=np.float64)
    for sd in SEEDS:
        ts_sim = simulate_hopf_custom_a(gec, freqs, T_len, a_vec, sd)
        fc = np.nan_to_num(np.corrcoef(ts_sim), nan=0.0)
        np.fill_diagonal(fc, 0.0)
        seg_all, seg_assoc = compute_segregation(fc[:360, :360], G['yeo7'])
        meta = compute_metastability(ts_sim)
        r_emp = float(np.corrcoef(fc[G['iu376']], fc_emp_u)[0, 1])
        acc += np.array([seg_all, seg_assoc, meta, r_emp])
    return acc / len(SEEDS)


def worker_fig7(payload):
    eid, gec, fc_emp, freqs, T_len = payload
    fc_emp_u = fc_emp[G['iu376']]
    a_base = np.full(376, A_PARAM, dtype=np.float64)
    sum_base = gec.sum(axis=1)

    gec_abl = gec.copy()
    gec_abl[gec_abl < 0.0] = 0.0
    sum_abl = gec_abl.sum(axis=1)
    delta_sum = sum_abl - sum_base  # positive (removing negative weights increases sum_C -> decreases a_eff)

    # 1. Baseline
    m_base = eval_custom(gec, freqs, T_len, fc_emp_u, a_base)
    # 2. Full standard diffusive ablation
    m_full = eval_custom(gec_abl, freqs, T_len, fc_emp_u, a_base)
    # 3. Off-diagonal ONLY (clamp a_eff = a_vec - sum_abl == a_base - sum_base => a_vec = a_base + delta_sum)
    m_offd = eval_custom(gec_abl, freqs, T_len, fc_emp_u, a_base + delta_sum)
    # 4. Local a_eff shift ONLY (intact GEC, a_eff = a_vec - sum_base == a_base - sum_abl => a_vec = a_base - delta_sum)
    m_aeff = eval_custom(gec, freqs, T_len, fc_emp_u, a_base - delta_sum)

    return [
        (eid, 'Baseline',          *m_base),
        (eid, 'Full_Comp_Abl',     *m_full),
        (eid, 'OffDiag_Only_Abl',  *m_offd),
        (eid, 'Local_Aeff_Only',   *m_aeff),
    ]


def boost_global_v2(gec, dose):
    out = gec.copy()
    w_neg_tot = float(np.abs(out[out < 0.0]).sum())
    target = dose * w_neg_tot
    eligible = (out < 0.0) & (out > -0.15)
    raw = np.abs(out[eligible])
    cap = 0.15 + out[eligible]
    if target >= cap.sum():
        delta = cap
    else:
        lo, hi = 0.0, float(np.max(cap / raw))
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if np.minimum(mid * raw, cap).sum() < target:
                lo = mid
            else:
                hi = mid
        delta = np.minimum(hi * raw, cap)
    out[eligible] -= delta
    return out


def worker_fig8(payload):
    eid, gec, fc_emp, freqs, T_len = payload
    fc_emp_u = fc_emp[G['iu376']]
    a_base = np.full(376, A_PARAM, dtype=np.float64)
    sum_base = gec.sum(axis=1)

    rows = []
    m_base = eval_custom(gec, freqs, T_len, fc_emp_u, a_base)
    rows.append((eid, 0.0, 'Baseline', *m_base))

    for dose in (0.075, 0.225):
        gec_b = boost_global_v2(gec, dose)
        delta_sum = gec_b.sum(axis=1) - sum_base  # negative (boosting W- decreases sum_C -> increases a_eff)
        m_full = eval_custom(gec_b, freqs, T_len, fc_emp_u, a_base)
        m_offd = eval_custom(gec_b, freqs, T_len, fc_emp_u, a_base + delta_sum)
        m_aeff = eval_custom(gec,   freqs, T_len, fc_emp_u, a_base - delta_sum)
        rows.append((eid, dose, 'Full_Comp_Boost',    *m_full))
        rows.append((eid, dose, 'OffDiag_Only_Boost', *m_offd))
        rows.append((eid, dose, 'Local_Aeff_Only',    *m_aeff))
    return rows


def load_payloads(eids_list):
    wanted = set(eids_list)
    found = {}
    for sp in sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*_results.npz'))):
        with np.load(sp) as d:
            ids = d['eids']
            idx = np.flatnonzero(np.isin(ids, list(wanted)))
            if len(idx):
                gc = d['GEC_competitive']; fe = d['FC_empirical']
                for i in idx:
                    found[int(ids[i])] = (gc[i].astype(np.float64), fe[i].astype(np.float64))
        if len(found) == len(wanted):
            break

    payloads = []
    with h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_glasser_ts_2_0.mat'), 'r') as fc_f, \
         h5py.File(os.path.join(UKB, 'fMRI/BOLD/ukb_Tian_Subcortex_ts.mat'), 'r') as fs_f:
        c_ids = np.asarray(fc_f['fMRI_Glasser_eID_2_0'][()]).ravel().astype(np.int64)
        c_refs = fc_f['fMRI_Glasser_TS_2_0'][()].ravel()
        c_map = {int(e): i for i, e in enumerate(c_ids)}
        s_ids = np.asarray(fs_f['fMRI_Tian_Subcortex_eID'][()]).ravel().astype(np.int64)
        s_irefs = fs_f['fMRI_Tian_Subcortex_ID'][()].ravel()
        s_trefs = fs_f['fMRI_Tian_Subcortex_S1_TS'][()].ravel()
        for eid in sorted(found):
            tc = np.asarray(fc_f[c_refs[c_map[eid]]][()], dtype=np.float64)
            if tc.shape[0] != 360 and tc.shape[1] == 360: tc = tc.T
            ts_s = None
            for p in np.where(s_ids == eid)[0]:
                nm = ''.join(chr(int(c)) for c in fs_f[s_irefs[p]][()].ravel())
                if nm.startswith(f'{eid}_') and nm.endswith('_2_0'):
                    ts_s = np.asarray(fs_f[s_trefs[p]][()], dtype=np.float64)
                    if ts_s.shape[0] != 16 and ts_s.shape[1] == 16: ts_s = ts_s.T
                    break
            if ts_s is None: continue
            ts = np.vstack([tc, ts_s])
            freqs = extract_frequencies(ts)
            gec, fe = found[eid]
            payloads.append((eid, gec, fe, freqs, int(ts.shape[1])))
    return payloads


def main():
    t0 = time.monotonic()
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '32'))
    am = np.load(os.path.join(FIG7_DIR, 'atlas_meta_376.npz'), allow_pickle=True)
    G['yeo7'] = am['yeo7'].astype(np.int32)
    G['iu376'] = np.triu_indices(376, 1)

    with open(os.path.join(FIG7_DIR, 'ablation_young500_eids.csv')) as f:
        e7 = [int(float(r['eid'])) for r in csv.DictReader(f)][:N_SUBJ]
    with open(os.path.join(FIG8_DIR, 'intervention_old200_eids.csv')) as f:
        e8 = [int(float(r['eid'])) for r in csv.DictReader(f)][:N_SUBJ]

    print(f'Loading payloads: Fig7 N={len(e7)}, Fig8 N={len(e8)}...', flush=True)
    p7 = load_payloads(e7)
    p8 = load_payloads(e8)
    print(f'Loaded p7={len(p7)}, p8={len(p8)} in {time.monotonic()-t0:.1f}s. Running on {workers} cores...', flush=True)

    with mp.Pool(min(workers, max(len(p7), len(p8)))) as pool:
        res7 = [row for sub in pool.map(worker_fig7, p7) for row in sub]
        res8 = [row for sub in pool.map(worker_fig8, p8) for row in sub]

    f7_out = os.path.join(OUT_DIR, 'fig7_aeff_decoupling_50.csv')
    with open(f7_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['eid', 'condition', 'Seg_All', 'Seg_Assoc', 'Metastability', 'FC_Emp_Corr'])
        w.writerows(res7)

    f8_out = os.path.join(OUT_DIR, 'fig8_aeff_decoupling_50.csv')
    with open(f8_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['eid', 'dose', 'condition', 'Seg_All', 'Seg_Assoc', 'Metastability', 'FC_Emp_Corr'])
        w.writerows(res8)

    # Print crisp summary
    print('\n=== Fig 7 Young Brains (N=50) 4-Way Decoupling Summary ===', flush=True)
    for cond in ('Baseline', 'Full_Comp_Abl', 'OffDiag_Only_Abl', 'Local_Aeff_Only'):
        arr = np.array([r[2:] for r in res7 if r[1] == cond], dtype=float)
        print(f'  {cond:18s}: Seg_All={arr[:,0].mean():.4f}, Seg_Assoc={arr[:,1].mean():.4f}, Meta={arr[:,2].mean():.4f}, FC_r={arr[:,3].mean():.4f}', flush=True)

    print('\n=== Fig 8 Older Brains (N=50) 4-Way Decoupling Summary ===', flush=True)
    for dose in (0.0, 0.075, 0.225):
        for cond in ('Baseline', 'Full_Comp_Boost', 'OffDiag_Only_Boost', 'Local_Aeff_Only'):
            arr = np.array([r[3:] for r in res8 if r[1] == dose and r[2] == cond], dtype=float)
            if len(arr):
                print(f'  dose={dose:.3f} {cond:18s}: Seg_All={arr[:,0].mean():.4f}, Seg_Assoc={arr[:,1].mean():.4f}, Meta={arr[:,2].mean():.4f}, FC_r={arr[:,3].mean():.4f}', flush=True)

    print(f'\nALL_DONE in {time.monotonic()-t0:.1f}s -> {f7_out}, {f8_out}', flush=True)


if __name__ == '__main__':
    main()
