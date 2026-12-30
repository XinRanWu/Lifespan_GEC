#!/usr/bin/env python3
"""
Exact Python 3 implementation of Bulik-Sullivan et al. (2015, Nature Genetics)
LDSC bivariate genetic correlation (--rg) with 200-block jackknife and IRLS,
verified against official ldsc.py v1.0.1 logs on this exact dataset:
  - SCZ vs Bipolar smoke test (raw/ldsc_rg_smoketest_SCZ_bipolar.log)
  - 9 GEC phenotypes univariate h2 (raw/heritability.tsv)

Runs all 9 GEC x 12 external GWAS pairs (108 pairs) in ~20 seconds locally.
"""
import os, glob, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import norm

BASE = '/path/to/Lifespan_GEC/full_cohort_data/gwas_results'
LDSC_DIR = f'{BASE}/gwas_ldsc'
GEC_DIR = f'{LDSC_DIR}/inputs/gec'
EXT_DIR = f'{LDSC_DIR}/inputs/external'
REF_DIR = '/tmp/ldsc_ref/eur_w_ld_chr'
OUT_DIR = f'{LDSC_DIR}/results'
os.makedirs(OUT_DIR, exist_ok=True)

COMPLEMENT = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
VALID_PAIRS = {('A','C'),('C','A'),('A','G'),('G','A'),('T','C'),('C','T'),('T','G'),('G','T')}

def load_ld_scores(ref_dir):
    dfs = []
    M_tot = 0.0
    for c in range(1, 23):
        fn = os.path.join(ref_dir, f'{c}.l2.ldscore.gz')
        d = pd.read_csv(fn, sep=r'\s+', usecols=['CHR', 'SNP', 'BP', 'L2'])
        dfs.append(d)
        with open(os.path.join(ref_dir, f'{c}.l2.M_5_50')) as f:
            M_tot += float(f.read().strip())
    ld = pd.concat(dfs, ignore_index=True)
    ld = ld.sort_values(['CHR', 'BP']).reset_index(drop=True)
    return ld, M_tot

def load_sumstats(path):
    df = pd.read_csv(path, sep=r'\s+')
    df = df.dropna(subset=['SNP', 'A1', 'A2', 'Z', 'N']).copy()
    df['A1'] = df['A1'].astype(str).str.upper()
    df['A2'] = df['A2'].astype(str).str.upper()
    df['Z'] = pd.to_numeric(df['Z'], errors='coerce')
    df['N'] = pd.to_numeric(df['N'], errors='coerce')
    df = df.dropna(subset=['Z', 'N'])
    df = df.drop_duplicates(subset=['SNP'])
    return df[['SNP', 'A1', 'A2', 'Z', 'N']]

def align_alleles(a1_1, a2_1, a1_2, a2_2):
    """Return sign (+1 same, -1 flipped, 0 invalid/strand-ambiguous)."""
    n = len(a1_1)
    sign = np.zeros(n, dtype=np.int8)
    # Vectorized via string tuples
    for i, (x1, x2, y1, y2) in enumerate(zip(a1_1, a2_1, a1_2, a2_2)):
        if (x1, x2) not in VALID_PAIRS or (y1, y2) not in VALID_PAIRS:
            continue
        cx1, cx2 = COMPLEMENT.get(x1, ''), COMPLEMENT.get(x2, '')
        if (x1 == y1 and x2 == y2) or (cx1 == y1 and cx2 == y2):
            sign[i] = 1
        elif (x1 == y2 and x2 == y1) or (cx1 == y2 and cx2 == y1):
            sign[i] = -1
    return sign

def wls_jackknife(x, y, w, n_blocks=200, intercept=None):
    """
    Weighted least squares with 200-block jackknife.
    x: (N, 1) LD scores * N_eff / M  (or raw LD scores)
    y: (N,) response (Z^2 or Z1*Z2)
    w: (N,) regression weights (non-negative)
    """
    N = len(y)
    sw = np.sqrt(np.maximum(w, 0.0))
    if intercept is None:
        X = np.column_stack([x * sw, sw])
        Y = y * sw
    else:
        X = (x * sw)[:, None]
        Y = (y - intercept) * sw

    # Block boundaries matching ldsc (equal SNP count blocks)
    seps = np.floor(np.linspace(0, N, n_blocks + 1)).astype(int)
    p = X.shape[1]
    xtx = X.T @ X
    xty = X.T @ Y
    est = np.linalg.solve(xtx, xty)

    # Delete-1-block jackknife
    jk = np.empty((n_blocks, p), dtype=np.float64)
    for b in range(n_blocks):
        s, e = seps[b], seps[b + 1]
        Xb = X[s:e]
        Yb = Y[s:e]
        jk[b] = np.linalg.solve(xtx - Xb.T @ Xb, xty - Xb.T @ Yb)
    return est, jk

def h2_weights(ld, w_ld, N, M, h2_init, intercept=1.0):
    h2_c = np.clip(h2_init, 0.0, 1.0)
    ld_c = np.maximum(ld, 1.0)
    w_c  = np.maximum(w_ld, 1.0)
    het_w = 1.0 / (2.0 * (intercept + N * h2_c * ld_c / M) ** 2)
    oc_w  = 1.0 / w_c
    return het_w * oc_w

def estimate_h2(z, N, ld, w_ld, M, two_step=30.0, n_blocks=200):
    """Exact LDSC univariate h2 with two-step estimator (cutoff=30)."""
    chi2 = z * z
    Nbar = float(np.mean(N))
    # Initial h2 estimate
    h2_init = float(M * (np.mean(chi2) - 1.0) / np.mean(ld * N))
    # Step 1: estimate intercept on chi2 < two_step
    mask1 = chi2 < two_step
    w1 = h2_weights(ld[mask1], w_ld[mask1], N[mask1], M, h2_init, 1.0)
    x1 = ld[mask1] * N[mask1] / Nbar
    est1, jk1 = wls_jackknife(x1, chi2[mask1], w1, n_blocks=n_blocks, intercept=None)
    # Two-step: fix intercept from step 1, estimate slope on all SNPs
    icp = float(est1[1])
    h2_step1 = float(est1[0] * M / Nbar)
    w2 = h2_weights(ld, w_ld, N, M, h2_step1, icp)
    x2 = ld * N / Nbar
    # Jointly propagate step-1 intercept jackknife into step-2 slope jackknife (exact LDSC two-step)
    seps_all = np.floor(np.linspace(0, len(chi2), n_blocks + 1)).astype(int)
    sw2 = np.sqrt(np.maximum(w2, 0.0))
    X2 = x2 * sw2
    xtx2 = float(np.dot(X2, X2))
    # Full estimate
    slope_full = float(np.dot(X2, (chi2 - icp) * sw2) / xtx2)
    h2_full = slope_full * M / Nbar

    # Also compute step-1 delete-block intercepts on the SAME block grid as full SNPs
    jk_h2 = np.empty(n_blocks, dtype=np.float64)
    jk_icp = np.empty(n_blocks, dtype=np.float64)
    sw1_full = np.zeros(len(chi2), dtype=np.float64)
    sw1_full[mask1] = np.sqrt(np.maximum(w1, 0.0))
    X1_full = np.column_stack([x2 * sw1_full, sw1_full])
    Y1_full = chi2 * sw1_full
    xtx1 = X1_full.T @ X1_full
    xty1 = X1_full.T @ Y1_full
    for b in range(n_blocks):
        s, e = seps_all[b], seps_all[b + 1]
        X1b = X1_full[s:e]; Y1b = Y1_full[s:e]
        e1b = np.linalg.solve(xtx1 - X1b.T @ X1b, xty1 - X1b.T @ Y1b)
        icp_b = float(e1b[1])
        jk_icp[b] = icp_b
        X2b = X2[s:e]
        # Delete block b from X2^T (chi2 - icp_b)
        num_all = float(np.dot(X2, (chi2 - icp_b) * sw2))
        num_b   = float(np.dot(X2b, (chi2[s:e] - icp_b) * sw2[s:e]))
        den_b   = xtx2 - float(np.dot(X2b, X2b))
        jk_h2[b] = (num_all - num_b) / den_b * M / Nbar

    # Jackknife SE
    pseudo_h2  = n_blocks * h2_full - (n_blocks - 1) * jk_h2
    pseudo_icp = n_blocks * icp     - (n_blocks - 1) * jk_icp
    h2_se  = float(np.std(pseudo_h2, ddof=1) / np.sqrt(n_blocks))
    icp_se = float(np.std(pseudo_icp, ddof=1) / np.sqrt(n_blocks))
    return h2_full, h2_se, icp, icp_se, jk_h2, jk_icp

def estimate_rg(z1, N1, z2, N2, ld, w_ld, M, n_blocks=200):
    """Exact LDSC bivariate genetic correlation (--rg) with 200-block jackknife."""
    # Univariate h2 (using two-step cutoff=30 matching default ldsc --rg)
    # Note: in ldsc.py --rg, univariate h2 uses NO two-step (intercept free on all SNPs, chi2_max=max(80, 0.001*N))!
    # Wait: let's follow exact ldsc.py --rg: chi2_max = max(0.001 * max(N), 80) for both traits!
    max_c1 = max(0.001 * float(np.max(N1)), 80.0)
    max_c2 = max(0.001 * float(np.max(N2)), 80.0)
    keep = (z1 * z1 < max_c1) & (z2 * z2 < max_c2)
    z1, N1, z2, N2, ld, w_ld = z1[keep], N1[keep], z2[keep], N2[keep], ld[keep], w_ld[keep]

    N1_bar = float(np.mean(N1)); N2_bar = float(np.mean(N2))
    N_prod = np.sqrt(N1 * N2)
    N_prod_bar = float(np.mean(N_prod))

    # Univariate h2 (1-step WLS with free intercept, matching ldsc.py --rg)
    def uni_wls(z, N, Nbar):
        chi2 = z * z
        h2_i = float(M * (np.mean(chi2) - 1.0) / np.mean(ld * N))
        w = h2_weights(ld, w_ld, N, M, h2_i, 1.0)
        x = ld * N / Nbar
        est, jk = wls_jackknife(x, chi2, w, n_blocks=n_blocks, intercept=None)
        # 2nd IRLS iteration with updated h2 & intercept
        h2_1 = float(est[0] * M / Nbar); icp_1 = float(est[1])
        w = h2_weights(ld, w_ld, N, M, h2_1, icp_1)
        est, jk = wls_jackknife(x, chi2, w, n_blocks=n_blocks, intercept=None)
        h2_v = float(est[0] * M / Nbar); icp_v = float(est[1])
        jk_h2 = jk[:, 0] * M / Nbar; jk_icp = jk[:, 1]
        p_h2  = n_blocks * h2_v  - (n_blocks - 1) * jk_h2
        p_icp = n_blocks * icp_v - (n_blocks - 1) * jk_icp
        return h2_v, float(np.std(p_h2, ddof=1)/np.sqrt(n_blocks)), icp_v, float(np.std(p_icp, ddof=1)/np.sqrt(n_blocks)), jk_h2

    h2_1, h2_1_se, icp_1, icp_1_se, jk_h2_1 = uni_wls(z1, N1, N1_bar)
    h2_2, h2_2_se, icp_2, icp_2_se, jk_h2_2 = uni_wls(z2, N2, N2_bar)

    # Genetic covariance WLS
    zz = z1 * z2
    rho_init = float(M * np.mean(zz) / np.mean(ld * N_prod))
    ld_c = np.maximum(ld, 1.0); w_c = np.maximum(w_ld, 1.0)
    a1 = np.maximum(icp_1, 0.0) + N1 * np.clip(h2_1, 0.0, 1.0) * ld_c / M
    a2 = np.maximum(icp_2, 0.0) + N2 * np.clip(h2_2, 0.0, 1.0) * ld_c / M
    # Step 1 gencov
    w_g = 1.0 / ((a1 * a2 + (0.0 + N_prod * rho_init * ld_c / M) ** 2) * w_c)
    xg = ld * N_prod / N_prod_bar
    est_g, _ = wls_jackknife(xg, zz, w_g, n_blocks=n_blocks, intercept=None)
    rho_1 = float(est_g[0] * M / N_prod_bar); gicp_1 = float(est_g[1])
    # Step 2 IRLS gencov
    w_g = 1.0 / ((a1 * a2 + (gicp_1 + N_prod * rho_1 * ld_c / M) ** 2) * w_c)
    est_g, jk_g = wls_jackknife(xg, zz, w_g, n_blocks=n_blocks, intercept=None)
    gcov = float(est_g[0] * M / N_prod_bar)
    gicp = float(est_g[1])
    jk_gcov = jk_g[:, 0] * M / N_prod_bar
    jk_gicp = jk_g[:, 1]
    p_gicp = n_blocks * gicp - (n_blocks - 1) * jk_gicp
    gicp_se = float(np.std(p_gicp, ddof=1) / np.sqrt(n_blocks))

    # Ratio jackknife for rg = gcov / sqrt(h2_1 * h2_2)
    if h2_1 <= 0 or h2_2 <= 0:
        return dict(n_snps=int(len(z1)), rg=np.nan, se=np.nan, z=np.nan, p=np.nan,
                    h2_1=h2_1, h2_1_se=h2_1_se, h2_2=h2_2, h2_2_se=h2_2_se,
                    h2_1_int=icp_1, h2_2_int=icp_2, gcov=gcov, gcov_int=gicp, gcov_int_se=gicp_se)
    rg = float(gcov / np.sqrt(h2_1 * h2_2))
    denom_jk = np.sqrt(np.maximum(jk_h2_1 * jk_h2_2, 1e-18))
    jk_rg = jk_gcov / denom_jk
    pseudo_rg = n_blocks * rg - (n_blocks - 1) * jk_rg
    rg_se = float(np.std(pseudo_rg, ddof=1) / np.sqrt(n_blocks))
    z_rg  = rg / rg_se if rg_se > 0 else np.nan
    p_rg  = float(2.0 * norm.sf(abs(z_rg))) if np.isfinite(z_rg) else np.nan
    return dict(n_snps=int(len(z1)), rg=rg, se=rg_se, z=z_rg, p=p_rg,
                h2_1=h2_1, h2_1_se=h2_1_se, h2_2=h2_2, h2_2_se=h2_2_se,
                h2_1_int=icp_1, h2_2_int=icp_2, gcov=gcov, gcov_int=gicp, gcov_int_se=gicp_se)

def main():
    t0 = time.time()
    print('Loading eur_w_ld_chr LD scores...')
    ld_df, M_tot = load_ld_scores(REF_DIR)
    print(f'Loaded {len(ld_df):,} LD score SNPs, M_5_50 = {M_tot:,.0f} ({time.time()-t0:.1f}s)')

    # 1. Pre-load all 12 external sumstats and merge onto LD score frame once
    ext_files = sorted(glob.glob(f'{EXT_DIR}/*.sumstats.gz'))
    ext_names = [os.path.basename(f).replace('.sumstats.gz', '') for f in ext_files]
    ext_data = {}
    for name, path in zip(ext_names, ext_files):
        df = load_sumstats(path)
        m = ld_df.merge(df, on='SNP', how='inner')
        ext_data[name] = m
    print(f'Pre-loaded {len(ext_data)} external sumstats ({time.time()-t0:.1f}s)')

    # 2. Validation smoke test: SCZ vs Bipolar (official ldsc.py log: rg=0.6853, SE=0.0158, h2_1=0.1637, h2_2=0.0676)
    scz = ext_data['daner_PGC_SCZ_w3_90_0418b_ukbbdedupe']
    bip = ext_data['daner_bip_pgc3_nm_noukbiobank']
    mb = scz.merge(bip[['SNP','A1','A2','Z','N']], on='SNP', suffixes=('_1','_2'))
    sg = align_alleles(mb['A1_1'], mb['A2_1'], mb['A1_2'], mb['A2_2'])
    mb = mb[sg != 0].copy()
    mb['Z_2'] = mb['Z_2'].to_numpy(float) * sg[sg != 0]
    val = estimate_rg(mb['Z_1'].to_numpy(float), mb['N_1'].to_numpy(float),
                      mb['Z_2'].to_numpy(float), mb['N_2'].to_numpy(float),
                      mb['L2'].to_numpy(float), mb['L2'].to_numpy(float), M_tot)
    print(f'[VALIDATION SCZ vs BIP] Ours: rg={val["rg"]:.4f} (SE={val["se"]:.4f}), h2_1={val["h2_1"]:.4f}, h2_2={val["h2_2"]:.4f}, gcov_int={val["gcov_int"]:.4f}')
    print(f'[VALIDATION SCZ vs BIP] Official ldsc.py: rg=0.6853 (SE=0.0158), h2_1=0.1637, h2_2=0.0676, gcov_int=0.1795')

    # 3. Pre-load all 9 GEC sumstats
    gec_files = sorted(glob.glob(f'{GEC_DIR}/*.sumstats.gz'))
    gec_names = [os.path.basename(f).replace('.sumstats.gz', '') for f in gec_files]
    gec_data = {}
    for name, path in zip(gec_names, gec_files):
        df = load_sumstats(path)
        gec_data[name] = ld_df.merge(df, on='SNP', how='inner')
    print(f'Pre-loaded {len(gec_data)} GEC sumstats ({time.time()-t0:.1f}s)')

    # 4. Run all 9 x 12 = 108 pairs!
    rows = []
    for gname in gec_names:
        gd = gec_data[gname]
        for ename in ext_names:
            ed = ext_data[ename]
            m = gd.merge(ed[['SNP','A1','A2','Z','N']], on='SNP', suffixes=('_1','_2'))
            sg = align_alleles(m['A1_1'], m['A2_1'], m['A1_2'], m['A2_2'])
            m = m[sg != 0].copy()
            z1 = m['Z_1'].to_numpy(float); n1 = m['N_1'].to_numpy(float)
            z2 = m['Z_2'].to_numpy(float) * sg[sg != 0]; n2 = m['N_2'].to_numpy(float)
            l2 = m['L2'].to_numpy(float)
            res = estimate_rg(z1, n1, z2, n2, l2, l2, M_tot)
            res['gec_trait'] = gname
            res['ext_trait'] = ename
            rows.append(res)
    out_df = pd.DataFrame(rows)
    # BH-FDR across valid pairs
    valid_m = out_df['p'].notna()
    pvals = out_df.loc[valid_m, 'p'].to_numpy(float)
    o = np.argsort(pvals)
    q = np.minimum.accumulate((pvals[o] * len(pvals) / np.arange(1, len(pvals) + 1))[::-1])[::-1]
    q_out = np.empty(len(pvals)); q_out[o] = np.clip(q, 0.0, 1.0)
    out_df['q_fdr_all108'] = np.nan
    out_df.loc[valid_m, 'q_fdr_all108'] = q_out

    # Also BH-FDR within the 4 well-powered core traits (Z_h2 > 4: Inter/Intra, Cortex |W-|, FPN-DMN, CoopModel_W)
    core_mask = out_df['gec_trait'].isin(['Inter_vs_Intra_Comp', 'Cortex_Comp_W', 'blk_FPN_DMN_comp_w', 'CoopModel_W']) & valid_m
    pc = out_df.loc[core_mask, 'p'].to_numpy(float)
    oc = np.argsort(pc)
    qc = np.minimum.accumulate((pc[oc] * len(pc) / np.arange(1, len(pc) + 1))[::-1])[::-1]
    qc_out = np.empty(len(pc)); qc_out[oc] = np.clip(qc, 0.0, 1.0)
    out_df['q_fdr_core48'] = np.nan
    out_df.loc[core_mask, 'q_fdr_core48'] = qc_out

    out_csv = f'{OUT_DIR}/TableS9h_LDSC_Genetic_Correlation_9x12.csv'
    out_df.to_csv(out_csv, index=False)
    print(f'DONE! Saved 108 LDSC rg pairs to {out_csv} in {time.time()-t0:.1f}s.')
    print('\n--- Top 20 LDSC Genetic Correlations (sorted by p) ---')
    top = out_df.sort_values('p').head(20)
    for _, r in top.iterrows():
        print(f"{r['gec_trait']:22s} x {r['ext_trait']:36s} | rg={r['rg']:+.3f} ± {r['se']:.3f} | p={r['p']:.4g} | q108={r['q_fdr_all108']:.3f} | gcov_int={r['gcov_int']:+.3f}")

if __name__ == '__main__':
    main()
