#!/usr/bin/env python3
"""
Local Official MAGMA v1.10 Pipeline (Gene-based test + GTEx v8 54-tissue expression enrichment)
for the 5 GWAS-significant UKB GEC phenotypes — exact functional equivalent of FUMA's built-in MAGMA,
running locally in ~8 minutes with zero web queue.
"""
import os, sys, gzip, subprocess, time
import numpy as np
import pandas as pd

MAGMA_DIR = '/tmp/magma_run'
MAGMA_BIN = f'{MAGMA_DIR}/magma'
REF_BFILE = f'{MAGMA_DIR}/g1000_eur/g1000_eur'
GENE_LOC  = f'{MAGMA_DIR}/NCBI37.3.gene.loc'
GTEX_COV  = f'{MAGMA_DIR}/gtex_v8_54tissues_log2tpm.txt'
POST_DIR  = '/path/to/Lifespan_GEC/full_cohort_data/gwas_results/post'
OUT_DIR   = '/path/to/Lifespan_GEC/full_cohort_data/gwas_results/magma_results'
os.makedirs(OUT_DIR, exist_ok=True)

TRAITS = [
    'Inter_vs_Intra_Comp',
    'Cortex_Comp_W',
    'blk_FPN_DMN_comp_w',
    'Comp_Coop_Balance',
    'CoopModel_W',
]

def run_cmd(cmd):
    print('>>>', ' '.join(cmd))
    subprocess.run(cmd, check=True)

def main():
    t0 = time.time()
    # Map Entrez ID -> Symbol
    loc = pd.read_csv(GENE_LOC, sep=r'\s+', header=None,
                      names=['GENE','CHR','START','STOP','STRAND','SYMBOL'])
    id2sym = loc.set_index('GENE')['SYMBOL'].to_dict()

    # Step 1: Annotate 1000G EUR SNPs to NCBI37.3 genes (10 kb window, matching FUMA default)
    annot_prefix = f'{MAGMA_DIR}/g1000_eur_10kb'
    if not os.path.exists(f'{annot_prefix}.genes.annot'):
        run_cmd([MAGMA_BIN, '--annotate', 'window=10,10',
                 '--snp-loc', f'{REF_BFILE}.bim',
                 '--gene-loc', GENE_LOC,
                 '--out', annot_prefix])

    # Load 1000G EUR SNP set for fast filtering of 8.6M -> ~6.8M matching SNPs
    bim_snps = set(pd.read_csv(f'{REF_BFILE}.bim', sep='\t', header=None, usecols=[1])[1].values)
    print(f'1000G EUR reference SNPs: {len(bim_snps):,} ({time.time()-t0:.1f}s)')

    all_genes_rows = []
    all_tiss_rows  = []

    for tr in TRAITS:
        t1 = time.time()
        print(f'\n================ MAGMA: {tr} ================')
        pval_file = f'{MAGMA_DIR}/pval_{tr}.txt'
        if not os.path.exists(pval_file):
            with gzip.open(f'{POST_DIR}/fuma_{tr}.txt.gz', 'rt') as fin, open(pval_file, 'w') as fout:
                hdr = fin.readline().strip().split('\t')
                i_snp, i_p = hdr.index('rsID'), hdr.index('P')
                fout.write('SNP\tP\n')
                for line in fin:
                    parts = line.split('\t')
                    snp = parts[i_snp]
                    if snp in bim_snps:
                        fout.write(f'{snp}\t{parts[i_p]}\n')

        gene_out = f'{OUT_DIR}/magma_{tr}'
        run_cmd([MAGMA_BIN,
                 '--bfile', REF_BFILE,
                 '--pval', pval_file, 'N=25490',
                 '--gene-annot', f'{annot_prefix}.genes.annot',
                 '--out', gene_out])

        # GTEx v8 54-tissue gene-property analysis (exact FUMA conditional model)
        tiss_out = f'{OUT_DIR}/magma_gtex54_{tr}'
        run_cmd([MAGMA_BIN,
                 '--gene-results', f'{gene_out}.genes.raw',
                 '--gene-covar', GTEX_COV,
                 '--model', 'condition-hide=Average', 'direction=greater',
                 '--out', tiss_out])

        # Parse gene-based results
        gdf = pd.read_csv(f'{gene_out}.genes.out', sep=r'\s+')
        gdf['SYMBOL'] = gdf['GENE'].map(id2sym)
        gdf['trait'] = tr
        n_genes = len(gdf)
        bonf_thr = 0.05 / n_genes
        pvals = gdf['P'].to_numpy(float)
        o = np.argsort(pvals)
        q = np.minimum.accumulate((pvals[o] * n_genes / np.arange(1, n_genes + 1))[::-1])[::-1]
        gdf['q_fdr'] = 1.0; gdf.iloc[o, gdf.columns.get_loc('q_fdr')] = np.clip(q, 0.0, 1.0)
        gdf['bonf_sig'] = gdf['P'] < bonf_thr
        sig_g = gdf[gdf['bonf_sig']].sort_values('P')
        fdr_g = gdf[gdf['q_fdr'] < 0.05].sort_values('P')
        print(f'[{tr}] Genes tested={n_genes:,} | Bonf sig (P<{bonf_thr:.2e})={len(sig_g)} | FDR q<0.05={len(fdr_g)} ({time.time()-t1:.1f}s)')
        for _, r in gdf.sort_values('P').head(8).iterrows():
            print(f'   Gene {str(r["SYMBOL"]):12s} (chr{int(r["CHR"]):2d}, NSNPs={int(r["NSNPS"]):4d}): Z={r["ZSTAT"]:+.2f}, P={r["P"]:.2e}, q={r["q_fdr"]:.3f}')
        all_genes_rows.append(gdf.sort_values('P').head(50))

        # Parse GTEx 54-tissue results
        tdf = pd.read_csv(f'{tiss_out}.gsa.out', sep=r'\s+', comment='#')
        tdf['trait'] = tr
        tp = tdf['P'].to_numpy(float)
        ot = np.argsort(tp)
        qt = np.minimum.accumulate((tp[ot] * len(tp) / np.arange(1, len(tp) + 1))[::-1])[::-1]
        tdf['q_fdr'] = 1.0; tdf.iloc[ot, tdf.columns.get_loc('q_fdr')] = np.clip(qt, 0.0, 1.0)
        print(f'[{tr}] Top 5 GTEx v8 tissues:')
        for _, r in tdf.sort_values('P').head(5).iterrows():
            print(f'   {str(r["VARIABLE"]):42s}: BETA={r["BETA"]:+.4f}, P={r["P"]:.3e}, q={r["q_fdr"]:.3f}')
        all_tiss_rows.append(tdf)

    pd.concat(all_genes_rows, ignore_index=True).to_csv(f'{OUT_DIR}/TableS9j_MAGMA_GeneBased_Top50.csv', index=False)
    pd.concat(all_tiss_rows, ignore_index=True).to_csv(f'{OUT_DIR}/TableS9k_MAGMA_GTEx_v8_54Tissues.csv', index=False)
    print(f'\nALL 5 TRAITS MAGMA COMPLETE in {time.time()-t0:.1f}s!')

if __name__ == '__main__':
    main()
