#!/bin/bash
#SBATCH --job-name=king_prune_lm
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=plink_unrelated/logs/king_prune_lm_%j.out
#SBATCH --error=plink_unrelated/logs/king_prune_lm_%j.err
# Low-memory test of Step 1 (Path A; same HM3/LD/KING cutoff, 4 CPU/6 GB).
# Step 1 (Path A, Recommended): Exact within-cohort 3rd-degree kinship pruning (--king-cutoff 0.0442)
# Removes ONLY actual relative pairs present inside the 25,490 EUR GEC cohort (~200-500 subjects),
# retaining ~25,000+ strictly unrelated EUR subjects with maximal GWAS power.
set -euo pipefail
umask 077

BASE=/public/home/zhangjie/ZJLab/UKBiobank_Project/project/Lifespan_GEC/GWAS/main_eur25490
GENE=/public/home/zhangjie/ZJLab/UKBiobank_Project/data/gene
PLINK="$HOME/plink2_linux_amd_avx2_20241124/plink2"
THREADS="${SLURM_CPUS_PER_TASK:-4}"

cd "$BASE"
mkdir -p plink_unrelated/logs plink_unrelated/king_lowmem

# Build LD-pruned autosomal HapMap3 SNP subset for fast, accurate KING relatedness estimation
# Low-memory test: always build in a separate directory so the primary job is untouched.
awk 'NR>1{print $1}' "$GENE/w_hm3.snplist" > plink_unrelated/king_lowmem/hm3.txt
"$PLINK" --bfile "$GENE/ukb_imp_QCed_MRI_v4" \
         --keep keep.txt --autosome \
         --extract plink_unrelated/king_lowmem/hm3.txt \
         --snps-only just-acgt --maf 0.05 --geno 0.01 --hwe 1e-6 \
         --rm-dup exclude-all --make-bed \
         --threads "$THREADS" --memory 5000 \
         --out plink_unrelated/king_lowmem/hm3_25490
HM3_BFILE=plink_unrelated/king_lowmem/hm3_25490

# LD-prune to independent markers for KING
"$PLINK" --bfile "$HM3_BFILE" \
         --indep-pairwise 200kb 1 0.2 \
         --threads "$THREADS" --memory 5000 \
         --out plink_unrelated/king_lowmem/ld

# 1. Export all pairs with kinship >= 0.0442 (3rd-degree or closer) for exact audit logging
"$PLINK" --bfile "$HM3_BFILE" \
         --extract plink_unrelated/king_lowmem/ld.prune.in \
         --make-king-table --king-table-filter 0.0442 \
         --threads "$THREADS" --memory 5000 \
         --out plink_unrelated/king_lowmem/pairs_ge_00442

# 2. Generate maximal strictly unrelated subset (--king-cutoff 0.0442)
"$PLINK" --bfile "$HM3_BFILE" \
         --extract plink_unrelated/king_lowmem/ld.prune.in \
         --king-cutoff 0.0442 \
         --threads "$THREADS" --memory 5000 \
         --out plink_unrelated/king_lowmem/unrel

# Convert PLINK2 .king.cutoff.in.id (has #FID IID header) -> headerless FID IID keep file
awk 'NR>1{print $1, $2}' plink_unrelated/king_lowmem/unrel.king.cutoff.in.id > plink_unrelated/keep_eur25490_king_unrel_lowmem.txt

echo "=== KING 3rd-Degree Kinship Pruning Summary ==="
echo "Input N (keep.txt): $(wc -l < keep.txt)"
echo "Within-cohort relative pairs (kinship >= 0.0442): $(( $(wc -l < plink_unrelated/king_lowmem/pairs_ge_00442.kin0) - 1 ))"
echo "Removed subjects: $(( $(wc -l < plink_unrelated/king_lowmem/unrel.king.cutoff.out.id) - 1 ))"
echo "Retained strictly unrelated N: $(wc -l < plink_unrelated/keep_eur25490_king_unrel_lowmem.txt)"
