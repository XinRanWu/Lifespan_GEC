#!/bin/bash
#SBATCH --job-name=king_prune
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=plink_unrelated/logs/king_prune_%j.out
#SBATCH --error=plink_unrelated/logs/king_prune_%j.err
# Step 1 (Path A, Recommended): Exact within-cohort 3rd-degree kinship pruning (--king-cutoff 0.0442)
# Removes ONLY actual relative pairs present inside the 25,490 EUR GEC cohort (~200-500 subjects),
# retaining ~25,000+ strictly unrelated EUR subjects with maximal GWAS power.
set -euo pipefail
umask 077

BASE=/public/home/zhangjie/ZJLab/UKBiobank_Project/project/Lifespan_GEC/GWAS/main_eur25490
GENE=/public/home/zhangjie/ZJLab/UKBiobank_Project/data/gene
PLINK="$HOME/plink2_linux_amd_avx2_20241124/plink2"
THREADS="${SLURM_CPUS_PER_TASK:-8}"

cd "$BASE"
mkdir -p plink_unrelated/logs plink_unrelated/king

# Build LD-pruned autosomal HapMap3 SNP subset for fast, accurate KING relatedness estimation
if [ ! -f work/hm3.bed ]; then
  awk 'NR>1{print $1}' "$GENE/w_hm3.snplist" > plink_unrelated/king/hm3.txt
  "$PLINK" --bfile "$GENE/ukb_imp_QCed_MRI_v4" \
           --keep keep.txt --autosome \
           --extract plink_unrelated/king/hm3.txt \
           --snps-only just-acgt --maf 0.05 --geno 0.01 --hwe 1e-6 \
           --rm-dup exclude-all --make-bed \
           --threads "$THREADS" --memory 12000 \
           --out plink_unrelated/king/hm3_25490
  HM3_BFILE=plink_unrelated/king/hm3_25490
else
  HM3_BFILE=work/hm3
fi

# LD-prune to independent markers for KING
"$PLINK" --bfile "$HM3_BFILE" \
         --indep-pairwise 200kb 1 0.2 \
         --threads "$THREADS" --memory 12000 \
         --out plink_unrelated/king/ld

# 1. Export all pairs with kinship >= 0.0442 (3rd-degree or closer) for exact audit logging
"$PLINK" --bfile "$HM3_BFILE" \
         --extract plink_unrelated/king/ld.prune.in \
         --make-king-table --king-table-filter 0.0442 \
         --threads "$THREADS" --memory 12000 \
         --out plink_unrelated/king/pairs_ge_00442

# 2. Generate maximal strictly unrelated subset (--king-cutoff 0.0442)
"$PLINK" --bfile "$HM3_BFILE" \
         --extract plink_unrelated/king/ld.prune.in \
         --king-cutoff 0.0442 \
         --threads "$THREADS" --memory 12000 \
         --out plink_unrelated/king/unrel

# Convert PLINK2 .king.cutoff.in.id (has #FID IID header) -> headerless FID IID keep file
awk 'NR>1{print $1, $2}' plink_unrelated/king/unrel.king.cutoff.in.id > plink_unrelated/keep_eur25490_king_unrel.txt

echo "=== KING 3rd-Degree Kinship Pruning Summary ==="
echo "Input N (keep.txt): $(wc -l < keep.txt)"
echo "Within-cohort relative pairs (kinship >= 0.0442): $(( $(wc -l < plink_unrelated/king/pairs_ge_00442.kin0) - 1 ))"
echo "Removed subjects: $(( $(wc -l < plink_unrelated/king/unrel.king.cutoff.out.id) - 1 ))"
echo "Retained strictly unrelated N: $(wc -l < plink_unrelated/keep_eur25490_king_unrel.txt)"
