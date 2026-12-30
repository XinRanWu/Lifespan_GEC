#!/bin/bash
#SBATCH --job-name=glm_unrel
#SBATCH --array=1-22
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=plink_unrelated/logs/glm_chr%a_%A.out
#SBATCH --error=plink_unrelated/logs/glm_chr%a_%A.err
# Step 2: Run PLINK2 --glm across chr1..22 on strictly unrelated EUR GEC cohort.
# Does NOT touch existing plink_main/ outputs!
# Usage:
#   Path A (KING unrelated ~25,000, default): sbatch step2_glm_unrelated.sh
#   Path B (Kinship_status==0 N=20,709):      sbatch --export=ALL,KEEP_FILE=plink_unrelated/keep_eur25490_kin0.txt step2_glm_unrelated.sh
set -euo pipefail
umask 077

BASE=/public/home/zhangjie/ZJLab/UKBiobank_Project/project/Lifespan_GEC/GWAS/main_eur25490
PREP=../gwas_prep
PLINK="$HOME/plink2_linux_amd_avx2_20241124/plink2"

cd "$BASE"
mkdir -p plink_unrelated/chr plink_unrelated/logs

# Select keep file: explicit KEEP_FILE > KING-pruned > local Kinship_status==0 (20,709)
if [ -n "${KEEP_FILE:-}" ]; then
  KEEP="$KEEP_FILE"
elif [ -s plink_unrelated/keep_eur25490_king_unrel.txt ]; then
  KEEP=plink_unrelated/keep_eur25490_king_unrel.txt
else
  KEEP=plink_unrelated/keep_eur25490_kin0.txt
fi
echo "Using keep file: $KEEP (N = $(wc -l < "$KEEP"))"

c=${SLURM_ARRAY_TASK_ID}
base="work/chr$c"
out="plink_unrelated/chr/chr$c"

traits=$(paste -sd, work/traits.txt)
covars=$(head -1 "$PREP/ukb_gec_gwas_covar_primary.txt" | cut -f3- | tr '\t' ',')

"$PLINK" --bfile "$base" \
         --keep "$KEEP" \
         --maf 0.01 --geno 0.05 --hwe 1e-6 0 \
         --threads "${SLURM_CPUS_PER_TASK:-2}" --memory 3200 \
         --pheno "$PREP/ukb_gec_gwas_pheno_int.txt" \
         --pheno-name "$traits" \
         --covar "$PREP/ukb_gec_gwas_covar_primary.txt" \
         --covar-name "$covars" \
         --covar-variance-standardize \
         --glm hide-covar cols=+omitted,+a1freq \
         --out "$out"

# Verify non-empty valid P & ERRCODE for every trait
while read -r t; do
  f="$out.$t.glm.linear"
  test -s "$f"
  awk 'NR==1{for(i=1;i<=NF;i++){if($i=="P")p=i;if($i=="ERRCODE")e=i};if(!p||!e)exit 1;next} $p!="NA" && $e=="."{ok=1;exit} END{if(!ok)exit 1}' "$f"
done < work/traits.txt
echo "chr$c DONE cleanly."
