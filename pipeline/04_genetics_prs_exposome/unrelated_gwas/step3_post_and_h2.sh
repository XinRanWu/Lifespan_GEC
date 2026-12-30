#!/bin/bash
#SBATCH --job-name=post_h2_unrel
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=plink_unrelated/logs/post_h2_%j.out
#SBATCH --error=plink_unrelated/logs/post_h2_%j.err
# Step 3: Post-process all 9 traits (merge chr1..22, QC, hits, FUMA/LDSC inputs) & run LDSC v3.0.1 h2.
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1

BASE=/public/home/zhangjie/ZJLab/UKBiobank_Project/project/Lifespan_GEC/GWAS/main_eur25490
PY="$HOME/anaconda3/bin/python"

cd "$BASE/plink_unrelated"
mkdir -p post h2

# Symlink unchanged helper scripts & LDSC resources from plink_main/
for f in post.py h2input.py h2report.py; do
  [ -e "$f" ] || ln -s "../plink_main/$f" "$f"
done
for d in lib ldsc3 eur_w_ld_chr; do
  [ -e "h2/$d" ] || ln -s "../../plink_main/h2/$d" "h2/$d"
done

# 1. Per-trait merge & QC (traits 1..9) + summary
for idx in 1 2 3 4 5 6 7 8 9; do
  echo ">>> post.py trait $idx"
  "$PY" post.py "$idx"
done
echo ">>> post.py summary"
"$PY" post.py summary

# 2. LDSC observed-scale SNP heritability for all 9 traits
export PYTHONPATH="$PWD/h2/lib"
while read -r t; do
  echo ">>> LDSC h2: $t"
  "$PY" h2input.py "$t"
  "$PY" h2/ldsc3/ldsc.py \
        --h2 "h2/$t.sumstats.gz" \
        --ref-ld-chr h2/eur_w_ld_chr/ \
        --w-ld-chr h2/eur_w_ld_chr/ \
        --out "h2/$t"
  grep -q 'Total Observed scale h2:' "h2/$t.log"
done < ../work/traits.txt

"$PY" h2report.py
echo "=== ALL POST-PROCESSING & LDSC h2 COMPLETE ==="
echo "QC summary:"
cat post/gwas_qc.txt
echo ""
echo "Heritability summary:"
cat h2/heritability.tsv
