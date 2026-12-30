#!/bin/bash
# Step 0 (Optional, ~10 seconds): Audit provenance of keep.txt (N=25,490) vs chr22 .fam & keep_eur_all.txt
set -euo pipefail
umask 077
BASE=/public/home/zhangjie/ZJLab/UKBiobank_Project/project/Lifespan_GEC/GWAS/main_eur25490
GENE=/public/home/zhangjie/ZJLab/UKBiobank_Project/data/gene
PREP=/public/home/zhangjie/ZJLab/UKBiobank_Project/project/Lifespan_GEC/GWAS/gwas_prep
OUT="$BASE/plink_unrelated/audit_keep25490_provenance.txt"
mkdir -p "$BASE/plink_unrelated"

{
  echo "=== Provenance Audit of keep.txt (25,490) ==="
  date
  echo "keep.txt lines: $(wc -l < "$BASE/keep.txt")"
  echo "keep_eur_all.txt lines: $(wc -l < "$PREP/keep_eur_all.txt")"
  echo "ukb_imp_chr22_v3.fam lines: $(wc -l < "$GENE/QCed/ukb_imp_chr22_v3.fam")"
  echo "ukb_imp_QCed_MRI_v4.fam lines: $(wc -l < "$GENE/ukb_imp_QCed_MRI_v4.fam" 2>/dev/null || echo N/A)"
  n_inter_chr22=$(comm -12 <(awk '{print $2}' "$PREP/keep_eur_all.txt" | sort -u) <(awk '{print $2}' "$GENE/QCed/ukb_imp_chr22_v3.fam" | sort -u) | wc -l)
  echo "Intersection(keep_eur_all.txt, ukb_imp_chr22_v3.fam): $n_inter_chr22"
  n_inter_keep=$(comm -12 <(awk '{print $2}' "$BASE/keep.txt" | sort -u) <(awk '{print $2}' "$GENE/QCed/ukb_imp_chr22_v3.fam" | sort -u) | wc -l)
  echo "Intersection(keep.txt, ukb_imp_chr22_v3.fam): $n_inter_keep"
  if [ -f "$GENE/ukb_imp_QCed_MRI_v4.fam" ]; then
    n_inter_mri=$(comm -12 <(awk '{print $2}' "$PREP/keep_eur_all.txt" | sort -u) <(awk '{print $2}' "$GENE/ukb_imp_QCed_MRI_v4.fam" | sort -u) | wc -l)
    echo "Intersection(keep_eur_all.txt, ukb_imp_QCed_MRI_v4.fam): $n_inter_mri"
  fi
} | tee "$OUT"
