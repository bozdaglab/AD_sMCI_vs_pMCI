#!/usr/bin/env bash
set -euo pipefail

# Minimal GWAS pipeline (PLINK) for producing a SNP matrix for downstream ML.
#
# Usage:
#   bash gwas_pipeline.sh --bfile <plink_prefix> --pheno <pheno.tsv> --pheno-col <colname> --out <out_dir>
#
# Notes:
# - Expects PLINK 1.9+ available on PATH as `plink`
# - Phenotype file should contain FID, IID, and the phenotype column (binary 0/1 or 1/2).
# - This script is intentionally lightweight and safe for a public GitHub repo.

BFILE=""
PHENO=""
PHENO_COL=""
OUT_DIR="out/gwas"
P_THRESH="1e-5"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bfile) BFILE="$2"; shift 2 ;;
    --pheno) PHENO="$2"; shift 2 ;;
    --pheno-col) PHENO_COL="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --p-thresh) P_THRESH="$2"; shift 2 ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^#//'
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$BFILE" ]]; then
  echo "Error: --bfile is required" >&2
  exit 1
fi

if ! command -v plink >/dev/null 2>&1; then
  echo "Error: plink not found on PATH" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

echo "[1/4] QC filtering..."
plink --bfile "$BFILE"   --geno 0.1 --mind 0.05 --maf 0.05 --hwe 1e-6   --make-bed --out "$OUT_DIR/filter"

if [[ -n "$PHENO" && -n "$PHENO_COL" ]]; then
  echo "[2/4] GWAS (logistic regression) with phenotype..."
  plink --bfile "$OUT_DIR/filter"     --pheno "$PHENO" --pheno-name "$PHENO_COL"     --logistic     --out "$OUT_DIR/gwas"
else
  echo "[2/4] GWAS skipped (no --pheno/--pheno-col provided)."
  echo "       Provide them to compute association p-values and select significant SNPs."
  exit 0
fi

echo "[3/4] Select significant SNPs: P < ${P_THRESH}"
ASSOC_FILE="$OUT_DIR/gwas.assoc.logistic"
if [[ ! -f "$ASSOC_FILE" ]]; then
  echo "Error: expected association file not found: $ASSOC_FILE" >&2
  exit 1
fi

# PLINK logistic output has a header; p-value column is typically 'P'
# We detect the P column index dynamically.
P_COL=$(head -n 1 "$ASSOC_FILE" | awk '{for (i=1;i<=NF;i++) if ($i=="P") print i}')
if [[ -z "$P_COL" ]]; then
  echo "Error: could not find 'P' column in $ASSOC_FILE" >&2
  exit 1
fi

awk -v pcol="$P_COL" -v thr="$P_THRESH" 'NR>1 && $pcol < thr {print $2}' "$ASSOC_FILE" > "$OUT_DIR/snps.txt"
echo "Selected $(wc -l < "$OUT_DIR/snps.txt") SNPs"

echo "[4/4] Export additive-coded genotype matrix for ML..."
plink --bfile "$OUT_DIR/filter" --extract "$OUT_DIR/snps.txt" --recode A --out "$OUT_DIR/sig_snps_data"

echo "Done. Outputs in: $OUT_DIR"
