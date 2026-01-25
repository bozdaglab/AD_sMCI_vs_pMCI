#!/usr/bin/env Rscript
# Generate beta and M values from EPIC iDAT files using minfi.
# Steps:
# - detection P-values
# - sample filtering
# - quantile normalization
# - probe filtering
# - drop loci with SNPs
# - export beta/M matrices
#
# Usage:
#   Rscript methylation_minfi.R <idat_folder> <out_prefix>
#
# Example:
#   Rscript methylation_minfi.R data/idats results/methylation/epic_qn

suppressPackageStartupMessages({
  library(minfi)
  library(BiocParallel)
  library(IlluminaHumanMethylationEPICmanifest)
  library(IlluminaHumanMethylationEPICanno.ilm10b4.hg19)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  cat("Usage: methylation_minfi.R <idat_folder> <out_prefix>\n")
  quit(status = 1)
}
idat_folder <- args[1]
out_prefix <- args[2]

if (!dir.exists(idat_folder)) {
  stop(paste0("iDAT folder not found: ", idat_folder))
}

# Ensure output directory exists
out_dir <- dirname(out_prefix)
if (!dir.exists(out_dir)) {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
}

# Use multicore where possible; fall back to serial (Windows)
bp <- tryCatch({
  MulticoreParam(workers = max(1, parallel::detectCores() - 1))
}, error = function(e) {
  SerialParam()
})
register(bp)

message("Reading iDATs from: ", normalizePath(idat_folder))
rgSet <- read.metharray.exp(idat_folder)

# Detection p-values
message("Computing detection P-values...")
detP <- detectionP(rgSet)

# Remove poor quality samples (mean detP < 0.05)
keep_samples <- colMeans(detP) < 0.05
message("Keeping samples: ", sum(keep_samples), " / ", length(keep_samples))
rgSet <- rgSet[, keep_samples]
detP <- detP[, keep_samples]

# Quantile normalization
message("Running preprocessQuantile...")
mSetSq <- preprocessQuantile(rgSet)

# Align detP with normalized object (robust to probe ordering)
detP <- detP[match(featureNames(mSetSq), rownames(detP)), ]

# Remove probes failing in any sample (detP >= 0.01)
keep_probes <- rowSums(detP < 0.01) == ncol(mSetSq)
message("Keeping probes after detP filter: ", sum(keep_probes), " / ", length(keep_probes))
mSetSqFlt <- mSetSq[keep_probes, ]

# Remove probes with SNPs at CpG sites
message("Dropping loci with SNPs...")
mSetSqFlt <- dropLociWithSnps(mSetSqFlt)

# Export beta (bVals) and M values (mVals)
message("Extracting Beta and M values...")
bVals <- getBeta(mSetSqFlt)
mVals <- getM(mSetSqFlt)

beta_path <- paste0(out_prefix, "_beta_values.csv")
m_path <- paste0(out_prefix, "_m_values.csv")

write.csv(bVals, beta_path)
write.csv(mVals, m_path)

cat("Wrote:\n")
cat(" - ", beta_path, "\n")
cat(" - ", m_path, "\n")
