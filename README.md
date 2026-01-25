# Multi-omics prediction of pMCI vs sMCI (Reproducibility Repo)

This repository contains code and documentation to reproduce the pipeline described in our paper for predicting progression from MCI to Alzheimer's disease using blood-based multi-omics data.

Because the original ADNI datasets are sensitive and cannot be redistributed, we include a **toy dataset** (`data/toy/toy_complete_data.csv`) that matches the expected schema used by the provided code.

## What is included
- Early and late integration notebook: `code/early_late/Early_Late_integration.ipynb`
- Feature selection code:
  - Lipids: `code/feature_selection/feature_selection_lipid.py`
  - Gene expression + CpG/methylation: `code/feature_selection/feature_selection_gene_cpg.ipynb`
  - SNPs: via PLINK GWAS (scripts in `code/gwas_methylation/`)
- Interpretability:
  - L1 logistic regression + SHAP/LIME stability analysis (10 runs, top 50, strict intersection): `code/interpretability/run_shap_lime_10x.py`

## Quick start (toy example)
### Option A: Use the included toy CSV
The repository already contains `data/toy/toy_complete_data.csv`.

### Option B: Create your own toy CSV
If you want to regenerate, you can replace the file with your own synthetic dataset as long as it contains:
- a `Phenotype` column coded as sMCI=1 and pMCI=2
- feature columns with modality suffixes: `*_snp`, `*_dm`, `*_gene`, `*_lip`, `*_bile`
- demographics features (the notebook expects the first 5 columns to be demographics in one place)

## Run early/late integration
Open the notebook:
- `code/early_late/Early_Late_integration.ipynb`

Update the path to point at:
- `data/toy/toy_complete_data.csv`

## Run SHAP + LIME (10x) and compute consensus biomarkers
```bash
python code/interpretability/run_shap_lime_10x.py
```
Outputs are written to `code/interpretability/out/`:
- `shap_top50_by_run.csv`
- `lime_top50_by_run.csv`
- `shap_consensus.txt`
- `lime_consensus.txt`
- `final_biomarkers.txt`

## ADNI data sources (non-redistributed)
- Demographics: `ADNIMERGE` (age aligned to gene-expression blood draw visit)
- Gene expression: ADNI_Gene_Expression_Profile.zip (LONI IDA)
- DNA methylation iDAT: ADNI_DNA_Methylation_iDAT_files.tar.gz (LONI IDA)
- Lipids and bile acids: UPenn metabolomics files (as cited in the paper)

## SNP selection (GWAS)
Scripts: `code/gwas_methylation/gwas_pipeline.sh`

Pipeline:
1. QC filtering:
   - `--geno 0.1 --mind 0.01 --maf 0.05 --hwe 1e-6`
2. GWAS logistic regression:
   - `plink --bfile filter --logistic --out gwas`
3. Select SNPs:
   - all SNPs with **P < 1e-5**
4. Export matrix:
   - `plink --bfile filter --extract snps.txt --recode A --out sig_snps_data`

## Methylation beta values from iDAT
Script: `code/gwas_methylation/methylation_minfi.R`

Example:
```bash
Rscript methylation_minfi.R /path/to/idat_folder adni_epic
```
This produces:
- `adni_epic_beta_values.csv`
- `adni_epic_m_values.csv`

## GitHub Pages
A simple project page is in `docs/`. Enable via:
- GitHub Repo → Settings → Pages → Deploy from branch → `main` → `/docs`


## Reproducible toy run (scripts)

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Early + Late integration for all five models (L1, SVM, RF, XGBoost, Neural Net):

```bash
python code/early_late/run_early_late_all_models.py --data data/toy/toy_complete_data.csv --out code/early_late/out
```

Run a subset of models (example: only RF and XGBoost):

```bash
python code/early_late/run_early_late_all_models.py --models RF XGBOOST --data data/toy/toy_complete_data.csv --out code/early_late/out
```

Interpretability (SHAP + LIME) for a saved model artifact:

```bash
python code/interpretability/run_interpretability_shap_lime.py --data data/toy/toy_complete_data.csv --model code/early_late/out/best_rf_early.joblib --out code/interpretability/out
```

Notes:
- Late integration artifacts are saved as `*_late_models.joblib` (a dict of modality-specific models).
- If SHAP cannot be imported in your environment, the interpretability script will still produce the LIME output.
