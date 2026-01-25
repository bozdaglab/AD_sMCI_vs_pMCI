# Pipeline summary

- Early integration: concatenate modalities into one feature space and train a single model.
- Late integration: train per-modality models and combine predictions in a meta-classifier.
- SNP feature selection: QC filtering → GWAS logistic regression → select SNPs with P < 1e-5 → export additive-coded matrix.
- Methylation processing: minfi pipeline to generate beta values from iDAT files.
