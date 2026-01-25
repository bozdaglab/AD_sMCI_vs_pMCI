# Interpretability

We run **10 independent fits** of an L1/ElasticNet logistic regression model and compute top features using:
- SHAP: rank by mean(|SHAP|) across samples (top 50 per run)
- LIME: aggregate mean(|local weight|) across explained samples (top 50 per run)

Consensus features are the **strict intersection across all 10 runs** per method.
Final biomarkers are the **intersection between SHAP-consensus and LIME-consensus**.

Run: `python code/interpretability/run_shap_lime_10x.py`
Outputs: `code/interpretability/out/*`
