"""
Interpretability (SHAP + LIME) for saved models from early/late integration runs.

This script expects model artifacts produced by:
    python code/early_late/run_early_late_all_models.py

It generates:
- SHAP summary plot (bar) for top features (if SHAP is available)
- LIME explanation for a single test instance (always)

Usage:
    python code/interpretability/run_interpretability_shap_lime.py \
        --data data/toy/toy_complete_data.csv \
        --model code/early_late/out/best_rf_early.joblib \
        --out code/interpretability/out
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split

LABEL_COL = "Phenotype"

try:
    import shap  # type: ignore
except Exception as e:  # pragma: no cover
    shap = None  # type: ignore
    SHAP_IMPORT_ERROR = e


def load_xy(csv_path: Path):
    df = pd.read_csv(csv_path)
    y_raw = df[LABEL_COL].astype(int)
    uniq = sorted(y_raw.unique().tolist())
    if uniq == [1, 2]:
        y = (y_raw - 1).astype(int).values
    elif len(uniq) == 2:
        y = y_raw.map({uniq[0]: 0, uniq[1]: 1}).astype(int).values
    else:
        raise ValueError(f"Expected binary labels, got: {uniq}")
    X = df.drop(columns=[LABEL_COL])
    return X, y


def is_tree_like(obj) -> bool:
    name = obj.__class__.__name__.lower()
    return any(k in name for k in ["randomforest", "xgb", "gradientboost", "extra", "decisiontree"])


class LateMajorityVoteWrapper:
    """Expose predict/predict_proba for late-integration artifacts saved as dict[modality -> pipeline].

    Late integration here follows **hard voting**:
      - each modality model predicts a hard class (0/1)
      - final class is majority vote
    We also expose a vote-fraction score (fraction of modalities voting 1) as a pseudo-probability
    so ROC-AUC / SHAP / LIME can operate on a continuous value.
    """

    def __init__(self, models_dict):
        self.models_dict = models_dict
        self.modalities = list(models_dict.keys())

    def _votes(self, X):
        votes = []
        for m in self.models_dict.values():
            # Pipelines may include their own column selection; we pass full X.
            v = m.predict(X)
            votes.append(v.astype(int))
        return np.vstack(votes)  # shape (n_modalities, n_samples)

    def predict(self, X):
        votes = self._votes(X)
        vote_fraction = votes.mean(axis=0)
        return (vote_fraction >= 0.5).astype(int)

    def predict_proba(self, X):
        votes = self._votes(X)
        vote_fraction = votes.mean(axis=0)
        return np.vstack([1 - vote_fraction, vote_fraction]).T
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/toy/toy_complete_data.csv")
    ap.add_argument("--model", type=str, required=True, help="Path to .joblib model saved by early/late script")
    ap.add_argument("--out", type=str, default="code/interpretability/out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--background", type=int, default=50, help="SHAP background sample size")
    ap.add_argument("--instance", type=int, default=0, help="Index of test instance to explain with LIME")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_xy(Path(args.data).resolve())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )

    model_obj = joblib.load(Path(args.model).resolve())
    model = LateMajorityVoteWrapper(model_obj) if isinstance(model_obj, dict) else model_obj

    X_train_np = X_train.values.astype(float)
    X_test_np = X_test.values.astype(float)

    # --- SHAP (optional) ---
    if shap is None:
        print(f"SHAP is unavailable in this environment ({SHAP_IMPORT_ERROR}). Skipping SHAP outputs.")
    else:
        bg = shap.sample(X_train_np, min(args.background, X_train_np.shape[0]), random_state=args.seed)
        try:
            if not isinstance(model_obj, dict) and is_tree_like(model_obj):
                explainer = shap.TreeExplainer(model_obj)
                shap_values = explainer.shap_values(X_test_np)
                values = shap_values[1] if isinstance(shap_values, list) else shap_values
            else:
                # Use model.predict_proba for wrappers/pipelines.
                explainer = shap.Explainer(lambda data: model.predict_proba(data)[:, 1], bg)
                sv = explainer(X_test_np)
                values = sv.values
        except Exception:
            f = lambda data: model.predict_proba(data)[:, 1]
            explainer = shap.KernelExplainer(f, bg)
            values = explainer.shap_values(X_test_np[:25])

        plt.figure()
        shap.summary_plot(values, X_test_np, feature_names=list(X.columns), plot_type="bar", show=False)
        shap_path = out_dir / "shap_summary_bar.png"
        plt.tight_layout()
        plt.savefig(shap_path, dpi=200)
        plt.close()
        print(f"Saved: {shap_path}")

    # --- LIME (always) ---
    lime_explainer = LimeTabularExplainer(
        training_data=X_train_np,
        feature_names=list(X.columns),
        class_names=["0", "1"],
        discretize_continuous=True,
        mode="classification",
        random_state=args.seed,
    )
    idx = int(np.clip(args.instance, 0, X_test_np.shape[0] - 1))
    exp = lime_explainer.explain_instance(
        X_test_np[idx],
        model.predict_proba,
        num_features=15,
        top_labels=1,
    )
    lime_html = out_dir / "lime_explanation.html"
    exp.save_to_file(str(lime_html))
    print(f"Saved: {lime_html}")


if __name__ == "__main__":
    main()