#!/usr/bin/env python3
"""Feature selection utilities (public, GitHub-runnable).

This module replaces earlier internal-only code that depended on private project
modules (settings/helper_functions/ml_models). The goal is to keep feature
selection **executable** in a public repo.

Supported methods:
- mutual_information (global ranking)
- lasso (global ranking)
- permutation (model-based permutation importance)
- shap (optional; if SHAP installed)
- lime (optional; local explanation for one instance)

By default, it runs a lightweight example on the bundled toy dataset.

Usage:
  python code/feature_selection/feature_selection_lipid.py \
      --csv data/toy/toy_complete_data.csv \
      --out out/feature_selection \
      --method mutual_information lasso
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

LABEL_COL = "Phenotype"


def load_xy(csv_path: Path, feature_suffix: Optional[str] = None):
    df = pd.read_csv(csv_path)
    if LABEL_COL not in df.columns:
        raise ValueError(f"Expected a '{LABEL_COL}' column.")
    y_raw = df[LABEL_COL].astype(int)
    uniq = sorted(y_raw.unique().tolist())
    if uniq == [1, 2]:
        y = (y_raw - 1).astype(int).values
    elif len(uniq) == 2:
        y = y_raw.map({uniq[0]: 0, uniq[1]: 1}).astype(int).values
    else:
        raise ValueError(f"Expected binary labels, got: {uniq}")

    X = df.drop(columns=[LABEL_COL])
    if feature_suffix:
        cols = [c for c in X.columns if c.endswith(feature_suffix)]
        if cols:
            X = X[cols].copy()
    return X, y


def rank_mutual_information(X: pd.DataFrame, y: np.ndarray, seed: int = 42) -> pd.DataFrame:
    mi = mutual_info_classif(X.values, y, random_state=seed)
    return pd.DataFrame({"feature": X.columns, "score": mi}).sort_values("score", ascending=False)


def rank_lasso(X: pd.DataFrame, y: np.ndarray, seed: int = 42, C: float = 1.0) -> pd.DataFrame:
    # L1 logistic regression as a sparse selector.
    pipe = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", LogisticRegression(penalty="l1", solver="liblinear", C=C, random_state=seed, max_iter=5000)),
        ]
    )
    pipe.fit(X, y)
    coef = pipe.named_steps["clf"].coef_.ravel()
    return (
        pd.DataFrame({"feature": X.columns, "score": np.abs(coef)})
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )


def rank_permutation(X: pd.DataFrame, y: np.ndarray, seed: int = 42) -> pd.DataFrame:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=seed)),
        ]
    )
    model.fit(X_train, y_train)
    perm = permutation_importance(model, X_test, y_test, n_repeats=30, random_state=seed)
    return pd.DataFrame({"feature": X.columns, "score": perm.importances_mean}).sort_values("score", ascending=False)


def rank_shap(X: pd.DataFrame, y: np.ndarray, seed: int = 42) -> pd.DataFrame:
    try:
        import shap  # type: ignore
    except Exception as e:
        raise RuntimeError(f"SHAP is not available: {e}")

    # Simple linear model for public reproducibility.
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=seed)),
        ]
    )
    model.fit(X, y)

    X_np = X.values.astype(float)
    try:
        explainer = shap.Explainer(model.predict_proba, X_np[: min(200, len(X_np))])
        sv = explainer(X_np).values
        vals = sv[:, :, 1] if sv.ndim == 3 else sv
        imp = np.abs(vals).mean(axis=0)
    except Exception:
        # Fallback: permutation-style proxy if SHAP errors.
        imp = rank_permutation(X, y, seed=seed)["score"].values

    return pd.DataFrame({"feature": X.columns, "score": imp}).sort_values("score", ascending=False)


def lime_explain_one(X: pd.DataFrame, y: np.ndarray, out_html: Path, seed: int = 42, instance: int = 0):
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except Exception as e:
        raise RuntimeError(f"LIME is not available: {e}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, random_state=seed)),
        ]
    )
    model.fit(X_train, y_train)

    explainer = LimeTabularExplainer(
        training_data=X_train.values.astype(float),
        feature_names=list(X.columns),
        class_names=["0", "1"],
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )
    idx = int(np.clip(instance, 0, X_test.shape[0] - 1))
    exp = explainer.explain_instance(X_test.values[idx].astype(float), model.predict_proba, num_features=15, top_labels=1)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    exp.save_to_file(str(out_html))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=None, help="Path to CSV (default: bundled toy dataset)")
    ap.add_argument("--out", type=str, default=None, help="Output directory")
    ap.add_argument("--method", nargs="+", default=["mutual_information"], choices=["mutual_information", "lasso", "permutation", "shap", "lime"])
    ap.add_argument("--feature-suffix", type=str, default="_lip", help="Only use features ending with this suffix if present.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--lime-instance", type=int, default=0)
    args = ap.parse_args()

    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    csv_path = Path(args.csv).expanduser().resolve() if args.csv else (repo_root / "data" / "toy" / "toy_complete_data.csv")
    out_dir = Path(args.out).expanduser().resolve() if args.out else (repo_root / "out" / "feature_selection")
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_xy(csv_path, feature_suffix=args.feature_suffix)

    if "mutual_information" in args.method:
        df = rank_mutual_information(X, y, seed=args.seed).head(args.top)
        df.to_csv(out_dir / "mutual_information_top.csv", index=False)

    if "lasso" in args.method:
        df = rank_lasso(X, y, seed=args.seed).head(args.top)
        df.to_csv(out_dir / "lasso_top.csv", index=False)

    if "permutation" in args.method:
        df = rank_permutation(X, y, seed=args.seed).head(args.top)
        df.to_csv(out_dir / "permutation_top.csv", index=False)

    if "shap" in args.method:
        try:
            df = rank_shap(X, y, seed=args.seed).head(args.top)
            df.to_csv(out_dir / "shap_top.csv", index=False)
        except Exception as e:
            print(f"[warn] {e} (skipping shap outputs)")

    if "lime" in args.method:
        try:
            lime_explain_one(X, y, out_dir / "lime_explanation.html", seed=args.seed, instance=args.lime_instance)
        except Exception as e:
            print(f"[warn] {e} (skipping lime outputs)")

    print(f"Wrote feature-selection outputs to: {out_dir}")


if __name__ == "__main__":
    main()
