#!/usr/bin/env python3
"""Run SHAP and LIME 10x for an ElasticNet (L1) LogisticRegressionCV model.

This script is designed to be **GitHub-runnable** on the bundled toy dataset.

Protocol (per run/seed):
- Fit LogisticRegressionCV with elastic-net penalty (saga)
- Compute top-K global features by:
  - SHAP: mean(|SHAP|) across samples
  - LIME: mean(|local weight|) aggregated across explained samples
Consensus:
- STRICT intersection across all runs for each method
- Final biomarkers: intersection(SHAP consensus, LIME consensus)

Outputs (in --out):
- shap_top{K}_by_run.csv
- lime_top{K}_by_run.csv
- shap_consensus.txt
- lime_consensus.txt
- final_biomarkers.txt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold

LABEL_COL = "Phenotype"


def load_xy(csv_path: Path):
    df = pd.read_csv(csv_path)
    if LABEL_COL not in df.columns:
        raise ValueError(f"Expected a '{LABEL_COL}' column in the dataset.")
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


def fit_elasticnet_lr(X: pd.DataFrame, y: np.ndarray, seed: int):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    model = LogisticRegressionCV(
        penalty="elasticnet",
        solver="saga",
        l1_ratios=[0.1, 0.25, 0.5, 0.75, 0.9],
        Cs=2.0 ** np.linspace(-10, 10, num=40),
        cv=cv,
        scoring="f1",
        max_iter=20000,
        n_jobs=-1,
        refit=True,
    )
    model.fit(X, y)
    return model


def shap_topk(model, X: pd.DataFrame, k: int, seed: int):
    # Import SHAP lazily so repo still runs if SHAP is not installed.
    try:
        import shap  # type: ignore
    except Exception as e:
        raise RuntimeError(f"SHAP is not available: {e}")

    # Use LinearExplainer when possible for speed.
    try:
        explainer = shap.LinearExplainer(model, X, feature_perturbation="interventional")
        sv = explainer.shap_values(X)
    except Exception:
        explainer = shap.Explainer(model, X)
        sv = explainer(X).values

    sv = np.asarray(sv)
    # sv can be (n,p) or (n,p,c)
    if sv.ndim == 3:
        sv_abs = np.abs(sv).max(axis=2)
    else:
        sv_abs = np.abs(sv)

    importances = sv_abs.mean(axis=0)
    idx = np.argsort(importances)[::-1][:k]
    return list(X.columns[idx]), list(importances[idx])


def lime_topk(model, X: pd.DataFrame, seed: int, k: int, n_lime_samples: int, max_local_features: int):
    rng = np.random.RandomState(seed)
    feature_names = list(X.columns)
    X_np = X.values.astype(float)

    explainer = LimeTabularExplainer(
        training_data=X_np,
        feature_names=feature_names,
        class_names=["0", "1"],
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )

    n_eval = X_np.shape[0]
    n_pick = min(n_lime_samples, n_eval)
    idxs = rng.choice(n_eval, size=n_pick, replace=False)

    accum = np.zeros(X_np.shape[1], dtype=float)

    for i in idxs:
        x = X_np[i]
        proba = model.predict_proba(x.reshape(1, -1))[0]
        class_idx = int(np.argmax(proba))
        exp = explainer.explain_instance(
            data_row=x,
            predict_fn=model.predict_proba,
            labels=[class_idx],
            num_features=min(max_local_features, X_np.shape[1]),
        )
        for feat_idx, weight in exp.local_exp[class_idx]:
            accum[feat_idx] += abs(weight)

    mean_abs = accum / len(idxs)
    top_idx = np.argsort(mean_abs)[::-1][:k]
    return [feature_names[i] for i in top_idx], [float(mean_abs[i]) for i in top_idx]


def strict_intersection(list_of_lists):
    sets = [set(x) for x in list_of_lists]
    return set.intersection(*sets) if sets else set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=None, help="CSV path (default: bundled toy dataset)")
    ap.add_argument("--out", type=str, default=None, help="Output dir (default: code/interpretability/out)")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--n-lime-samples", type=int, default=200, help="Explained instances per run")
    ap.add_argument("--max-local-features", type=int, default=25, help="Per-instance explanation sparsity")
    ap.add_argument("--skip-shap", action="store_true", help="Skip SHAP (useful if SHAP isn't installed)")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    repo_root = here.parents[1]
    csv_path = Path(args.csv).expanduser().resolve() if args.csv else (repo_root / "data" / "toy" / "toy_complete_data.csv")
    out_dir = Path(args.out).expanduser().resolve() if args.out else (here / "out")
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_xy(csv_path)

    shap_runs = []
    lime_runs = []

    for seed in range(args.runs):
        model = fit_elasticnet_lr(X, y, seed=seed)

        if not args.skip_shap:
            try:
                shap_feats, _ = shap_topk(model, X, args.top_k, seed=seed)
            except Exception as e:
                print(f"[warn] SHAP failed on run {seed}: {e}")
                shap_feats = []
        else:
            shap_feats = []
        lime_feats, _ = lime_topk(
            model, X, seed=seed, k=args.top_k, n_lime_samples=args.n_lime_samples, max_local_features=args.max_local_features
        )

        shap_runs.append(shap_feats)
        lime_runs.append(lime_feats)

    # If SHAP was skipped/failed, consensus will be empty; we still write outputs.
    shap_cons = strict_intersection([r for r in shap_runs if r])
    lime_cons = strict_intersection(lime_runs)
    final = shap_cons.intersection(lime_cons) if shap_cons else lime_cons

    pd.DataFrame({f"run_{i}": shap_runs[i] for i in range(args.runs)}).to_csv(out_dir / f"shap_top{args.top_k}_by_run.csv", index=False)
    pd.DataFrame({f"run_{i}": lime_runs[i] for i in range(args.runs)}).to_csv(out_dir / f"lime_top{args.top_k}_by_run.csv", index=False)

    (out_dir / "shap_consensus.txt").write_text("\n".join(sorted(shap_cons)) + "\n")
    (out_dir / "lime_consensus.txt").write_text("\n".join(sorted(lime_cons)) + "\n")
    (out_dir / "final_biomarkers.txt").write_text("\n".join(sorted(final)) + "\n")

    print(f"SHAP consensus size: {len(shap_cons)}")
    print(f"LIME consensus size: {len(lime_cons)}")
    print(f"Final biomarkers size: {len(final)}")
    print(f"Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
