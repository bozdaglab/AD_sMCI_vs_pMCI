#!/usr/bin/env python3
"""
Early & Late Integration (Majority Vote) Runner

- Early integration: concatenate all modality features and train a single model.
- Late integration: train one model per modality and combine hard predictions (0/1) by majority vote.

Models included:
  - L1 Logistic Regression (L1)
  - Linear SVM (SVM)
  - Random Forest (RF)
  - XGBoost (XGBOOST)
  - Neural Network (MLPClassifier) (NN)

Designed to run cleanly in a GitHub repo with repo-relative paths and the toy dataset by default.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from joblib import dump

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# XGBoost is optional; script will skip it if not installed.
try:
    from xgboost import XGBClassifier  # type: ignore
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False


RANDOM_STATE = 42


@dataclass
class RunResult:
    setting: str              # "early" or "late"
    model: str                # e.g., "RF"
    auc: Optional[float]
    accuracy: float
    bal_accuracy: float
    f1: float
    tn: int
    fp: int
    fn: int
    tp: int


def repo_root_from_this_file() -> Path:
    # Assumes script sits in repo (or can run standalone). If not found, fall back to cwd.
    here = Path(__file__).resolve()
    for parent in [here.parent] + list(here.parents):
        if (parent / "data").exists() or (parent / ".git").exists():
            return parent
    return Path.cwd()


def load_data(csv_path: Path, label_col: str = "Phenotype") -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(csv_path)
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in {csv_path}. Columns: {list(df.columns)[:20]} ...")

    y_raw = df[label_col].to_numpy()

    # Toy data uses 1/2; map to 0/1
    uniq = sorted(pd.unique(y_raw).tolist())
    if set(uniq) == {1, 2}:
        y = (y_raw == 2).astype(int)
    else:
        # If already 0/1 or other binary encoding, coerce safely
        if len(uniq) != 2:
            raise ValueError(f"Expected binary labels; got unique values: {uniq}")
        # map smallest -> 0, largest -> 1
        y = (y_raw == max(uniq)).astype(int)

    X = df.drop(columns=[label_col])
    return X, y


def infer_modalities(X: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Infers modalities by suffix after last '_' in column names.
    Example: snp_0_snp -> modality 'snp'
    """
    modalities: Dict[str, List[str]] = {}
    for c in X.columns:
        mod = c.split("_")[-1]
        modalities.setdefault(mod, []).append(c)
    # stable ordering
    return {k: modalities[k] for k in sorted(modalities.keys())}


def make_model(model_name: str) -> Pipeline:
    model_name = model_name.upper()

    if model_name == "L1":
        # L1-regularized logistic regression
        clf = LogisticRegression(
            penalty="l1",
            solver="saga",
            max_iter=5000,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    if model_name == "SVM":
        # LinearSVC for stability; provides decision_function (not proba).
        clf = LinearSVC(random_state=RANDOM_STATE)
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    if model_name == "RF":
        clf = RandomForestClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced",
        )
        return Pipeline([("clf", clf)])

    if model_name == "XGBOOST":
        if not _HAS_XGB:
            raise RuntimeError("xgboost is not installed. Install it or remove XGBOOST from --models.")
        clf = XGBClassifier(
            n_estimators=600,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=4,
            tree_method="hist",
            eval_metric="logloss",
            use_label_encoder=False,
        )
        return Pipeline([("clf", clf)])

    if model_name in ("NN", "NEURAL", "NEURALNETWORK", "NEURAL_NETWORK"):
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            max_iter=500,
            random_state=RANDOM_STATE,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    raise ValueError(f"Unknown model: {model_name}")


def get_score(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """
    Returns a continuous score for AUC computation.
    Prefer predict_proba; otherwise use decision_function and min-max scale to [0,1].
    """
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)[:, 1]
            return proba
        except Exception:
            pass

    # decision_function for LinearSVC
    if hasattr(model, "decision_function"):
        dec = model.decision_function(X)
        # scale to 0..1 for AUC
        scaler = MinMaxScaler()
        return scaler.fit_transform(np.asarray(dec).reshape(-1, 1)).ravel()

    # fallback: use hard preds as score (AUC may be undefined)
    return model.predict(X).astype(float)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_score: Optional[np.ndarray]) -> Tuple[Optional[float], float, float, float, int, int, int, int]:
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred))

    auc: Optional[float]
    try:
        auc = float(roc_auc_score(y_true, y_score)) if y_score is not None else None
    except Exception:
        auc = None

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return auc, acc, bal_acc, f1, int(tn), int(fp), int(fn), int(tp)


def run_early(
    model_name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    out_dir: Path,
) -> RunResult:
    model = make_model(model_name)
    model.fit(X_train.to_numpy(), y_train)

    y_pred = model.predict(X_test.to_numpy()).astype(int)
    y_score = get_score(model, X_test.to_numpy())

    auc, acc, bal_acc, f1, tn, fp, fn, tp = evaluate(y_test, y_pred, y_score)

    dump(model, out_dir / f"{model_name.lower()}_early.joblib")

    return RunResult("early", model_name.upper(), auc, acc, bal_acc, f1, tn, fp, fn, tp)


def run_late_majority_vote(
    model_name: str,
    modalities: Dict[str, List[str]],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    out_dir: Path,
    tie_break_to_one: bool = True,
) -> RunResult:
    modality_models: Dict[str, Pipeline] = {}

    test_votes = []
    for mod, cols in modalities.items():
        m = make_model(model_name)
        m.fit(X_train[cols].to_numpy(), y_train)
        modality_models[mod] = m

        vote = m.predict(X_test[cols].to_numpy()).astype(int)
        test_votes.append(vote)

    votes = np.vstack(test_votes).T  # shape: (n_samples, n_modalities)
    vote_fraction = votes.mean(axis=1)  # fraction voting 1

    thresh = 0.5
    if tie_break_to_one:
        y_pred = (vote_fraction >= thresh).astype(int)
    else:
        y_pred = (vote_fraction > thresh).astype(int)

    # score for AUC: vote fraction in [0,1] derived from hard votes (NOT probabilities)
    y_score = vote_fraction

    auc, acc, bal_acc, f1, tn, fp, fn, tp = evaluate(y_test, y_pred, y_score)

    dump(modality_models, out_dir / f"{model_name.lower()}_late_models.joblib")

    return RunResult("late", model_name.upper(), auc, acc, bal_acc, f1, tn, fp, fn, tp)


def main() -> None:
    global RANDOM_STATE
  
    root = repo_root_from_this_file()
    default_data = root / "data" / "toy" / "toy_complete_data.csv"

    parser = argparse.ArgumentParser(description="Run Early & Late Integration for multiple models.")
    parser.add_argument("--data", type=str, default=str(default_data), help="Path to CSV dataset.")
    parser.add_argument("--out", type=str, default=str(root / "code" / "early_late" / "out"), help="Output directory.")
    parser.add_argument("--models", nargs="+", default=["L1", "SVM", "RF", "XGBOOST", "NN"],
                        help="Subset of models to run: L1 SVM RF XGBOOST NN")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed.")
    parser.add_argument("--tie-break-to-one", action="store_true", help="If set, ties in majority vote predict 1 (default).")
    parser.add_argument("--tie-break-to-zero", action="store_true", help="If set, ties in majority vote predict 0.")
    args = parser.parse_args()

    data_path = Path(args.data).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # resolve tie break
    tie_break_to_one = True
    if args.tie_break_to_zero:
        tie_break_to_one = False
    if args.tie_break_to_one:
        tie_break_to_one = True

    RANDOM_STATE = int(args.seed)

    X, y = load_data(data_path, label_col="Phenotype")
    modalities = infer_modalities(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(args.test_size), random_state=RANDOM_STATE, stratify=y
    )

    results: List[RunResult] = []
    run_meta = {
        "data": str(data_path),
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "modalities": {k: len(v) for k, v in modalities.items()},
        "test_size": float(args.test_size),
        "seed": int(RANDOM_STATE),
        "tie_break_to_one": bool(tie_break_to_one),
        "models_requested": [m.upper() for m in args.models],
        "xgboost_available": bool(_HAS_XGB),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2))

    for m in args.models:
        m_up = m.upper()
        if m_up == "XGBOOST" and not _HAS_XGB:
            print("Skipping XGBOOST because xgboost is not installed.")
            continue

        # Early
        results.append(run_early(m_up, X_train, X_test, y_train, y_test, out_dir))
        # Late (majority vote)
        results.append(run_late_majority_vote(m_up, modalities, X_train, X_test, y_train, y_test, out_dir, tie_break_to_one=tie_break_to_one))

    # Save results table
    df_res = pd.DataFrame([r.__dict__ for r in results]).sort_values(["model", "setting"])
    df_res.to_csv(out_dir / "metrics_early_late.csv", index=False)

    print("\n=== Early/Late Integration Metrics ===")
    print(df_res.to_string(index=False))

    print(f"\nSaved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
