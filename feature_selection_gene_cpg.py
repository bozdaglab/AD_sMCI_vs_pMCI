#!/usr/bin/env python3
"""Gene / CpG feature-selection (public repo version).

This script keeps a runnable example for GitHub using the bundled toy dataset,
while preserving the key paper-style step of selecting features by effect size:

    selected_* = log2fc[abs(log2fc) >= 0.25]

Behavior
- Loads a CSV with a binary `Phenotype` column.
- Detects gene expression columns by suffix `_gene` and CpG methylation columns
  by suffix `_cpg` (if present).
- For each feature set (genes / CpGs), computes class-wise means and log2 fold
  change (pMCI vs sMCI), then filters by |log2FC| >= threshold (default 0.25).
- Ranks the filtered features with mutual information and writes top-N lists.
- Always writes an overall ranking as a fallback.

Notes
- Toy data may not contain `_cpg` columns; the CpG branch will be skipped.
- For methylation beta values, log2FC is a simple effect-size proxy; you may
  prefer mean difference instead. This implementation keeps the original step
  you requested for parity.

Usage
  python code/feature_selection/feature_selection_gene_cpg.py \
      --csv data/toy/toy_complete_data.csv \
      --out out/feature_selection \
      --top 50 \
      --log2fc-thresh 0.25
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

LABEL_COL = "Phenotype"


def load_xy(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(csv_path)
    if LABEL_COL not in df.columns:
        raise ValueError(f"Expected a '{LABEL_COL}' column.")
    y_raw = df[LABEL_COL].astype(int)
    uniq = sorted(y_raw.unique().tolist())
    if uniq == [1, 2]:
        # sMCI=1, pMCI=2  -> 0/1
        y = (y_raw - 1).astype(int).to_numpy()
    elif len(uniq) == 2:
        y = y_raw.map({uniq[0]: 0, uniq[1]: 1}).astype(int).to_numpy()
    else:
        raise ValueError(f"Expected binary labels, got: {uniq}")
    X = df.drop(columns=[LABEL_COL])
    return X, y


def compute_log2fc(X: pd.DataFrame, y: np.ndarray, eps: float = 1e-9) -> pd.Series:
    """Compute log2 fold change of feature means: class1 / class0.

    log2FC = log2( mean(y=1) / mean(y=0) )
    eps avoids division by zero.
    """
    X0 = X.loc[y == 0]
    X1 = X.loc[y == 1]
    m0 = X0.mean(axis=0)
    m1 = X1.mean(axis=0)
    log2fc = np.log2((m1 + eps) / (m0 + eps))
    return pd.Series(log2fc, index=X.columns, name="log2fc")


def rank_and_save(
    X: pd.DataFrame,
    y: np.ndarray,
    out_csv: Path,
    top: int,
    seed: int = 42,
) -> pd.DataFrame:
    if X.shape[1] == 0:
        raise ValueError("No features to rank (empty feature matrix).")
    mi = mutual_info_classif(X.to_numpy(), y, random_state=seed)
    res = (
        pd.DataFrame({"feature": X.columns, "score": mi})
        .sort_values("score", ascending=False)
        .head(top)
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_csv, index=False)
    return res


def log2fc_filter(
    X: pd.DataFrame,
    y: np.ndarray,
    thresh: float,
    eps: float = 1e-9,
) -> tuple[pd.DataFrame, pd.Series]:
    """Filter features by absolute log2FC threshold."""
    log2fc = compute_log2fc(X, y, eps=eps)
    selected = log2fc[log2fc.abs() >= thresh]  # <-- requested key step
    X_sel = X[selected.index]
    return X_sel, log2fc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=None, help="CSV path (default: toy dataset)")
    ap.add_argument("--out", type=str, default=None, help="Output dir (default: repo_root/out/feature_selection)")
    ap.add_argument("--top", type=int, default=50, help="Top N features to write per ranking")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for MI")
    ap.add_argument("--log2fc-thresh", type=float, default=0.25, help="Abs(log2FC) threshold")
    ap.add_argument("--eps", type=float, default=1e-9, help="Small constant to avoid division by zero")
    args = ap.parse_args()

    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    csv_path = Path(args.csv).expanduser().resolve() if args.csv else (repo_root / "data" / "toy" / "toy_complete_data.csv")
    out_dir = Path(args.out).expanduser().resolve() if args.out else (repo_root / "out" / "feature_selection")
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_xy(csv_path)

    gene_cols = [c for c in X.columns if c.endswith("_gene")]
    cpg_cols = [c for c in X.columns if c.endswith("_cpg")]

    # Genes
    if gene_cols:
        Xg = X[gene_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        Xg_sel, log2fc_g = log2fc_filter(Xg, y, thresh=args.log2fc_thresh, eps=args.eps)

        # Save full log2FC table + selected list
        log2fc_g.to_csv(out_dir / "gene_log2fc.csv", header=True)
        log2fc_g[log2fc_g.abs() >= args.log2fc_thresh].to_csv(out_dir / "gene_selected_by_log2fc.csv", header=True)

        if Xg_sel.shape[1] > 0:
            rank_and_save(Xg_sel, y, out_dir / "gene_selected_log2fc_then_mi_top.csv", top=args.top, seed=args.seed)
        else:
            # If threshold selects nothing, still provide MI ranking for all genes
            rank_and_save(Xg, y, out_dir / "gene_mutual_information_top.csv", top=args.top, seed=args.seed)

    # CpGs
    if cpg_cols:
        Xc = X[cpg_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        Xc_sel, log2fc_c = log2fc_filter(Xc, y, thresh=args.log2fc_thresh, eps=args.eps)

        log2fc_c.to_csv(out_dir / "cpg_log2fc.csv", header=True)
        log2fc_c[log2fc_c.abs() >= args.log2fc_thresh].to_csv(out_dir / "cpg_selected_by_log2fc.csv", header=True)

        if Xc_sel.shape[1] > 0:
            rank_and_save(Xc_sel, y, out_dir / "cpg_selected_log2fc_then_mi_top.csv", top=args.top, seed=args.seed)
        else:
            rank_and_save(Xc, y, out_dir / "cpg_mutual_information_top.csv", top=args.top, seed=args.seed)

    # Fallback: overall MI ranking (all features)
    X_all = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    rank_and_save(X_all, y, out_dir / "all_features_mutual_information_top.csv", top=args.top, seed=args.seed)

    print(f"Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
