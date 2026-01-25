#!/usr/bin/env python3
"""Gene / CpG feature-selection example (public repo version).

The original notebook depended on private ADNI/UPenn data files. This script
keeps a runnable example for GitHub using the bundled toy dataset.

Behavior:
- If columns ending with '_gene' exist, treats them as gene expression features.
- If columns ending with '_cpg' exist, treats them as methylation CpG features.
- Otherwise, uses all non-target columns.

It then ranks features with mutual information and writes top-N lists.

Usage:
  python code/feature_selection/feature_selection_gene_cpg.py \
      --csv data/toy/toy_complete_data.csv \
      --out out/feature_selection \
      --top 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

LABEL_COL = "Phenotype"


def load_xy(csv_path: Path):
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
    return X, y


def rank_and_save(X: pd.DataFrame, y: np.ndarray, out_csv: Path, top: int, seed: int = 42):
    mi = mutual_info_classif(X.values, y, random_state=seed)
    res = pd.DataFrame({"feature": X.columns, "score": mi}).sort_values("score", ascending=False).head(top)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_csv, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=None, help="CSV path (default: toy dataset)")
    ap.add_argument("--out", type=str, default=None, help="Output dir")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    csv_path = Path(args.csv).expanduser().resolve() if args.csv else (repo_root / "data" / "toy" / "toy_complete_data.csv")
    out_dir = Path(args.out).expanduser().resolve() if args.out else (repo_root / "out" / "feature_selection")
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_xy(csv_path)

    gene_cols = [c for c in X.columns if c.endswith("_gene")]
    cpg_cols = [c for c in X.columns if c.endswith("_cpg")]

    if gene_cols:
        rank_and_save(X[gene_cols], y, out_dir / "gene_mutual_information_top.csv", top=args.top, seed=args.seed)
    if cpg_cols:
        rank_and_save(X[cpg_cols], y, out_dir / "cpg_mutual_information_top.csv", top=args.top, seed=args.seed)

    # Fallback: overall ranking
    rank_and_save(X, y, out_dir / "all_features_mutual_information_top.csv", top=args.top, seed=args.seed)

    print(f"Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
