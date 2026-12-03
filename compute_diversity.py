#!/usr/bin/env python3
"""Compute diversity of predicted reactants per product from RetroBridge CSV outputs."""

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculates the average number of unique predicted reactant sets per product "
            "given a RetroBridge sampling CSV."
        )
    )
    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to the samples_reranked CSV file."
    )
    parser.add_argument(
        "--group-cols",
        default="",
        help=(
            "Comma-separated column names used to group rows that belong to the same product. "
            "Leave empty (default) when grouping by fixed block size."
        ),
    )
    parser.add_argument(
        "--pred-col",
        default="pred",
        help="Column containing the predicted reactant sets (default: 'pred').",
    )
    parser.add_argument(
        "--fixed-group-size",
        type=int,
        default=100,
        help=(
            "If > 0, ignore --group-cols and split the CSV into fixed-size blocks of this many rows "
            "(0-based by row order). Useful when each product occurrence has a fixed number of samples "
            "and identical products should be treated as separate groups."
        ),
    )
    return parser.parse_args()


def compute_diversity(csv_path: Path, group_cols: list[str], pred_col: str, fixed_group_size: int = 0) -> dict[str, float]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if fixed_group_size and fixed_group_size > 0:
        df = df.reset_index(drop=True)
        df["__group"] = df.index // fixed_group_size
        group_cols = ["__group"]

    required_cols = set(group_cols + [pred_col])
    missing = required_cols.difference(df.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"Missing required column(s) in CSV: {missing_cols}")

    # Count distinct reactant predictions for each product-level group.
    unique_counts = df.groupby(group_cols)[pred_col].nunique()

    counts = df.groupby(group_cols).size()

    return {
        "groups": int(len(unique_counts)),
        "average_diversity": float(unique_counts.mean()),
        "median_diversity": float(unique_counts.median()),
        "min_diversity": float(unique_counts.min()),
        "max_diversity": float(unique_counts.max()),
        "average_samples_per_group": float(counts.mean()),
    }


def main() -> None:
    args = parse_args()
    group_cols = [col.strip() for col in args.group_cols.split(",") if col.strip()]
    if not group_cols and not (args.fixed_group_size and args.fixed_group_size > 0):
        raise ValueError("At least one grouping column must be provided via --group-cols, "
                         "or --fixed-group-size must be set > 0.")

    metrics = compute_diversity(args.csv_path, group_cols, args.pred_col, fixed_group_size=args.fixed_group_size)

    print(f"Analyzed groups: {metrics['groups']}")
    print(f"Average unique reactant sets per group: {metrics['average_diversity']:.4f}")
    print(f"Median unique reactant sets per group: {metrics['median_diversity']:.4f}")
    print(f"Min unique reactant sets per group: {metrics['min_diversity']:.4f}")
    print(f"Max unique reactant sets per group: {metrics['max_diversity']:.4f}")
    print(f"Average samples per group: {metrics['average_samples_per_group']:.2f}")


if __name__ == "__main__":
    main()
