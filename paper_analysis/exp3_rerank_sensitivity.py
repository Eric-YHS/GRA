#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger


RDLogger.DisableLog("rdApp.*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 3: reranking fusion-weight sensitivity analysis.")
    parser.add_argument("--csv", required=True, help="Scored CSV produced by analyze_trajectories_pseudo.py")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--freq-col", default="frequency_prob_empirical")
    parser.add_argument("--sim-col", default="sim_last_step_norm")
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    parser.add_argument("--topk", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--adaptive-base-lambda", type=float, default=0.0)
    parser.add_argument("--adaptive-tie-lambda", type=float, default=0.30)
    parser.add_argument("--adaptive-gap-threshold", type=float, default=0.02)
    parser.add_argument("--adaptive-label", default="tie_aware_gap002")
    return parser.parse_args()


def canonicalize_smiles(smi: str) -> str:
    if not smi or pd.isna(smi):
        return "INVALID_SMILES"
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return "INVALID_SMILES"
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return "INVALID_SMILES"


def ensure_canonical_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "true_canonical" not in out.columns:
        out["true_canonical"] = out["true"].map(canonicalize_smiles)
    if "pred_canonical" not in out.columns:
        out["pred_canonical"] = out["pred"].map(canonicalize_smiles)
    return out


def prepare_unique_candidates(df: pd.DataFrame, freq_col: str, sim_col: str) -> pd.DataFrame:
    work = ensure_canonical_columns(df)
    missing = [col for col in [freq_col, sim_col] if col not in work.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    unique_df = work.drop_duplicates(subset=["product", "pred_canonical"]).copy()
    unique_df[freq_col] = pd.to_numeric(unique_df[freq_col], errors="coerce").fillna(0.0)
    unique_df[sim_col] = pd.to_numeric(unique_df[sim_col], errors="coerce").fillna(0.0)
    return unique_df


def compute_topk_metrics(df_sorted: pd.DataFrame, topks: Iterable[int]) -> List[Dict]:
    total_products = int(df_sorted["product"].nunique())
    ground_truth = (
        df_sorted.drop_duplicates(subset=["product"])
        .set_index("product")["true_canonical"]
        .to_dict()
    )
    results: List[Dict] = []
    for k in topks:
        topk_df = df_sorted.groupby("product").head(k)
        merged = topk_df.merge(pd.Series(ground_truth, name="ground_truth"), left_on="product", right_index=True)
        hits = int((merged["pred_canonical"] == merged["ground_truth"]).groupby(merged["product"]).any().sum())
        results.append(
            {
                "top_k": int(k),
                "hits": hits,
                "total": total_products,
                "accuracy": float(100.0 * hits / total_products) if total_products else 0.0,
            }
        )
    return results


def evaluate_lambda(unique_df: pd.DataFrame, freq_col: str, sim_col: str, lam: float, topks: Iterable[int]) -> List[Dict]:
    scored = unique_df.copy()
    scored["rerank_score"] = (1.0 - lam) * scored[freq_col] + lam * scored[sim_col]
    scored = scored.sort_values(["product", "rerank_score"], ascending=[True, False], kind="mergesort")
    rows = compute_topk_metrics(scored, topks)
    for row in rows:
        row["setting"] = "fixed_lambda"
        row["lambda"] = float(lam)
    return rows


def compute_frequency_gap_lambda(
    unique_df: pd.DataFrame,
    freq_col: str,
    base_lambda: float,
    tie_lambda: float,
    gap_threshold: float,
) -> pd.Series:
    def _lambda_for_group(group: pd.DataFrame) -> float:
        freq_sorted = group.sort_values(freq_col, ascending=False, kind="mergesort")[freq_col].tolist()
        if len(freq_sorted) < 2:
            gap = 1.0
        else:
            gap = float(freq_sorted[0] - freq_sorted[1])
        return tie_lambda if gap < gap_threshold else base_lambda

    lambdas = unique_df.groupby("product", sort=False).apply(_lambda_for_group)
    return unique_df["product"].map(lambdas)


def evaluate_adaptive(
    unique_df: pd.DataFrame,
    freq_col: str,
    sim_col: str,
    base_lambda: float,
    tie_lambda: float,
    gap_threshold: float,
    label: str,
    topks: Iterable[int],
) -> List[Dict]:
    scored = unique_df.copy()
    scored["lambda_product"] = compute_frequency_gap_lambda(scored, freq_col, base_lambda, tie_lambda, gap_threshold)
    scored["rerank_score"] = (1.0 - scored["lambda_product"]) * scored[freq_col] + scored["lambda_product"] * scored[sim_col]
    scored = scored.sort_values(["product", "rerank_score"], ascending=[True, False], kind="mergesort")
    rows = compute_topk_metrics(scored, topks)
    for row in rows:
        row["setting"] = label
        row["lambda"] = None
        row["base_lambda"] = float(base_lambda)
        row["tie_lambda"] = float(tie_lambda)
        row["gap_threshold"] = float(gap_threshold)
    return rows


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    unique_df = prepare_unique_candidates(df, args.freq_col, args.sim_col)

    all_rows: List[Dict] = []
    for lam in args.lambdas:
        all_rows.extend(evaluate_lambda(unique_df, args.freq_col, args.sim_col, lam, args.topk))

    all_rows.extend(
        evaluate_adaptive(
            unique_df,
            args.freq_col,
            args.sim_col,
            args.adaptive_base_lambda,
            args.adaptive_tie_lambda,
            args.adaptive_gap_threshold,
            args.adaptive_label,
            args.topk,
        )
    )

    result_df = pd.DataFrame(all_rows)
    result_df.to_csv(output_dir / "lambda_sweep_results.csv", index=False)

    fixed = result_df[result_df["setting"] == "fixed_lambda"].copy()
    pivot = fixed.pivot(index="lambda", columns="top_k", values="accuracy").reset_index().rename_axis(None, axis=1)
    pivot.to_csv(output_dir / "lambda_sweep_pivot.csv", index=False)

    summary = {
        "csv": str(Path(args.csv).resolve()),
        "freq_col": args.freq_col,
        "sim_col": args.sim_col,
        "lambdas": [float(x) for x in args.lambdas],
        "adaptive": {
            "label": args.adaptive_label,
            "base_lambda": float(args.adaptive_base_lambda),
            "tie_lambda": float(args.adaptive_tie_lambda),
            "gap_threshold": float(args.adaptive_gap_threshold),
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    best_top1 = fixed[fixed["top_k"] == 1].sort_values(["accuracy", "lambda"], ascending=[False, True]).iloc[0].to_dict()
    adaptive_top1 = result_df[(result_df["setting"] == args.adaptive_label) & (result_df["top_k"] == 1)].iloc[0].to_dict()

    print("Fixed-lambda sweep:")
    print(pivot.to_string(index=False))
    print("\nBest fixed lambda (Top-1):")
    print(json.dumps(best_top1, indent=2, default=str))
    print("\nAdaptive variant (Top-1):")
    print(json.dumps(adaptive_top1, indent=2, default=str))


if __name__ == "__main__":
    main()
