#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger


RDLogger.DisableLog("rdApp.*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 2: base vs GRG win/loss and failure-mode analysis.")
    parser.add_argument("--grg-csv", required=True, help="GRG sampling csv with id/class/sample_idx columns.")
    parser.add_argument("--base-csv", required=True, help="Base sampling csv.")
    parser.add_argument("--rc-csv", required=True, help="CSV with id -> multi-RC label.")
    parser.add_argument("--train-csv", required=False, help="Optional train csv for class frequency statistics.")
    parser.add_argument("--samples-per-input", type=int, default=100)
    parser.add_argument("--num-reactions", type=int, default=500)
    parser.add_argument(
        "--grg-canonicalization",
        choices=["official", "legacy"],
        default="official",
        help="Canonicalization mode for GRG predictions.",
    )
    parser.add_argument(
        "--base-canonicalization",
        choices=["official", "legacy"],
        default="legacy",
        help="Canonicalization mode for Base predictions.",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def canonicalize_official(smiles: str) -> str:
    if not isinstance(smiles, str):
        return "INVALID_SMILES"
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "INVALID_SMILES"
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return "INVALID_SMILES"


def canonicalize_legacy(smiles: str) -> str:
    if not isinstance(smiles, str):
        return ""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return smiles.strip()
    try:
        return Chem.MolToSmiles(mol)
    except Exception:
        return smiles.strip()


def get_canonicalizer(mode: str):
    if mode == "official":
        return canonicalize_official
    if mode == "legacy":
        return canonicalize_legacy
    raise ValueError(f"Unsupported canonicalization mode: {mode}")


def summarize_group(group: pd.DataFrame, key_value, key_name: str, canonicalize) -> Dict:
    work = group.copy()
    work["pred_c"] = work["pred"].map(canonicalize)
    true_raw = work["true"].iloc[0]
    true_c = canonicalize(true_raw)

    counts = (
        work.groupby("pred_c", dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["count", "pred_c"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    top1_pred = counts.iloc[0]["pred_c"]
    top1_count = int(counts.iloc[0]["count"])

    sampled_true = bool((counts["pred_c"] == true_c).any())
    true_rank: Optional[int]
    true_count: int
    if sampled_true:
        true_pos = counts.index[counts["pred_c"] == true_c][0]
        true_rank = int(true_pos + 1)
        true_count = int(counts.iloc[true_pos]["count"])
    else:
        true_rank = None
        true_count = 0

    return {
        key_name: key_value,
        "product": work["product"].iloc[0],
        "true": true_raw,
        "true_c": true_c,
        "group_size": int(len(work)),
        "unique_preds": int(work["pred_c"].nunique()),
        "top1_pred": top1_pred,
        "top1_correct": bool(top1_pred == true_c),
        "top1_count": top1_count,
        "top1_confidence": float(top1_count / max(len(work), 1)),
        "sampled_true": sampled_true,
        "true_count": true_count,
        "true_confidence": float(true_count / max(len(work), 1)),
        "true_rank": true_rank,
    }


def summarize_grg(df: pd.DataFrame, canonicalize) -> pd.DataFrame:
    rows = []
    for reaction_pos, group in df.groupby("reaction_pos", sort=True):
        row = summarize_group(group, int(reaction_pos), "reaction_pos", canonicalize)
        row["class"] = int(group["class"].iloc[0])
        row["id"] = group["id"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_base(df: pd.DataFrame, metadata: pd.DataFrame, samples_per_input: int, canonicalize) -> pd.DataFrame:
    work = df.iloc[: len(metadata) * samples_per_input].copy().reset_index(drop=True)
    work["group"] = np.arange(len(work)) // samples_per_input
    rows = []
    for group_idx, group in work.groupby("group", sort=True):
        row = summarize_group(group, int(group_idx), "group", canonicalize)
        meta = metadata.iloc[group_idx]
        row["id"] = meta["id"]
        row["class"] = int(meta["class"])
        rows.append(row)
    result = pd.DataFrame(rows)
    result = result.sort_values("group").reset_index(drop=True)
    return result


def add_bucket(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["bucket"] = "neither"
    out.loc[out["top1_correct_grg"] & out["top1_correct_base"], "bucket"] = "both"
    out.loc[out["top1_correct_grg"] & ~out["top1_correct_base"], "bucket"] = "grg_only"
    out.loc[~out["top1_correct_grg"] & out["top1_correct_base"], "bucket"] = "base_only"
    return out


def safe_rate(series: pd.Series) -> float:
    if len(series) == 0:
        return float("nan")
    return float(series.mean())


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    grg_canonicalize = get_canonicalizer(args.grg_canonicalization)
    base_canonicalize = get_canonicalizer(args.base_canonicalization)

    grg_df = pd.read_csv(args.grg_csv)
    base_df = pd.read_csv(args.base_csv)
    rc_df = pd.read_csv(args.rc_csv)

    meta = grg_df[grg_df["sample_idx"] == 0][["id", "class", "product", "true"]].reset_index(drop=True)
    meta = meta.iloc[: args.num_reactions].copy().reset_index(drop=True)
    meta["reaction_pos"] = np.arange(len(meta))

    base_first = base_df.iloc[:: args.samples_per_input][["product", "true"]].head(len(meta)).reset_index(drop=True)
    if not (meta["product"].reset_index(drop=True) == base_first["product"]).all():
        raise RuntimeError("Base and GRG product order does not align for the selected subset.")
    if not (meta["true"].reset_index(drop=True) == base_first["true"]).all():
        raise RuntimeError("Base and GRG ground-truth order does not align for the selected subset.")

    grg_sel = grg_df[grg_df["sample_idx"] < args.samples_per_input].copy().reset_index(drop=True)
    grg_sel["reaction_pos"] = grg_sel.groupby("sample_idx", sort=True).cumcount()
    grg_sel = grg_sel[grg_sel["reaction_pos"] < args.num_reactions].copy()
    grg_sum = summarize_grg(grg_sel, grg_canonicalize)
    grg_sum = meta.merge(grg_sum.drop(columns=["id", "class", "product", "true"], errors="ignore"), on="reaction_pos", how="left")

    base_sum = summarize_base(base_df, meta[["id", "class"]], args.samples_per_input, base_canonicalize)
    base_sum["reaction_pos"] = np.arange(len(base_sum))

    merged = grg_sum.merge(base_sum, on=["reaction_pos", "id", "class"], suffixes=("_grg", "_base"))
    merged = add_bucket(merged)

    if "is_muilti_rc" in rc_df.columns:
        rc_info = rc_df[["id", "class", "is_muilti_rc"]].iloc[: len(meta)].copy().reset_index(drop=True)
        rc_info["reaction_pos"] = np.arange(len(rc_info))
        if not (rc_info["id"] == meta["id"]).all() or not (rc_info["class"] == meta["class"]).all():
            raise RuntimeError("RC annotation order does not align with the selected GRG subset.")
        merged = merged.merge(rc_info[["reaction_pos", "is_muilti_rc"]], on="reaction_pos", how="left")

    if args.train_csv:
        train_df = pd.read_csv(args.train_csv)
        class_freq = train_df["class"].value_counts().sort_index().rename("train_class_count").reset_index()
        class_freq = class_freq.rename(columns={"index": "class"})
        merged = merged.merge(class_freq, on="class", how="left")

    overall = merged["bucket"].value_counts().rename_axis("bucket").reset_index(name="count")
    overall["rate"] = overall["count"] / len(merged)
    overall.to_csv(output_dir / "overall_win_loss.csv", index=False)

    method_top1 = pd.DataFrame(
        [
            {"method": "grg", "top1_correct": int(merged["top1_correct_grg"].sum()), "top1_accuracy": float(merged["top1_correct_grg"].mean())},
            {"method": "base", "top1_correct": int(merged["top1_correct_base"].sum()), "top1_accuracy": float(merged["top1_correct_base"].mean())},
        ]
    )
    method_top1.to_csv(output_dir / "overall_top1_accuracy.csv", index=False)

    class_counts = pd.crosstab(merged["class"], merged["bucket"]).reset_index()
    class_counts.to_csv(output_dir / "win_loss_by_class_counts.csv", index=False)

    class_rates = (
        pd.crosstab(merged["class"], merged["bucket"], normalize="index")
        .reset_index()
        .rename_axis(None, axis=1)
    )
    class_rates.to_csv(output_dir / "win_loss_by_class_rates.csv", index=False)
    class_accuracy = (
        merged.groupby("class")
        .agg(
            n=("reaction_pos", "size"),
            grg_top1=("top1_correct_grg", "mean"),
            base_top1=("top1_correct_base", "mean"),
        )
        .reset_index()
    )
    class_accuracy["delta_grg_minus_base"] = class_accuracy["grg_top1"] - class_accuracy["base_top1"]
    class_accuracy.to_csv(output_dir / "top1_accuracy_by_class.csv", index=False)

    if "is_muilti_rc" in merged.columns:
        rc_counts = pd.crosstab(merged["is_muilti_rc"], merged["bucket"]).reset_index()
        rc_counts.to_csv(output_dir / "win_loss_by_multi_rc_counts.csv", index=False)
        rc_rates = (
            pd.crosstab(merged["is_muilti_rc"], merged["bucket"], normalize="index")
            .reset_index()
            .rename_axis(None, axis=1)
        )
        rc_rates.to_csv(output_dir / "win_loss_by_multi_rc_rates.csv", index=False)

    base_only = merged[merged["bucket"] == "base_only"].copy()
    grg_only = merged[merged["bucket"] == "grg_only"].copy()

    def enrich_failure(df: pd.DataFrame, winner: str, loser: str) -> pd.DataFrame:
        cols = [
            "id",
            "class",
            "product_grg",
            "true_grg",
            f"top1_pred_{winner}",
            f"top1_confidence_{winner}",
            f"top1_pred_{loser}",
            f"top1_confidence_{loser}",
            f"sampled_true_{loser}",
            f"true_rank_{loser}",
            f"true_confidence_{loser}",
            "is_muilti_rc" if "is_muilti_rc" in df.columns else None,
            "train_class_count" if "train_class_count" in df.columns else None,
        ]
        cols = [c for c in cols if c is not None]
        out = df[cols].copy()
        out = out.rename(
            columns={
                "product_grg": "product",
                "true_grg": "true",
                f"top1_pred_{winner}": f"{winner}_top1_pred",
                f"top1_confidence_{winner}": f"{winner}_top1_confidence",
                f"top1_pred_{loser}": f"{loser}_top1_pred",
                f"top1_confidence_{loser}": f"{loser}_top1_confidence",
                f"sampled_true_{loser}": f"{loser}_sampled_true",
                f"true_rank_{loser}": f"{loser}_true_rank",
                f"true_confidence_{loser}": f"{loser}_true_confidence",
            }
        )
        sort_cols = [f"{loser}_sampled_true", f"{loser}_top1_confidence"]
        out = out.sort_values(sort_cols, ascending=[False, False], kind="mergesort").reset_index(drop=True)
        return out

    base_only_table = enrich_failure(base_only, winner="base", loser="grg")
    grg_only_table = enrich_failure(grg_only, winner="grg", loser="base")
    base_only_table.to_csv(output_dir / "base_only_wins_examples.csv", index=False)
    grg_only_table.to_csv(output_dir / "grg_only_wins_examples.csv", index=False)

    failure_summary = pd.DataFrame(
        [
            {
                "bucket": "base_only",
                "count": int(len(base_only)),
                "loser_sampled_true_rate": safe_rate(base_only["sampled_true_grg"]),
                "loser_true_in_top3_rate": safe_rate(base_only["true_rank_grg"].fillna(999) <= 3),
                "loser_true_in_top5_rate": safe_rate(base_only["true_rank_grg"].fillna(999) <= 5),
            },
            {
                "bucket": "grg_only",
                "count": int(len(grg_only)),
                "loser_sampled_true_rate": safe_rate(grg_only["sampled_true_base"]),
                "loser_true_in_top3_rate": safe_rate(grg_only["true_rank_base"].fillna(999) <= 3),
                "loser_true_in_top5_rate": safe_rate(grg_only["true_rank_base"].fillna(999) <= 5),
            },
        ]
    )
    failure_summary.to_csv(output_dir / "failure_mode_summary.csv", index=False)

    summary = {
        "n_reactions": int(len(merged)),
        "grg_canonicalization": args.grg_canonicalization,
        "base_canonicalization": args.base_canonicalization,
        "overall_counts": overall.set_index("bucket")["count"].to_dict(),
        "overall_rates": overall.set_index("bucket")["rate"].to_dict(),
        "base_only_loser_sampled_true_rate": safe_rate(base_only["sampled_true_grg"]),
        "base_only_loser_true_in_top3_rate": safe_rate(base_only["true_rank_grg"].fillna(999) <= 3),
        "grg_only_loser_sampled_true_rate": safe_rate(grg_only["sampled_true_base"]),
        "grg_only_loser_true_in_top3_rate": safe_rate(grg_only["true_rank_base"].fillna(999) <= 3),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
