#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from rdkit import Chem
from torch_geometric.data import Batch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp4_multistep_benchmark import (
    RetroBridgeExpander,
    canonicalize_smiles,
    find_prediction_rank,
    score_valid_records,
)
from src.data.retrobridge_dataset import RetroBridgeDataset
from src.utils import disable_rdkit_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 4 gate 1A: compare official USPTO-50k test batches against the product-only planner wrapper."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--data-root", default="data/uspto50k")
    parser.add_argument("--dataset", default="uspto50k")
    parser.add_argument("--model", default="RetroBridge")
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--embeddings-dir", default="embeddings")
    parser.add_argument("--extra-nodes", type=int, default=10)
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--use-one-hot", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--sample-batch-size", type=int, default=8)
    parser.add_argument("--top-m", type=int, default=10)
    parser.add_argument("--rerank-lambda", type=float, default=0.15)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--max-reactants-per-step", type=int, default=5)
    parser.add_argument("--cache-path", default="")
    parser.add_argument("--skip-existing-cache", action="store_true")
    parser.add_argument("--search-mode", choices=["frequency", "pseudo_node"], default="frequency")
    parser.add_argument("--unirxn-config-path", default=str(REPO_ROOT / "Uni-RXN-official-master" / "config"))
    parser.add_argument("--unirxn-checkpoint", default=str(REPO_ROOT / "Uni-RXN-official-master" / "uni_rxn_base.ckpt"))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-targets", type=int, default=500)
    return parser.parse_args()


def canonicalize_nomap_smiles(smiles: str) -> str:
    if not smiles:
        return "INVALID_SMILES"
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return "INVALID_SMILES"
    if mol is None:
        return "INVALID_SMILES"
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return canonicalize_smiles(Chem.MolToSmiles(mol, canonical=True))


def canonicalize_nomap_reactant_set(smiles: str) -> str:
    if not smiles:
        return "INVALID_SMILES"
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return "INVALID_SMILES"
    if mol is None:
        return "INVALID_SMILES"
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    canonical = Chem.MolToSmiles(mol, canonical=True)
    parts = [part for part in canonical.split(".") if part]
    if not parts:
        return "INVALID_SMILES"
    return ".".join(sorted(parts))


def duplicate_rate(n_valid: int, n_unique_valid: int) -> float:
    if n_valid <= 0:
        return 0.0
    return float(max(n_valid - n_unique_valid, 0) / n_valid)


def hit_at(rank: Optional[int], k: int) -> int:
    return int(rank is not None and rank <= k)


def jaccard(a: List[str], b: List[str]) -> float:
    set_a, set_b = set(a), set(b)
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


def summarize_frame(df: pd.DataFrame, official_failures: Counter[str], wrapper_failures: Counter[str]) -> Dict[str, Any]:
    if df.empty:
        return {
            "n_targets": 0,
            "official_failure_reason_counts": dict(official_failures),
            "wrapper_failure_reason_counts": dict(wrapper_failures),
        }

    summary = {
        "n_targets": int(len(df)),
        "official_mean_valid_rate": float(df["official_valid_rate"].mean()),
        "wrapper_mean_valid_rate": float(df["wrapper_valid_rate"].mean()),
        "official_mean_unique_valid": float(df["official_n_unique_valid"].mean()),
        "wrapper_mean_unique_valid": float(df["wrapper_n_unique_valid"].mean()),
        "official_mean_duplicate_rate": float(df["official_duplicate_rate"].mean()),
        "wrapper_mean_duplicate_rate": float(df["wrapper_duplicate_rate"].mean()),
        "official_hit_at_1": float(df["official_hit_at_1"].mean()),
        "official_hit_at_3": float(df["official_hit_at_3"].mean()),
        "official_hit_at_5": float(df["official_hit_at_5"].mean()),
        "wrapper_hit_at_1": float(df["wrapper_hit_at_1"].mean()),
        "wrapper_hit_at_3": float(df["wrapper_hit_at_3"].mean()),
        "wrapper_hit_at_5": float(df["wrapper_hit_at_5"].mean()),
        "top1_agreement_rate": float(df["top1_agreement"].mean()),
        "unique_valid_jaccard_mean": float(df["unique_valid_jaccard"].mean()),
        "wrapper_minus_official_valid_rate": float((df["wrapper_valid_rate"] - df["official_valid_rate"]).mean()),
        "wrapper_minus_official_hit_at_1": float((df["wrapper_hit_at_1"] - df["official_hit_at_1"]).mean()),
        "official_failure_reason_counts": dict(official_failures),
        "wrapper_failure_reason_counts": dict(wrapper_failures),
    }
    return summary


def main() -> None:
    disable_rdkit_logging()
    args = parse_args()

    expander = RetroBridgeExpander(args)
    test_dataset = RetroBridgeDataset(
        stage="test",
        root=args.data_root,
        extra_nodes=args.extra_nodes,
        swap=args.swap,
    )

    start = max(int(args.start_index), 0)
    end = min(len(test_dataset), start + int(args.max_targets))

    rows: List[Dict[str, Any]] = []
    official_failures: Counter[str] = Counter()
    wrapper_failures: Counter[str] = Counter()

    audit_top_m = max(int(args.top_m), 5)

    for local_idx in range(start, end):
        item = test_dataset[local_idx]
        product = canonicalize_nomap_smiles(str(item.p_smiles))
        truth = canonicalize_nomap_reactant_set(str(item.r_smiles))
        official_batch = Batch.from_data_list([item])

        official_valid, official_diag = expander.sample_batch(official_batch, product)
        wrapper_valid, wrapper_diag = expander.sample_product(product)

        official_actions = score_valid_records(
            product_smiles=product,
            valid_records=official_valid,
            search_mode=args.search_mode,
            rerank_lambda=args.rerank_lambda,
            top_m=audit_top_m,
            max_reactants_per_step=args.max_reactants_per_step,
        )
        wrapper_actions = score_valid_records(
            product_smiles=product,
            valid_records=wrapper_valid,
            search_mode=args.search_mode,
            rerank_lambda=args.rerank_lambda,
            top_m=audit_top_m,
            max_reactants_per_step=args.max_reactants_per_step,
        )

        official_top1 = official_actions[0]["pred"] if official_actions else ""
        wrapper_top1 = wrapper_actions[0]["pred"] if wrapper_actions else ""
        official_rank = find_prediction_rank(official_actions, truth)
        wrapper_rank = find_prediction_rank(wrapper_actions, truth)

        official_unique = official_diag["unique_valid_predictions"]
        wrapper_unique = wrapper_diag["unique_valid_predictions"]

        official_failures.update(official_diag["failure_reason_counts"])
        wrapper_failures.update(wrapper_diag["failure_reason_counts"])

        rows.append(
            {
                "dataset_index": int(local_idx),
                "sample_index": int(local_idx - start),
                "product": product,
                "truth": truth,
                "official_n_attempted": int(official_diag["n_attempted"]),
                "official_n_valid": int(official_diag["n_valid"]),
                "official_n_unique_valid": int(official_diag["n_unique_valid"]),
                "official_valid_rate": float(official_diag["valid_rate"]),
                "official_duplicate_rate": duplicate_rate(
                    int(official_diag["n_valid"]),
                    int(official_diag["n_unique_valid"]),
                ),
                "official_true_rank": int(official_rank) if official_rank is not None else -1,
                "official_hit_at_1": hit_at(official_rank, 1),
                "official_hit_at_3": hit_at(official_rank, 3),
                "official_hit_at_5": hit_at(official_rank, 5),
                "official_top1": official_top1,
                "official_failure_reason_counts": json.dumps(
                    official_diag["failure_reason_counts"], ensure_ascii=False, sort_keys=True
                ),
                "wrapper_n_attempted": int(wrapper_diag["n_attempted"]),
                "wrapper_n_valid": int(wrapper_diag["n_valid"]),
                "wrapper_n_unique_valid": int(wrapper_diag["n_unique_valid"]),
                "wrapper_valid_rate": float(wrapper_diag["valid_rate"]),
                "wrapper_duplicate_rate": duplicate_rate(
                    int(wrapper_diag["n_valid"]),
                    int(wrapper_diag["n_unique_valid"]),
                ),
                "wrapper_true_rank": int(wrapper_rank) if wrapper_rank is not None else -1,
                "wrapper_hit_at_1": hit_at(wrapper_rank, 1),
                "wrapper_hit_at_3": hit_at(wrapper_rank, 3),
                "wrapper_hit_at_5": hit_at(wrapper_rank, 5),
                "wrapper_top1": wrapper_top1,
                "wrapper_failure_reason_counts": json.dumps(
                    wrapper_diag["failure_reason_counts"], ensure_ascii=False, sort_keys=True
                ),
                "top1_agreement": int(bool(official_top1) and official_top1 == wrapper_top1),
                "unique_valid_jaccard": jaccard(official_unique, wrapper_unique),
                "official_only_unique": int(len(set(official_unique) - set(wrapper_unique))),
                "wrapper_only_unique": int(len(set(wrapper_unique) - set(official_unique))),
            }
        )

    df = pd.DataFrame(rows)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    summary = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "search_mode": args.search_mode,
        "n_samples": int(args.n_samples),
        "top_m": int(audit_top_m),
        "start_index": int(start),
        "end_index": int(end),
    }
    summary.update(summarize_frame(df, official_failures, wrapper_failures))

    output_summary = Path(args.output_summary)
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
