#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp4_multistep_benchmark import RetroBridgeExpander
from exp4_route_replay import (
    get_reactant_nodes,
    iter_route_steps,
    load_json,
    load_stock,
    route_compatible,
    route_depth,
    route_step_count,
    unwrap_route_tree,
)
from exp4_v2_common import (
    CandidatePoolOracle,
    action_soft_metrics,
    best_action_soft_metrics,
    parse_int_csv,
    ranking_mode_label,
)
from src.utils import disable_rdkit_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 4 v2: route-step diagnostics with coverage/ranking/prefix metrics."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--routes-file", required=True)
    parser.add_argument("--stock-file", required=True)
    parser.add_argument("--output-step-csv", required=True)
    parser.add_argument("--output-route-csv", required=True)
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
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--sample-batch-size", type=int, default=8)
    parser.add_argument("--rerank-lambda", type=float, default=0.15)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--max-reactants-per-step", type=int, default=5)
    parser.add_argument("--cache-path", default="")
    parser.add_argument("--skip-existing-cache", action="store_true")
    parser.add_argument("--search-mode", choices=["frequency", "pseudo_node"], default="frequency")
    parser.add_argument("--unirxn-config-path", default=str(REPO_ROOT / "Uni-RXN-official-master" / "config"))
    parser.add_argument("--unirxn-checkpoint", default=str(REPO_ROOT / "Uni-RXN-official-master" / "uni_rxn_base.ckpt"))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-routes", type=int, default=100)
    parser.add_argument("--max-route-depth", type=int, default=4)
    parser.add_argument("--sample-budgets", default="50,100,200")
    parser.add_argument("--ranking-modes", default="frequency")
    parser.add_argument("--top-k-list", default="1,5,10")
    parser.add_argument("--prefix-depths", default="1,2,3")
    return parser.parse_args()


def depthwise_summary(
        step_df: pd.DataFrame,
        sample_budgets: List[int],
        ranking_modes: List[str],
        ks: List[int],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if step_df.empty:
        return result
    for depth, group in step_df.groupby("depth"):
        depth_key = str(int(depth))
        depth_stats: Dict[str, Any] = {"n_steps": int(len(group))}
        for budget in sample_budgets:
            prefix = f"b{budget}"
            depth_stats[f"{prefix}_valid_rate"] = float(group[f"{prefix}_valid_rate"].mean())
            depth_stats[f"{prefix}_coverage"] = float(group[f"{prefix}_coverage"].mean())
            for mode in ranking_modes:
                mode_label = ranking_mode_label(mode)
                rank_col = f"{prefix}_{mode_label}_reference_rank"
                covered_col = f"{prefix}_coverage"
                if (group[rank_col] > 0).any():
                    covered = group[group[rank_col] > 0]
                    depth_stats[f"{prefix}_{mode_label}_mrr_cond"] = float((1.0 / covered[rank_col]).mean())
                else:
                    depth_stats[f"{prefix}_{mode_label}_mrr_cond"] = 0.0
                for k in ks:
                    hit_col = f"{prefix}_{mode_label}_hit_at_{k}"
                    cond_col = f"{prefix}_{mode_label}_cond_hit_at_{k}"
                    depth_stats[hit_col] = float(group[hit_col].mean())
                    covered_mask = group[covered_col] > 0
                    if covered_mask.any():
                        depth_stats[cond_col] = float(group.loc[covered_mask, cond_col].mean())
                    else:
                        depth_stats[cond_col] = 0.0
        result[depth_key] = depth_stats
    return result


def main() -> None:
    disable_rdkit_logging()
    args = parse_args()

    ranking_modes = [part.strip() for part in args.ranking_modes.split(",") if part.strip()]
    if not ranking_modes:
        raise ValueError("ranking-modes must be non-empty.")
    if any(mode in {"pseudo_node", "fused"} for mode in ranking_modes):
        args.search_mode = "pseudo_node"
    sample_budgets = parse_int_csv(args.sample_budgets)
    ks = parse_int_csv(args.top_k_list)
    prefix_depths = parse_int_csv(args.prefix_depths)

    expander = RetroBridgeExpander(args)
    oracle = CandidatePoolOracle(
        expander=expander,
        sample_budgets=sample_budgets,
        rerank_lambda=args.rerank_lambda,
        max_reactants_per_step=args.max_reactants_per_step,
    )
    stock = load_stock(args.stock_file)

    raw_routes = load_json(args.routes_file)
    if isinstance(raw_routes, dict) and "routes" in raw_routes:
        raw_routes = raw_routes["routes"]
    if not isinstance(raw_routes, list):
        raise ValueError("Expected routes-file to decode into a list of route trees.")

    candidate_routes: List[tuple[int, Dict[str, Any]]] = []
    for global_index, raw_route in enumerate(raw_routes):
        tree = unwrap_route_tree(raw_route)
        if route_compatible(tree, expander, args.max_route_depth):
            candidate_routes.append((global_index, tree))

    start = max(int(args.start_index), 0)
    selected = candidate_routes[start:start + int(args.max_routes)]

    step_rows: List[Dict[str, Any]] = []
    route_rows: List[Dict[str, Any]] = []

    for local_route_index, (global_route_index, route_tree) in enumerate(selected):
        steps = list(iter_route_steps(route_tree, route_index=global_route_index))
        route_row: Dict[str, Any] = {
            "route_index": int(global_route_index),
            "selected_index": int(local_route_index),
            "target": str(route_tree["smiles"]),
            "route_depth": int(route_depth(route_tree)),
            "route_step_count": int(route_step_count(route_tree)),
        }

        route_step_df_rows: List[Dict[str, Any]] = []
        for step_idx, step in enumerate(steps):
            product = step["product"]
            reference_pred = step["reference_pred"]
            pool = oracle.get_pool(product)
            product_atoms = expander.atom_count(product)
            step_row: Dict[str, Any] = {
                "route_index": int(global_route_index),
                "selected_index": int(local_route_index),
                "step_index": int(step_idx),
                "path": step["path"],
                "depth": int(step["depth"]),
                "product": product,
                "reference_pred": reference_pred,
                "n_reference_reactants": int(step["n_reference_reactants"]),
                "product_atom_count": int(product_atoms),
                "route_root": str(route_tree["smiles"]),
                "max_sample_budget": int(max(sample_budgets)),
                "pool_n_attempted": int(len(pool.raw_records)),
            }

            for budget in sample_budgets:
                budget_prefix = f"b{budget}"
                diagnostics = oracle.diagnostics_at_budget(product, budget)
                actions_frequency = oracle.actions_at_budget(product, budget, "frequency")
                action_preds = {action["pred"] for action in actions_frequency}
                step_row[f"{budget_prefix}_n_attempted"] = int(diagnostics["n_attempted"])
                step_row[f"{budget_prefix}_n_valid"] = int(diagnostics["n_valid"])
                step_row[f"{budget_prefix}_n_invalid"] = int(diagnostics["n_invalid"])
                step_row[f"{budget_prefix}_n_unique_valid"] = int(diagnostics["n_unique_valid"])
                step_row[f"{budget_prefix}_valid_rate"] = float(diagnostics["valid_rate"])
                step_row[f"{budget_prefix}_coverage"] = int(reference_pred in action_preds)
                step_row[f"{budget_prefix}_failure_reason_counts"] = json.dumps(
                    diagnostics["failure_reason_counts"],
                    ensure_ascii=False,
                    sort_keys=True,
                )

                for mode in ranking_modes:
                    mode_label = ranking_mode_label(mode)
                    actions = oracle.actions_at_budget(product, budget, mode)
                    rank = oracle.reference_rank(product, budget, mode, reference_pred)
                    top1_pred = actions[0]["pred"] if actions else ""
                    top1_metrics = (
                        action_soft_metrics(product, top1_pred, reference_pred, stock, expander)
                        if top1_pred else None
                    )
                    best_metrics = best_action_soft_metrics(
                        product_smiles=product,
                        actions=actions,
                        reference_pred=reference_pred,
                        stock=stock,
                        expander=expander,
                    )
                    step_row[f"{budget_prefix}_{mode_label}_n_ranked_actions"] = int(len(actions))
                    step_row[f"{budget_prefix}_{mode_label}_reference_rank"] = int(rank)
                    step_row[f"{budget_prefix}_{mode_label}_hit_at_1"] = int(rank > 0 and rank <= 1)
                    step_row[f"{budget_prefix}_{mode_label}_cond_hit_at_1"] = int(rank > 0 and rank <= 1)
                    step_row[f"{budget_prefix}_{mode_label}_mrr"] = float(1.0 / rank) if rank > 0 else 0.0
                    step_row[f"{budget_prefix}_{mode_label}_top1_pred"] = top1_pred
                    if top1_metrics is not None:
                        step_row[f"{budget_prefix}_{mode_label}_top1_stock_fraction"] = float(top1_metrics["stock_fraction"])
                        step_row[f"{budget_prefix}_{mode_label}_top1_size_drop"] = int(top1_metrics["size_drop"])
                        step_row[f"{budget_prefix}_{mode_label}_top1_size_drop_frac"] = float(top1_metrics["size_drop_frac"])
                        step_row[f"{budget_prefix}_{mode_label}_top1_no_progress"] = int(top1_metrics["no_progress"])
                        step_row[f"{budget_prefix}_{mode_label}_top1_reference_jaccard"] = float(top1_metrics["reference_jaccard"])
                        step_row[f"{budget_prefix}_{mode_label}_top1_reference_overlap"] = float(top1_metrics["reference_overlap"])
                    else:
                        step_row[f"{budget_prefix}_{mode_label}_top1_stock_fraction"] = 0.0
                        step_row[f"{budget_prefix}_{mode_label}_top1_size_drop"] = -1
                        step_row[f"{budget_prefix}_{mode_label}_top1_size_drop_frac"] = -1.0
                        step_row[f"{budget_prefix}_{mode_label}_top1_no_progress"] = 1
                        step_row[f"{budget_prefix}_{mode_label}_top1_reference_jaccard"] = 0.0
                        step_row[f"{budget_prefix}_{mode_label}_top1_reference_overlap"] = 0.0
                    step_row[f"{budget_prefix}_{mode_label}_best_stock_fraction"] = float(best_metrics["best_stock_fraction"])
                    step_row[f"{budget_prefix}_{mode_label}_best_size_drop"] = int(best_metrics["best_size_drop"])
                    step_row[f"{budget_prefix}_{mode_label}_best_size_drop_frac"] = float(best_metrics["best_size_drop_frac"])
                    step_row[f"{budget_prefix}_{mode_label}_best_no_progress"] = int(best_metrics["best_no_progress"])
                    step_row[f"{budget_prefix}_{mode_label}_best_reference_jaccard"] = float(best_metrics["best_reference_jaccard"])
                    step_row[f"{budget_prefix}_{mode_label}_best_reference_overlap"] = float(best_metrics["best_reference_overlap"])

                    for k in ks:
                        hit = int(rank > 0 and rank <= k)
                        step_row[f"{budget_prefix}_{mode_label}_hit_at_{k}"] = hit
                        step_row[f"{budget_prefix}_{mode_label}_cond_hit_at_{k}"] = hit

            route_step_df_rows.append(step_row)
            step_rows.append(step_row)

        route_step_df = pd.DataFrame(route_step_df_rows)
        for budget in sample_budgets:
            budget_prefix = f"b{budget}"
            route_row[f"{budget_prefix}_mean_valid_rate"] = float(route_step_df[f"{budget_prefix}_valid_rate"].mean()) if not route_step_df.empty else 0.0
            route_row[f"{budget_prefix}_mean_coverage"] = float(route_step_df[f"{budget_prefix}_coverage"].mean()) if not route_step_df.empty else 0.0

            for mode in ranking_modes:
                mode_label = ranking_mode_label(mode)
                rank_col = f"{budget_prefix}_{mode_label}_reference_rank"
                if not route_step_df.empty:
                    ranks = route_step_df[rank_col].tolist()
                else:
                    ranks = []
                for k in ks:
                    route_row[f"{budget_prefix}_{mode_label}_all_steps_hit_at_{k}"] = int(bool(ranks) and all(rank > 0 and rank <= k for rank in ranks))
                matched_depth = 0
                for depth_limit in range(1, int(args.max_route_depth) + 2):
                    subset = route_step_df[route_step_df["depth"] < depth_limit]
                    if subset.empty:
                        matched_depth = depth_limit
                        continue
                    if (subset[rank_col] > 0).all():
                        matched_depth = depth_limit
                    else:
                        break
                route_row[f"{budget_prefix}_{mode_label}_matched_prefix_depth"] = int(matched_depth - 1 if matched_depth > 0 else 0)
                for depth_limit in prefix_depths:
                    subset = route_step_df[route_step_df["depth"] < depth_limit]
                    prefix_success = int((not subset.empty) and (subset[rank_col] > 0).all())
                    route_row[f"{budget_prefix}_{mode_label}_prefix_success_depth_{depth_limit}"] = prefix_success

        route_rows.append(route_row)

    step_df = pd.DataFrame(step_rows)
    route_df = pd.DataFrame(route_rows)

    summary: Dict[str, Any] = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "routes_file": str(Path(args.routes_file).resolve()),
        "stock_file": str(Path(args.stock_file).resolve()),
        "search_mode_for_sampling": args.search_mode,
        "ranking_modes": [ranking_mode_label(mode) for mode in ranking_modes],
        "sample_budgets": sample_budgets,
        "top_k_list": ks,
        "prefix_depths": prefix_depths,
        "n_routes_total": int(len(raw_routes)),
        "n_routes_compatible": int(len(candidate_routes)),
        "n_routes_evaluated": int(len(route_df)),
        "n_steps_evaluated": int(len(step_df)),
        "n_unique_products_sampled": int(len(oracle.pool_cache)),
        "depthwise": depthwise_summary(step_df, sample_budgets, ranking_modes, ks),
    }

    for budget in sample_budgets:
        budget_prefix = f"b{budget}"
        budget_summary: Dict[str, Any] = {
            "mean_valid_rate": float(step_df[f"{budget_prefix}_valid_rate"].mean()) if not step_df.empty else 0.0,
            "mean_unique_valid": float(step_df[f"{budget_prefix}_n_unique_valid"].mean()) if not step_df.empty else 0.0,
            "coverage": float(step_df[f"{budget_prefix}_coverage"].mean()) if not step_df.empty else 0.0,
        }
        covered_mask = step_df[f"{budget_prefix}_coverage"] > 0 if not step_df.empty else pd.Series(dtype=bool)
        for mode in ranking_modes:
            mode_label = ranking_mode_label(mode)
            rank_col = f"{budget_prefix}_{mode_label}_reference_rank"
            positive_mask = step_df[rank_col] > 0 if not step_df.empty else pd.Series(dtype=bool)
            budget_summary[f"{mode_label}_mrr_cond"] = float((1.0 / step_df.loc[positive_mask, rank_col]).mean()) if positive_mask.any() else 0.0
            budget_summary[f"{mode_label}_top1_stock_fraction"] = float(step_df[f"{budget_prefix}_{mode_label}_top1_stock_fraction"].mean()) if not step_df.empty else 0.0
            budget_summary[f"{mode_label}_top1_size_drop"] = float(step_df[f"{budget_prefix}_{mode_label}_top1_size_drop"].mean()) if not step_df.empty else 0.0
            budget_summary[f"{mode_label}_top1_no_progress_rate"] = float(step_df[f"{budget_prefix}_{mode_label}_top1_no_progress"].mean()) if not step_df.empty else 0.0
            budget_summary[f"{mode_label}_top1_reference_jaccard"] = float(step_df[f"{budget_prefix}_{mode_label}_top1_reference_jaccard"].mean()) if not step_df.empty else 0.0
            budget_summary[f"{mode_label}_best_reference_jaccard"] = float(step_df[f"{budget_prefix}_{mode_label}_best_reference_jaccard"].mean()) if not step_df.empty else 0.0
            for k in ks:
                hit_col = f"{budget_prefix}_{mode_label}_hit_at_{k}"
                cond_col = f"{budget_prefix}_{mode_label}_cond_hit_at_{k}"
                budget_summary[f"{mode_label}_step_recall_at_{k}"] = float(step_df[hit_col].mean()) if not step_df.empty else 0.0
                budget_summary[f"{mode_label}_step_recall_at_{k}_given_covered"] = (
                    float(step_df.loc[covered_mask, cond_col].mean()) if covered_mask.any() else 0.0
                )
                route_hit_col = f"{budget_prefix}_{mode_label}_all_steps_hit_at_{k}"
                budget_summary[f"{mode_label}_route_replay_success_at_{k}"] = float(route_df[route_hit_col].mean()) if not route_df.empty else 0.0
            for depth_limit in prefix_depths:
                route_col = f"{budget_prefix}_{mode_label}_prefix_success_depth_{depth_limit}"
                budget_summary[route_col] = float(route_df[route_col].mean()) if not route_df.empty else 0.0
            budget_summary[f"{mode_label}_matched_prefix_depth_mean"] = float(route_df[f"{budget_prefix}_{mode_label}_matched_prefix_depth"].mean()) if not route_df.empty else 0.0
        summary[budget_prefix] = budget_summary

    output_step_csv = Path(args.output_step_csv)
    output_step_csv.parent.mkdir(parents=True, exist_ok=True)
    step_df.to_csv(output_step_csv, index=False)

    output_route_csv = Path(args.output_route_csv)
    output_route_csv.parent.mkdir(parents=True, exist_ok=True)
    route_df.to_csv(output_route_csv, index=False)

    output_summary = Path(args.output_summary)
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
