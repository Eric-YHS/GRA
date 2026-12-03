#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp4_multistep_benchmark import (
    RetroBridgeExpander,
    canonicalize_smiles,
    score_valid_records,
    split_reactant_set,
)
from src.utils import disable_rdkit_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 4 primary evaluation: PaRoutes n1 route replay / oracle rollout."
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
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--sample-batch-size", type=int, default=8)
    parser.add_argument("--top-m", type=int, default=10)
    parser.add_argument("--rerank-lambda", type=float, default=0.15)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--max-reactants-per-step", type=int, default=5)
    parser.add_argument("--cache-path", default="")
    parser.add_argument("--skip-existing-cache", action="store_true")
    parser.add_argument("--search-mode", choices=["frequency", "pseudo_node"], default="frequency")
    parser.add_argument("--secondary-search-mode", choices=["frequency", "pseudo_node"], default="")
    parser.add_argument("--unirxn-config-path", default=str(REPO_ROOT / "Uni-RXN-official-master" / "config"))
    parser.add_argument("--unirxn-checkpoint", default=str(REPO_ROOT / "Uni-RXN-official-master" / "uni_rxn_base.ckpt"))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-routes", type=int, default=200)
    parser.add_argument("--max-route-depth", type=int, default=4)
    parser.add_argument("--top-k-list", default="1,5,10")
    return parser.parse_args()


def parse_top_k_list(value: str, top_m: int) -> List[int]:
    ks = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    if not ks:
        ks = [1, 5, 10]
    if max(ks) > top_m:
        raise ValueError(f"top-k list {ks} exceeds top_m={top_m}. Increase --top-m first.")
    return ks


def load_json(path: str) -> Any:
    file_path = Path(path)
    if file_path.suffix == ".gz":
        with gzip.open(file_path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(file_path.read_text(encoding="utf-8"))


def load_stock(path: str) -> set[str]:
    stock: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        smi = canonicalize_smiles(line.strip())
        if smi != "INVALID_SMILES":
            stock.add(smi)
    return stock


def unwrap_route_tree(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        if "smiles" in obj:
            return obj
        for key in ("route", "tree", "route_tree"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    raise ValueError("Could not locate a route tree with a root smiles field.")


def get_reaction_node(mol_node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    children = mol_node.get("children") or []
    if not isinstance(children, list) or not children:
        return None
    for child in children:
        if isinstance(child, dict) and child.get("type") == "reaction":
            return child
    if all(isinstance(child, dict) and "smiles" in child for child in children):
        return {"type": "reaction", "children": children}
    return None


def get_reactant_nodes(mol_node: Dict[str, Any]) -> List[Dict[str, Any]]:
    reaction_node = get_reaction_node(mol_node)
    if reaction_node is None:
        return []
    children = reaction_node.get("children") or []
    return [child for child in children if isinstance(child, dict) and "smiles" in child]


def route_depth(mol_node: Dict[str, Any]) -> int:
    reactant_nodes = get_reactant_nodes(mol_node)
    if not reactant_nodes:
        return 0
    return 1 + max(route_depth(child) for child in reactant_nodes)


def route_step_count(mol_node: Dict[str, Any]) -> int:
    reactant_nodes = get_reactant_nodes(mol_node)
    if not reactant_nodes:
        return 0
    return 1 + sum(route_step_count(child) for child in reactant_nodes)


def canonicalize_reactant_children(reactant_nodes: List[Dict[str, Any]]) -> str:
    reactants = []
    for child in reactant_nodes:
        smi = canonicalize_smiles(str(child["smiles"]))
        if smi == "INVALID_SMILES":
            return "INVALID_SMILES"
        reactants.append(smi)
    if not reactants:
        return "INVALID_SMILES"
    return ".".join(sorted(reactants))


def route_compatible(mol_node: Dict[str, Any], expander: RetroBridgeExpander, max_depth: int) -> bool:
    if route_depth(mol_node) > max_depth:
        return False

    stack = [mol_node]
    while stack:
        node = stack.pop()
        product = canonicalize_smiles(str(node["smiles"]))
        if product == "INVALID_SMILES":
            return False
        try:
            expander.graph_builder.build(product, idx=0)
        except Exception:
            return False

        reactant_nodes = get_reactant_nodes(node)
        if reactant_nodes:
            if canonicalize_reactant_children(reactant_nodes) == "INVALID_SMILES":
                return False
            stack.extend(reactant_nodes)
    return True


def iter_route_steps(
    mol_node: Dict[str, Any],
    route_index: int,
    depth: int = 0,
    prefix: str = "0",
) -> Iterable[Dict[str, Any]]:
    reactant_nodes = get_reactant_nodes(mol_node)
    if not reactant_nodes:
        return

    product = canonicalize_smiles(str(mol_node["smiles"]))
    reference = canonicalize_reactant_children(reactant_nodes)
    yield {
        "route_index": route_index,
        "depth": depth,
        "path": prefix,
        "product": product,
        "reference_pred": reference,
        "n_reference_reactants": len(reactant_nodes),
    }

    for child_idx, child in enumerate(reactant_nodes):
        yield from iter_route_steps(
            child,
            route_index=route_index,
            depth=depth + 1,
            prefix=f"{prefix}.{child_idx}",
        )


def hit_at(rank: Optional[int], k: int) -> int:
    return int(rank is not None and rank <= k)


def find_rank(actions: List[Dict[str, Any]], target_pred: str) -> Optional[int]:
    for idx, action in enumerate(actions, start=1):
        if action["pred"] == target_pred:
            return idx
    return None


def stock_fraction(pred: str, stock: set[str]) -> float:
    reactants = split_reactant_set(pred)
    if not reactants:
        return 0.0
    return float(sum(1 for reactant in reactants if reactant in stock) / len(reactants))


def unresolved_max_atoms(pred: str, stock: set[str], expander: RetroBridgeExpander) -> int:
    reactants = split_reactant_set(pred)
    unresolved = [expander.atom_count(reactant) for reactant in reactants if reactant not in stock]
    if not unresolved:
        return 0
    return max(unresolved)


def summarize_depthwise(step_df: pd.DataFrame, ks: List[int], secondary_label: str = "") -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if step_df.empty:
        return result
    for depth, group in step_df.groupby("depth"):
        depth_key = str(int(depth))
        result[depth_key] = {
            "n_steps": int(len(group)),
            "node_valid_expansion_rate": float((group["n_valid"] > 0).mean()),
        }
        for k in ks:
            result[depth_key][f"step_recall_at_{k}"] = float(group[f"hit_at_{k}"].mean())
            if secondary_label and f"{secondary_label}_hit_at_{k}" in group:
                result[depth_key][f"{secondary_label}_step_recall_at_{k}"] = float(
                    group[f"{secondary_label}_hit_at_{k}"].mean()
                )
    return result


def build_secondary_actions(
    diagnostics: Dict[str, Any],
    product: str,
    secondary_search_mode: str,
    rerank_lambda: float,
    top_m: int,
    max_reactants_per_step: int,
) -> List[Dict[str, Any]]:
    if not secondary_search_mode:
        return []
    valid_records = [
        record for record in diagnostics.get("raw_records", [])
        if isinstance(record, dict) and record.get("status") == "ok"
    ]
    if not valid_records:
        return []
    return score_valid_records(
        product_smiles=product,
        valid_records=valid_records,
        search_mode=secondary_search_mode,
        rerank_lambda=rerank_lambda,
        top_m=top_m,
        max_reactants_per_step=max_reactants_per_step,
    )


def main() -> None:
    disable_rdkit_logging()
    args = parse_args()
    ks = parse_top_k_list(args.top_k_list, args.top_m)

    expander = RetroBridgeExpander(args)
    stock = load_stock(args.stock_file)
    raw_routes = load_json(args.routes_file)
    if isinstance(raw_routes, dict) and "routes" in raw_routes:
        raw_routes = raw_routes["routes"]
    if not isinstance(raw_routes, list):
        raise ValueError("Expected routes-file to decode into a list of route trees.")

    candidate_routes: List[Tuple[int, Dict[str, Any]]] = []
    for global_index, raw_route in enumerate(raw_routes):
        tree = unwrap_route_tree(raw_route)
        if route_compatible(tree, expander, args.max_route_depth):
            candidate_routes.append((global_index, tree))

    start = max(int(args.start_index), 0)
    selected = candidate_routes[start:start + int(args.max_routes)]

    step_rows: List[Dict[str, Any]] = []
    route_rows: List[Dict[str, Any]] = []
    route_failure_reasons: Counter[str] = Counter()
    step_failure_reasons: Counter[str] = Counter()
    secondary_label = args.secondary_search_mode.strip()

    for local_route_index, (global_route_index, route_tree) in enumerate(selected):
        steps = list(iter_route_steps(route_tree, route_index=global_route_index))
        target = canonicalize_smiles(str(route_tree["smiles"]))
        route_row: Dict[str, Any] = {
            "route_index": int(global_route_index),
            "selected_index": int(local_route_index),
            "target": target,
            "route_depth": int(route_depth(route_tree)),
            "route_step_count": int(route_step_count(route_tree)),
        }

        per_k_success = {k: True for k in ks}
        secondary_per_k_success = {k: True for k in ks} if secondary_label else {}

        for step_idx, step in enumerate(steps):
            actions = expander.expand(step["product"])
            diagnostics = expander.get_diagnostics(step["product"])
            reference_rank = find_rank(actions, step["reference_pred"])
            secondary_actions = build_secondary_actions(
                diagnostics=diagnostics,
                product=step["product"],
                secondary_search_mode=secondary_label,
                rerank_lambda=args.rerank_lambda,
                top_m=args.top_m,
                max_reactants_per_step=args.max_reactants_per_step,
            ) if secondary_label else []
            secondary_rank = find_rank(secondary_actions, step["reference_pred"]) if secondary_label else None

            top1_pred = actions[0]["pred"] if actions else ""
            top1_stock_frac = stock_fraction(top1_pred, stock) if top1_pred else 0.0
            top1_unresolved_atoms = unresolved_max_atoms(top1_pred, stock, expander) if top1_pred else -1
            product_atoms = expander.atom_count(step["product"])

            best_stock_frac = max((stock_fraction(action["pred"], stock) for action in actions), default=0.0)
            best_unresolved_atoms = min(
                (unresolved_max_atoms(action["pred"], stock, expander) for action in actions),
                default=-1,
            )

            step_row: Dict[str, Any] = {
                "route_index": int(global_route_index),
                "selected_index": int(local_route_index),
                "step_index": int(step_idx),
                "path": step["path"],
                "depth": int(step["depth"]),
                "product": step["product"],
                "reference_pred": step["reference_pred"],
                "n_reference_reactants": int(step["n_reference_reactants"]),
                "product_atom_count": int(product_atoms),
                "n_attempted": int(diagnostics.get("n_attempted", 0)),
                "n_valid": int(diagnostics.get("n_valid", 0)),
                "n_invalid": int(diagnostics.get("n_invalid", 0)),
                "n_unique_valid": int(diagnostics.get("n_unique_valid", 0)),
                "valid_rate": float(diagnostics.get("valid_rate", 0.0)),
                "n_ranked_actions": int(len(actions)),
                "reference_rank": int(reference_rank) if reference_rank is not None else -1,
                "top1_pred": top1_pred,
                "top1_stock_fraction": float(top1_stock_frac),
                "best_stock_fraction": float(best_stock_frac),
                "top1_size_drop": int(product_atoms - top1_unresolved_atoms) if top1_unresolved_atoms >= 0 else -1,
                "best_size_drop": int(product_atoms - best_unresolved_atoms) if best_unresolved_atoms >= 0 else -1,
                "failure_reason_counts": json.dumps(
                    diagnostics.get("failure_reason_counts", {}), ensure_ascii=False, sort_keys=True
                ),
            }

            step_failure_reasons.update(diagnostics.get("failure_reason_counts", {}))

            for k in ks:
                hit = hit_at(reference_rank, k)
                step_row[f"hit_at_{k}"] = hit
                per_k_success[k] = per_k_success[k] and bool(hit)
                if secondary_label:
                    secondary_hit = hit_at(secondary_rank, k)
                    step_row[f"{secondary_label}_hit_at_{k}"] = secondary_hit
                    secondary_per_k_success[k] = secondary_per_k_success[k] and bool(secondary_hit)

            if secondary_label:
                step_row[f"{secondary_label}_reference_rank"] = int(secondary_rank) if secondary_rank is not None else -1
                step_row[f"{secondary_label}_n_ranked_actions"] = int(len(secondary_actions))
                step_row[f"{secondary_label}_top1_pred"] = secondary_actions[0]["pred"] if secondary_actions else ""

            step_rows.append(step_row)

        if not steps:
            for k in ks:
                per_k_success[k] = True
                if secondary_label:
                    secondary_per_k_success[k] = True

        route_row["node_valid_expansion_rate"] = float(
            pd.Series([row["n_valid"] > 0 for row in step_rows if row["route_index"] == global_route_index]).mean()
        ) if steps else 1.0
        route_row["mean_valid_rate"] = float(
            pd.Series([row["valid_rate"] for row in step_rows if row["route_index"] == global_route_index]).mean()
        ) if steps else 1.0

        for k in ks:
            route_row[f"route_hit_at_{k}"] = int(per_k_success[k])
            if secondary_label:
                route_row[f"{secondary_label}_route_hit_at_{k}"] = int(secondary_per_k_success[k])
        if steps and not per_k_success[max(ks)]:
            route_failure_reasons["reference_not_in_topk"] += 1
        if secondary_label and steps and not secondary_per_k_success[max(ks)]:
            route_failure_reasons[f"{secondary_label}_reference_not_in_topk"] += 1

        route_rows.append(route_row)

    step_df = pd.DataFrame(step_rows)
    route_df = pd.DataFrame(route_rows)

    summary: Dict[str, Any] = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "routes_file": str(Path(args.routes_file).resolve()),
        "stock_file": str(Path(args.stock_file).resolve()),
        "search_mode": args.search_mode,
        "secondary_search_mode": secondary_label,
        "n_samples": int(args.n_samples),
        "top_m": int(args.top_m),
        "max_route_depth": int(args.max_route_depth),
        "n_routes_total": int(len(raw_routes)),
        "n_routes_compatible": int(len(candidate_routes)),
        "n_routes_evaluated": int(len(route_df)),
        "n_steps_evaluated": int(len(step_df)),
        "n_unique_products_expanded": int(len(expander.cache)),
        "failure_reason_counts": dict(step_failure_reasons),
        "route_failure_reason_counts": dict(route_failure_reasons),
        "depthwise": summarize_depthwise(step_df, ks, secondary_label=secondary_label),
    }

    if not step_df.empty:
        summary["node_valid_expansion_rate"] = float((step_df["n_valid"] > 0).mean())
        summary["mean_valid_rate"] = float(step_df["valid_rate"].mean())
        summary["mean_unique_valid"] = float(step_df["n_unique_valid"].mean())
        summary["mean_ranked_actions"] = float(step_df["n_ranked_actions"].mean())
        for k in ks:
            summary[f"step_recall_at_{k}"] = float(step_df[f"hit_at_{k}"].mean())
            if secondary_label and f"{secondary_label}_hit_at_{k}" in step_df:
                summary[f"{secondary_label}_step_recall_at_{k}"] = float(step_df[f"{secondary_label}_hit_at_{k}"].mean())
    else:
        summary["node_valid_expansion_rate"] = 0.0
        summary["mean_valid_rate"] = 0.0
        summary["mean_unique_valid"] = 0.0
        summary["mean_ranked_actions"] = 0.0
        for k in ks:
            summary[f"step_recall_at_{k}"] = 0.0
            if secondary_label:
                summary[f"{secondary_label}_step_recall_at_{k}"] = 0.0

    if not route_df.empty:
        for k in ks:
            summary[f"route_replay_success_at_{k}"] = float(route_df[f"route_hit_at_{k}"].mean())
            if secondary_label and f"{secondary_label}_route_hit_at_{k}" in route_df:
                summary[f"{secondary_label}_route_replay_success_at_{k}"] = float(
                    route_df[f"{secondary_label}_route_hit_at_{k}"].mean()
                )
    else:
        for k in ks:
            summary[f"route_replay_success_at_{k}"] = 0.0
            if secondary_label:
                summary[f"{secondary_label}_route_replay_success_at_{k}"] = 0.0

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
