#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import gzip
import json
import sys
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp4_multistep_benchmark import canonicalize_smiles
from exp4_route_replay import load_json, load_stock, route_compatible, unwrap_route_tree
from exp4_v2_common import (
    CandidatePoolOracle,
    action_soft_metrics,
    parse_int_csv,
    ranking_mode_label,
)
from exp4_multistep_benchmark import RetroBridgeExpander
from src.utils import disable_rdkit_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 4 v2: budgeted open-search pilot with planner-aware action scoring."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--routes-file", required=True)
    parser.add_argument("--stock-file", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-stats", required=True)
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
    parser.add_argument("--ranking-mode", default="frequency")
    parser.add_argument("--unirxn-config-path", default=str(REPO_ROOT / "Uni-RXN-official-master" / "config"))
    parser.add_argument("--unirxn-checkpoint", default=str(REPO_ROOT / "Uni-RXN-official-master" / "uni_rxn_base.ckpt"))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-targets", type=int, default=50)
    parser.add_argument("--max-route-depth", type=int, default=4)
    parser.add_argument("--sample-budgets", default="20,50,100,200")
    parser.add_argument("--top-m", type=int, default=10)
    parser.add_argument("--min-unique-actions", type=int, default=2)
    parser.add_argument("--widen-top-consider", type=int, default=3)
    parser.add_argument("--budget-calls", default="100,300")
    parser.add_argument("--max-expansions", type=int, default=300)
    parser.add_argument("--max-routes", type=int, default=5)
    parser.add_argument("--max-frontier", type=int, default=1000)
    parser.add_argument("--prior-weight", type=float, default=1.0)
    parser.add_argument("--stock-weight", type=float, default=0.5)
    parser.add_argument("--size-weight", type=float, default=0.5)
    parser.add_argument("--loop-penalty", type=float, default=1.0)
    parser.add_argument("--no-progress-penalty", type=float, default=0.75)
    return parser.parse_args()


@dataclass(order=True)
class QueueItem:
    priority: float
    tie_breaker: int
    state: "SearchState" = field(compare=False)


@dataclass
class SearchState:
    molecules: Dict[int, Dict[str, Any]]
    reactions: Dict[int, Tuple[int, ...]]
    unresolved: Tuple[int, ...]
    score: float
    next_id: int

    def clone(self) -> "SearchState":
        return SearchState(
            molecules=copy.deepcopy(self.molecules),
            reactions=copy.deepcopy(self.reactions),
            unresolved=tuple(self.unresolved),
            score=float(self.score),
            next_id=int(self.next_id),
        )


def unresolved_signature(state: SearchState) -> Tuple[str, ...]:
    return tuple(sorted(state.molecules[mol_id]["smiles"] for mol_id in state.unresolved))


def choose_leaf_to_expand(state: SearchState, expander: RetroBridgeExpander) -> int:
    return max(
        state.unresolved,
        key=lambda mol_id: (
            expander.atom_count(state.molecules[mol_id]["smiles"]),
            -state.molecules[mol_id]["depth"],
            -mol_id,
        ),
    )


def ancestor_smiles(state: SearchState, mol_id: int) -> set[str]:
    result = set()
    cursor: Optional[int] = mol_id
    while cursor is not None:
        result.add(state.molecules[cursor]["smiles"])
        cursor = state.molecules[cursor]["parent"]
    return result


def state_to_route_tree(state: SearchState, root_id: int = 0) -> Dict[str, Any]:
    def recurse(mol_id: int) -> Dict[str, Any]:
        mol = state.molecules[mol_id]
        node = {
            "type": "mol",
            "smiles": mol["smiles"],
            "in_stock": bool(mol["in_stock"]),
        }
        if mol_id in state.reactions:
            node["children"] = [
                {
                    "type": "reaction",
                    "children": [recurse(child_id) for child_id in state.reactions[mol_id]],
                }
            ]
        return node

    return recurse(root_id)


def should_widen(
        product_smiles: str,
        actions: List[Dict[str, Any]],
        stock: set[str],
        expander: RetroBridgeExpander,
        min_unique_actions: int,
        top_consider: int,
) -> bool:
    if len(actions) < min_unique_actions:
        return True
    if not actions:
        return True
    product_atoms = expander.atom_count(product_smiles)
    top_actions = actions[:max(1, int(top_consider))]
    all_bad = True
    for action in top_actions:
        metrics = action_soft_metrics(product_smiles, action["pred"], action["pred"], stock, expander)
        has_progress = metrics["stock_fraction"] > 0 or metrics["size_drop"] > 0
        if has_progress:
            all_bad = False
            break
    return all_bad and any(expander.atom_count(product_smiles) == product_atoms for _ in [0])


def normalized_state_heuristic(state: SearchState, expander: RetroBridgeExpander) -> float:
    if not state.unresolved:
        return 0.0
    unresolved_atoms = [expander.atom_count(state.molecules[mol_id]["smiles"]) for mol_id in state.unresolved]
    unresolved_atoms = [value for value in unresolved_atoms if value > 0]
    if not unresolved_atoms:
        return float(len(state.unresolved))
    return float(len(state.unresolved) + (sum(unresolved_atoms) / max(len(unresolved_atoms), 1)) / 100.0)


def select_actions_for_expansion(
        product_smiles: str,
        oracle: CandidatePoolOracle,
        ranking_mode: str,
        sample_budgets: List[int],
        stock: set[str],
        expander: RetroBridgeExpander,
        top_m: int,
        min_unique_actions: int,
        top_consider: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    final_actions: List[Dict[str, Any]] = []
    chosen_budget = sample_budgets[-1]
    budget_diagnostics: Dict[str, Any] = {}

    for budget in sample_budgets:
        actions = oracle.actions_at_budget(product_smiles, budget, ranking_mode)[:top_m]
        diagnostics = oracle.diagnostics_at_budget(product_smiles, budget)
        chosen_budget = budget
        final_actions = actions
        budget_diagnostics = diagnostics
        if not should_widen(
            product_smiles=product_smiles,
            actions=actions,
            stock=stock,
            expander=expander,
            min_unique_actions=min_unique_actions,
            top_consider=top_consider,
        ):
            break

    return final_actions, {
        "chosen_budget": int(chosen_budget),
        "n_attempted": int(budget_diagnostics.get("n_attempted", 0)),
        "n_valid": int(budget_diagnostics.get("n_valid", 0)),
        "n_unique_valid": int(budget_diagnostics.get("n_unique_valid", 0)),
        "valid_rate": float(budget_diagnostics.get("valid_rate", 0.0)),
    }


def action_utility(
        product_smiles: str,
        action: Dict[str, Any],
        stock: set[str],
        expander: RetroBridgeExpander,
        ancestor_set: set[str],
        args: argparse.Namespace,
) -> float:
    metrics = action_soft_metrics(
        product_smiles=product_smiles,
        pred=action["pred"],
        reference_pred=action["pred"],
        stock=stock,
        expander=expander,
        ancestor_smiles=ancestor_set,
    )
    prior = float(action.get("prior", 0.0))
    score = 0.0
    score += float(args.prior_weight) * prior
    score += float(args.stock_weight) * float(metrics["stock_fraction"])
    score += float(args.size_weight) * max(float(metrics["size_drop_frac"]), 0.0)
    score -= float(args.loop_penalty) * float(metrics["loop_flag"])
    score -= float(args.no_progress_penalty) * float(metrics["no_progress"])
    return score


def search_target(
        target_smiles: str,
        stock: set[str],
        expander: RetroBridgeExpander,
        oracle: CandidatePoolOracle,
        ranking_mode: str,
        sample_budgets: List[int],
        max_depth: int,
        max_expansions: int,
        max_routes: int,
        max_frontier: int,
        top_m: int,
        min_unique_actions: int,
        top_consider: int,
        args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    target_smiles = canonicalize_smiles(target_smiles)
    root_in_stock = target_smiles in stock
    init_state = SearchState(
        molecules={
            0: {
                "smiles": target_smiles,
                "in_stock": root_in_stock,
                "depth": 0,
                "parent": None,
            }
        },
        reactions={},
        unresolved=tuple([] if root_in_stock else [0]),
        score=0.0,
        next_id=1,
    )

    if root_in_stock:
        return [state_to_route_tree(init_state)], {
            "target": target_smiles,
            "solved": True,
            "n_routes": 1,
            "expansions": 0,
            "calls_to_first_solution": 0,
            "mean_chosen_budget": 0.0,
            "mean_valid_rate": 1.0,
        }

    push_counter = count()
    queue: List[QueueItem] = []
    heappush(queue, QueueItem(priority=0.0, tie_breaker=next(push_counter), state=init_state))
    solved_routes: List[Dict[str, Any]] = []
    route_hashes = set()
    best_partial: Optional[SearchState] = init_state
    best_seen_score: Dict[Tuple[str, ...], float] = {}
    expansions = 0
    calls_to_first_solution: Optional[int] = None
    chosen_budgets: List[int] = []
    valid_rates: List[float] = []

    while queue and expansions < max_expansions and len(solved_routes) < max_routes:
        current = heappop(queue).state
        if not current.unresolved:
            route = state_to_route_tree(current)
            route_key = json.dumps(route, sort_keys=True)
            if route_key not in route_hashes:
                route_hashes.add(route_key)
                solved_routes.append(route)
                if calls_to_first_solution is None:
                    calls_to_first_solution = expansions
            continue

        leaf_id = choose_leaf_to_expand(current, expander)
        leaf = current.molecules[leaf_id]
        leaf_depth = int(leaf["depth"])
        if leaf_depth >= max_depth:
            continue

        actions, diagnostics = select_actions_for_expansion(
            product_smiles=leaf["smiles"],
            oracle=oracle,
            ranking_mode=ranking_mode,
            sample_budgets=sample_budgets,
            stock=stock,
            expander=expander,
            top_m=top_m,
            min_unique_actions=min_unique_actions,
            top_consider=top_consider,
        )
        expansions += 1
        chosen_budgets.append(int(diagnostics["chosen_budget"]))
        valid_rates.append(float(diagnostics["valid_rate"]))
        if not actions:
            continue

        if best_partial is None or len(current.unresolved) < len(best_partial.unresolved):
            best_partial = current

        ancestor_set = ancestor_smiles(current, leaf_id)
        for action in actions:
            reactants = action["reactants"]
            if not reactants:
                continue

            child_depth = leaf_depth + 1
            if child_depth >= max_depth and any(reactant not in stock for reactant in reactants):
                continue

            new_state = current.clone()
            unresolved = [mol for mol in new_state.unresolved if mol != leaf_id]
            child_ids: List[int] = []
            for reactant in reactants:
                mol_id = new_state.next_id
                new_state.next_id += 1
                in_stock = reactant in stock
                new_state.molecules[mol_id] = {
                    "smiles": reactant,
                    "in_stock": in_stock,
                    "depth": child_depth,
                    "parent": leaf_id,
                }
                child_ids.append(mol_id)
                if not in_stock:
                    unresolved.append(mol_id)

            new_state.reactions[leaf_id] = tuple(child_ids)
            new_state.unresolved = tuple(sorted(unresolved))
            new_state.score = current.score + action_utility(
                product_smiles=leaf["smiles"],
                action=action,
                stock=stock,
                expander=expander,
                ancestor_set=ancestor_set,
                args=args,
            )
            signature = unresolved_signature(new_state)
            prev_best = best_seen_score.get(signature)
            if prev_best is not None and new_state.score <= prev_best + 1e-8:
                continue
            best_seen_score[signature] = new_state.score

            heuristic = normalized_state_heuristic(new_state, expander)
            priority = -new_state.score + heuristic
            heappush(queue, QueueItem(priority=priority, tie_breaker=next(push_counter), state=new_state))

        if len(queue) > max_frontier:
            queue = sorted(queue)[:max_frontier]

    routes = solved_routes
    solved = bool(routes)
    if not routes and best_partial is not None:
        routes = [state_to_route_tree(best_partial)]

    stats = {
        "target": target_smiles,
        "solved": solved,
        "n_routes": int(len(routes)),
        "expansions": int(expansions),
        "calls_to_first_solution": int(calls_to_first_solution) if calls_to_first_solution is not None else -1,
        "frontier_remaining": int(len(queue)),
        "mean_chosen_budget": float(sum(chosen_budgets) / len(chosen_budgets)) if chosen_budgets else 0.0,
        "mean_valid_rate": float(sum(valid_rates) / len(valid_rates)) if valid_rates else 0.0,
    }
    return routes, stats


def write_routes(path: str, routes: List[List[Dict[str, Any]]]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".gz":
        with gzip.open(out_path, "wt", encoding="utf-8") as handle:
            json.dump(routes, handle)
    else:
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(routes, handle)


def main() -> None:
    disable_rdkit_logging()
    args = parse_args()
    ranking_mode = ranking_mode_label(args.ranking_mode.strip())
    if ranking_mode in {"pseudo_node", "fused"}:
        args.search_mode = "pseudo_node"
    sample_budgets = parse_int_csv(args.sample_budgets)
    budget_calls = parse_int_csv(args.budget_calls)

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

    compatible_targets: List[str] = []
    for raw_route in raw_routes:
        tree = unwrap_route_tree(raw_route)
        if route_compatible(tree, expander, args.max_route_depth):
            compatible_targets.append(canonicalize_smiles(str(tree["smiles"])))

    unique_targets = []
    seen = set()
    for target in compatible_targets:
        if target in seen:
            continue
        seen.add(target)
        unique_targets.append(target)

    start = max(int(args.start_index), 0)
    targets = unique_targets[start:start + int(args.max_targets)]

    all_routes: List[List[Dict[str, Any]]] = []
    stats_rows: List[Dict[str, Any]] = []
    for local_idx, target in enumerate(targets):
        routes, stats = search_target(
            target_smiles=target,
            stock=stock,
            expander=expander,
            oracle=oracle,
            ranking_mode=ranking_mode,
            sample_budgets=sample_budgets,
            max_depth=args.max_route_depth,
            max_expansions=args.max_expansions,
            max_routes=args.max_routes,
            max_frontier=args.max_frontier,
            top_m=args.top_m,
            min_unique_actions=args.min_unique_actions,
            top_consider=args.widen_top_consider,
            args=args,
        )
        stats["target_index"] = int(start + local_idx)
        all_routes.append(routes)
        stats_rows.append(stats)

    stats_df = pd.DataFrame(stats_rows)
    write_routes(args.output_json, all_routes)
    output_stats = Path(args.output_stats)
    output_stats.parent.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(output_stats, index=False)

    summary: Dict[str, Any] = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "routes_file": str(Path(args.routes_file).resolve()),
        "stock_file": str(Path(args.stock_file).resolve()),
        "ranking_mode": ranking_mode,
        "search_mode_for_sampling": args.search_mode,
        "sample_budgets": sample_budgets,
        "budget_calls": budget_calls,
        "n_targets_total_compatible": int(len(unique_targets)),
        "n_targets_evaluated": int(len(targets)),
        "start_index": int(start),
        "max_expansions": int(args.max_expansions),
        "max_route_depth": int(args.max_route_depth),
        "max_routes": int(args.max_routes),
        "top_m": int(args.top_m),
        "solved_targets": int(stats_df["solved"].sum()) if not stats_df.empty else 0,
        "solved_rate": float(stats_df["solved"].mean()) if not stats_df.empty else 0.0,
        "mean_expansions": float(stats_df["expansions"].mean()) if not stats_df.empty else 0.0,
        "mean_calls_to_first_solution": float(stats_df.loc[stats_df["calls_to_first_solution"] >= 0, "calls_to_first_solution"].mean())
        if not stats_df.empty and (stats_df["calls_to_first_solution"] >= 0).any() else -1.0,
        "mean_chosen_budget": float(stats_df["mean_chosen_budget"].mean()) if not stats_df.empty else 0.0,
        "mean_valid_rate": float(stats_df["mean_valid_rate"].mean()) if not stats_df.empty else 0.0,
    }
    for budget in budget_calls:
        solved_col = (stats_df["calls_to_first_solution"] >= 0) & (stats_df["calls_to_first_solution"] <= budget) if not stats_df.empty else pd.Series(dtype=bool)
        summary[f"solved_at_{budget}_calls"] = float(solved_col.mean()) if not stats_df.empty else 0.0

    output_summary = Path(args.output_summary)
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
