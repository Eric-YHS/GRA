#!/usr/bin/env python3
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from exp4_multistep_benchmark import (
    RetroBridgeExpander,
    canonicalize_reactant_set,
    canonicalize_smiles,
    find_prediction_rank,
    score_valid_records,
    split_reactant_set,
)
from exp4_route_replay import stock_fraction, unresolved_max_atoms


def parse_int_csv(value: str) -> List[int]:
    parsed = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    if not parsed:
        raise ValueError(f"Expected a non-empty comma-separated int list, got: {value!r}")
    return parsed


def ranking_mode_label(mode: str) -> str:
    if mode == "pseudo_node":
        return "fused"
    return mode


def score_mode_for_ranking(mode: str) -> str:
    if mode in {"pseudo_node", "fused"}:
        return "pseudo_node"
    if mode == "frequency":
        return "frequency"
    raise ValueError(f"Unsupported ranking mode: {mode}")


def filtered_records_at_budget(raw_records: Sequence[Dict[str, Any]], sample_budget: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    filtered = [record for record in raw_records if int(record.get("sample_idx", -1)) < int(sample_budget)]
    valid = [record for record in filtered if record.get("status") == "ok"]
    invalid = [record for record in filtered if record.get("status") != "ok"]
    unique_valid_predictions = sorted({record["pred"] for record in valid})
    diagnostics = {
        "n_attempted": len(filtered),
        "n_valid": len(valid),
        "n_invalid": len(invalid),
        "n_unique_valid": len(unique_valid_predictions),
        "valid_rate": float(len(valid) / len(filtered)) if filtered else 0.0,
        "unique_valid_predictions": unique_valid_predictions,
        "failure_reason_counts": dict(Counter(record.get("reason", "invalid") for record in invalid)),
    }
    return valid, diagnostics


def rank_all_actions(
        product_smiles: str,
        valid_records: Sequence[Dict[str, Any]],
        ranking_mode: str,
        rerank_lambda: float,
        max_reactants_per_step: int,
) -> List[Dict[str, Any]]:
    if not valid_records:
        return []
    unique_count = len({record["pred"] for record in valid_records})
    top_m = max(unique_count, 1)
    return score_valid_records(
        product_smiles=product_smiles,
        valid_records=list(valid_records),
        search_mode=score_mode_for_ranking(ranking_mode),
        rerank_lambda=rerank_lambda,
        top_m=top_m,
        max_reactants_per_step=max_reactants_per_step,
    )


def precursor_jaccard(pred: str, reference_pred: str) -> float:
    pred_parts = set(split_reactant_set(pred))
    ref_parts = set(split_reactant_set(reference_pred))
    if not pred_parts and not ref_parts:
        return 1.0
    union = pred_parts | ref_parts
    if not union:
        return 0.0
    return float(len(pred_parts & ref_parts) / len(union))


def reference_overlap_fraction(pred: str, reference_pred: str) -> float:
    pred_parts = set(split_reactant_set(pred))
    ref_parts = set(split_reactant_set(reference_pred))
    if not ref_parts:
        return 0.0
    return float(len(pred_parts & ref_parts) / len(ref_parts))


def action_soft_metrics(
        product_smiles: str,
        pred: str,
        reference_pred: str,
        stock: set[str],
        expander: RetroBridgeExpander,
        ancestor_smiles: set[str] | None = None,
) -> Dict[str, Any]:
    product_atoms = expander.atom_count(product_smiles)
    unresolved_atoms = unresolved_max_atoms(pred, stock, expander)
    stock_frac = stock_fraction(pred, stock)
    if unresolved_atoms < 0:
        size_drop = -1
        size_drop_frac = -1.0
        no_progress = 1
    else:
        size_drop = int(product_atoms - unresolved_atoms)
        size_drop_frac = float(size_drop / max(product_atoms, 1))
        no_progress = int(unresolved_atoms >= product_atoms and unresolved_atoms > 0)
    reactants = split_reactant_set(pred)
    loop_flag = int(bool(ancestor_smiles) and any(reactant in ancestor_smiles for reactant in reactants))
    return {
        "stock_fraction": float(stock_frac),
        "unresolved_atoms": int(unresolved_atoms),
        "size_drop": int(size_drop),
        "size_drop_frac": float(size_drop_frac),
        "no_progress": int(no_progress),
        "loop_flag": int(loop_flag),
        "reference_exact": int(canonicalize_reactant_set(pred) == canonicalize_reactant_set(reference_pred)),
        "reference_jaccard": float(precursor_jaccard(pred, reference_pred)),
        "reference_overlap": float(reference_overlap_fraction(pred, reference_pred)),
    }


def best_action_soft_metrics(
        product_smiles: str,
        actions: Sequence[Dict[str, Any]],
        reference_pred: str,
        stock: set[str],
        expander: RetroBridgeExpander,
        ancestor_smiles: set[str] | None = None,
) -> Dict[str, Any]:
    if not actions:
        return {
            "best_stock_fraction": 0.0,
            "best_size_drop": -1,
            "best_size_drop_frac": -1.0,
            "best_reference_jaccard": 0.0,
            "best_reference_overlap": 0.0,
            "best_no_progress": 1,
            "best_loop_flag": 0,
        }

    all_metrics = [
        action_soft_metrics(
            product_smiles=product_smiles,
            pred=action["pred"],
            reference_pred=reference_pred,
            stock=stock,
            expander=expander,
            ancestor_smiles=ancestor_smiles,
        )
        for action in actions
    ]
    return {
        "best_stock_fraction": max(metric["stock_fraction"] for metric in all_metrics),
        "best_size_drop": max(metric["size_drop"] for metric in all_metrics),
        "best_size_drop_frac": max(metric["size_drop_frac"] for metric in all_metrics),
        "best_reference_jaccard": max(metric["reference_jaccard"] for metric in all_metrics),
        "best_reference_overlap": max(metric["reference_overlap"] for metric in all_metrics),
        "best_no_progress": min(metric["no_progress"] for metric in all_metrics),
        "best_loop_flag": min(metric["loop_flag"] for metric in all_metrics),
    }


@dataclass
class CandidatePool:
    product: str
    raw_records: List[Dict[str, Any]]


class CandidatePoolOracle:
    def __init__(
            self,
            expander: RetroBridgeExpander,
            sample_budgets: Sequence[int],
            rerank_lambda: float,
            max_reactants_per_step: int,
    ):
        self.expander = expander
        self.sample_budgets = sorted({int(budget) for budget in sample_budgets})
        self.max_budget = max(self.sample_budgets)
        self.rerank_lambda = rerank_lambda
        self.max_reactants_per_step = max_reactants_per_step
        self.pool_cache: Dict[str, CandidatePool] = {}
        self.action_cache: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
        self.diagnostics_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}

    def get_pool(self, product_smiles: str) -> CandidatePool:
        product_smiles = canonicalize_smiles(product_smiles)
        if product_smiles in self.pool_cache:
            return self.pool_cache[product_smiles]

        original_n_samples = int(self.expander.args.n_samples)
        self.expander.args.n_samples = int(self.max_budget)
        try:
            _, diagnostics = self.expander.sample_product(product_smiles)
        finally:
            self.expander.args.n_samples = original_n_samples

        pool = CandidatePool(
            product=product_smiles,
            raw_records=list(diagnostics["raw_records"]),
        )
        self.pool_cache[product_smiles] = pool
        return pool

    def diagnostics_at_budget(self, product_smiles: str, sample_budget: int) -> Dict[str, Any]:
        product_smiles = canonicalize_smiles(product_smiles)
        key = (product_smiles, int(sample_budget))
        if key in self.diagnostics_cache:
            return self.diagnostics_cache[key]
        pool = self.get_pool(product_smiles)
        _, diagnostics = filtered_records_at_budget(pool.raw_records, sample_budget)
        self.diagnostics_cache[key] = diagnostics
        return diagnostics

    def actions_at_budget(self, product_smiles: str, sample_budget: int, ranking_mode: str) -> List[Dict[str, Any]]:
        product_smiles = canonicalize_smiles(product_smiles)
        ranking_mode = ranking_mode_label(ranking_mode)
        key = (product_smiles, int(sample_budget), ranking_mode)
        if key in self.action_cache:
            return self.action_cache[key]

        pool = self.get_pool(product_smiles)
        valid_records, _ = filtered_records_at_budget(pool.raw_records, sample_budget)
        actions = rank_all_actions(
            product_smiles=product_smiles,
            valid_records=valid_records,
            ranking_mode=ranking_mode,
            rerank_lambda=self.rerank_lambda,
            max_reactants_per_step=self.max_reactants_per_step,
        )
        self.action_cache[key] = actions
        return actions

    def reference_rank(self, product_smiles: str, sample_budget: int, ranking_mode: str, reference_pred: str) -> int:
        actions = self.actions_at_budget(product_smiles, sample_budget, ranking_mode)
        rank = find_prediction_rank(actions, reference_pred)
        return int(rank) if rank is not None else -1
