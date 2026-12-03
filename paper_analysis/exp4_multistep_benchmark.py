#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import gzip
import inspect
import json
import math
import os
import pickle
import sys
from collections import Counter
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from rdkit import Chem
from rdkit import RDLogger
from torch_geometric.data import Batch, Data

try:
    from easydict import EasyDict as edict
except ImportError:
    class edict(dict):  # type: ignore[override]
        def __getattr__(self, item: str) -> Any:
            try:
                return self[item]
            except KeyError as exc:
                raise AttributeError(item) from exc

        def __setattr__(self, key: str, value: Any) -> None:
            self[key] = value

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyze_trajectories import augment_dataframe_with_scores
from sample_checkpoint import create_model_from_args
from src.analysis.rdkit_functions import build_molecule
from src.data.retrobridge_dataset import (
    RetroBridgeDataModule,
    RetroBridgeDataset,
    RetroBridgeDatasetInfos,
)
from src.features.extra_features import DummyExtraFeatures, ExtraFeatures
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.utils import disable_rdkit_logging, set_deterministic


RDLogger.DisableLog("rdApp.*")

UNIRXN_ROOT = REPO_ROOT / "Uni-RXN-official-master"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 4: run a PaRoutes-style multi-step benchmark with a product-only RetroBridge expander."
    )
    parser.add_argument("--config", required=True, help="RetroBridge YAML config.")
    parser.add_argument("--checkpoint", required=True, help="RetroBridge checkpoint.")
    parser.add_argument("--output-json", required=True, help="Output routes JSON(.gz).")
    parser.add_argument("--output-stats", required=True, help="Per-target search stats CSV.")
    parser.add_argument("--output-summary", required=True, help="Run summary JSON.")
    parser.add_argument("--targets-file", required=True, help="PaRoutes targets file.")
    parser.add_argument("--stock-file", required=True, help="PaRoutes stock file.")
    parser.add_argument("--method-label", default="model", help="Label written to outputs.")
    parser.add_argument(
        "--search-mode",
        choices=["frequency", "pseudo_node"],
        default="frequency",
        help="Use plain frequency or node-alignment pseudo reranking for one-step expansion.",
    )
    parser.add_argument("--data-root", default="data/uspto50k")
    parser.add_argument("--dataset", default="uspto50k")
    parser.add_argument("--model", default="RetroBridge")
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--embeddings-dir", default="embeddings")
    parser.add_argument("--extra-nodes", type=int, default=10)
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--use-one-hot", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-steps", type=int, default=None, help="Override diffusion steps.")
    parser.add_argument("--n-samples", type=int, default=20, help="Sampling repetitions per expansion.")
    parser.add_argument("--sample-batch-size", type=int, default=8, help="How many repeated samples to draw per model forward.")
    parser.add_argument("--top-m", type=int, default=5, help="Distinct reactant sets kept per expansion.")
    parser.add_argument("--rerank-lambda", type=float, default=0.15)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--max-depth", type=int, default=6, help="Maximum reaction-step depth.")
    parser.add_argument("--max-expansions", type=int, default=200, help="Maximum state expansions per target.")
    parser.add_argument("--max-routes", type=int, default=10, help="Maximum number of routes saved per target.")
    parser.add_argument("--max-reactants-per-step", type=int, default=5)
    parser.add_argument("--max-frontier", type=int, default=1000, help="Soft cap on queued states.")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-targets", type=int, default=100)
    parser.add_argument("--cache-path", default="", help="Optional on-disk expansion cache (.json).")
    parser.add_argument("--unirxn-config-path", default=str(UNIRXN_ROOT / "config"))
    parser.add_argument("--unirxn-checkpoint", default=str(UNIRXN_ROOT / "uni_rxn_base.ckpt"))
    parser.add_argument("--skip-existing-cache", action="store_true")
    return parser.parse_args()


def canonicalize_smiles(smi: str) -> str:
    if not smi:
        return "INVALID_SMILES"
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return "INVALID_SMILES"
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return "INVALID_SMILES"


def split_reactant_set(smi: str) -> List[str]:
    canon = canonicalize_reactant_set(smi)
    if canon == "INVALID_SMILES":
        return []
    return canon.split(".")


def canonicalize_reactant_set(smi: str) -> str:
    if not smi:
        return "INVALID_SMILES"
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return "INVALID_SMILES"
        parts = Chem.MolToSmiles(mol, canonical=True).split(".")
        parts = sorted(parts)
        return ".".join(parts)
    except Exception:
        return "INVALID_SMILES"


def classify_failure_reason(exc: Exception | str, prefix: str = "failure") -> str:
    text = str(exc).lower()
    if "kekul" in text:
        return f"{prefix}_kekulize"
    if "valence" in text:
        return f"{prefix}_valence"
    if "sanitize" in text:
        return f"{prefix}_sanitize"
    if "explicit" in text and "hydrogen" in text:
        return f"{prefix}_hydrogen"
    if "parse" in text:
        return f"{prefix}_parse"
    return prefix


def sanitize_and_canonicalize_reactant_mol(mol: Chem.Mol) -> Tuple[Optional[str], str, str]:
    if mol is None:
        return None, "build_none", ""

    try:
        sanitized = Chem.Mol(mol)
    except Exception as exc:
        return None, classify_failure_reason(exc, "copy_failed"), ""

    try:
        raw_smiles = Chem.MolToSmiles(sanitized, canonical=False)
    except Exception as exc:
        return None, classify_failure_reason(exc, "mol_to_smiles_failed"), ""

    try:
        Chem.SanitizeMol(sanitized)
    except Exception as exc:
        return None, classify_failure_reason(exc, "sanitize_failed"), raw_smiles

    try:
        canonical = Chem.MolToSmiles(sanitized, canonical=True)
    except Exception as exc:
        return None, classify_failure_reason(exc, "canonical_smiles_failed"), raw_smiles

    if not canonical:
        return None, "empty_smiles", raw_smiles

    canonical_parts: List[str] = []
    for fragment in canonical.split("."):
        try:
            frag_mol = Chem.MolFromSmiles(fragment)
        except Exception as exc:
            return None, classify_failure_reason(exc, "fragment_parse_failed"), raw_smiles
        if frag_mol is None:
            return None, "fragment_parse_failed", raw_smiles
        try:
            Chem.SanitizeMol(frag_mol)
        except Exception as exc:
            return None, classify_failure_reason(exc, "fragment_sanitize_failed"), raw_smiles
        canonical_parts.append(Chem.MolToSmiles(frag_mol, canonical=True))

    if not canonical_parts:
        return None, "no_fragments", raw_smiles

    return ".".join(sorted(canonical_parts)), "ok", raw_smiles


def add_atom_maps(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid product SMILES: {smiles}")
    for idx, atom in enumerate(mol.GetAtoms(), start=1):
        atom.SetAtomMapNum(idx)
    return Chem.MolToSmiles(mol, canonical=False)


def load_targets(path: str, start_index: int, max_targets: int) -> List[str]:
    with open(path, "r", encoding="utf-8") as handle:
        targets = [canonicalize_smiles(line.strip()) for line in handle if line.strip()]
    targets = [s for s in targets if s != "INVALID_SMILES"]
    return targets[start_index:start_index + max_targets]


def load_stock(path: str) -> set[str]:
    stock = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            smi = canonicalize_smiles(line.strip())
            if smi != "INVALID_SMILES":
                stock.add(smi)
    return stock


class UniRxnReactantEncoder:
    def __init__(self, config_path: str, checkpoint: str, device: torch.device, react_node_pca_path: Optional[str] = None):
        self.device = device
        self.model = self._init_model(Path(config_path), Path(checkpoint), device)
        self.cache: Dict[str, Optional[torch.Tensor]] = {}
        self.react_node_pca = None
        if react_node_pca_path and os.path.exists(react_node_pca_path):
            with open(react_node_pca_path, "rb") as handle:
                self.react_node_pca = pickle.load(handle)

    @staticmethod
    def _to_edict(obj: Any) -> Any:
        if isinstance(obj, dict):
            return edict({key: UniRxnReactantEncoder._to_edict(value) for key, value in obj.items()})
        if isinstance(obj, list):
            return [UniRxnReactantEncoder._to_edict(value) for value in obj]
        return obj

    def _init_model(self, config_path: Path, checkpoint: Path, device: torch.device):
        if str(UNIRXN_ROOT) not in sys.path:
            sys.path.insert(0, str(UNIRXN_ROOT))
        train_module_dir = UNIRXN_ROOT / "train_module"
        if str(train_module_dir) not in sys.path:
            sys.path.insert(0, str(train_module_dir))
        from train_module.Pretrain_Graph import Pretrain_Graph  # type: ignore

        old_cwd = os.getcwd()
        os.chdir(str(UNIRXN_ROOT))
        try:
            cfg = edict({
                "model": self._to_edict(
                    yaml.load((config_path / "model" / "pretrain_graph.yaml").open("r"), Loader=yaml.Loader)
                ),
                "dataset": self._to_edict(
                    yaml.load((config_path / "dataset" / "pretrain.yaml").open("r"), Loader=yaml.Loader)
                ),
            })
            original_torch_load = torch.load

            def _compat_torch_load(*args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("weights_only", False)
                return original_torch_load(*args, **kwargs)

            torch.load = _compat_torch_load  # type: ignore[assignment]
            try:
                model = Pretrain_Graph.load_from_checkpoint(
                    str(checkpoint),
                    cfg=cfg,
                    stage="inference",
                )
            finally:
                torch.load = original_torch_load  # type: ignore[assignment]
            model = model.to(device)
            model.eval()
            return model
        finally:
            os.chdir(old_cwd)

    @torch.no_grad()
    def encode_reactant_nodes(self, reactant_smiles: str) -> Optional[torch.Tensor]:
        canon = canonicalize_reactant_set(reactant_smiles)
        if canon in self.cache:
            return self.cache[canon]
        mol = Chem.MolFromSmiles(canon)
        if mol is None:
            self.cache[canon] = None
            return None
        try:
            react_fp, _ = self.model.generate_reactant_fp(mol, self.device)
        except Exception:
            self.cache[canon] = None
            return None
        nodes = react_fp[0, 1:, :].detach()
        if nodes.numel() == 0:
            self.cache[canon] = None
            return None
        if self.react_node_pca is not None:
            arr = nodes.cpu().float().numpy()
            arr = self.react_node_pca.transform(arr)
            arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8)
            nodes = torch.from_numpy(arr).float()
        elif nodes.shape[-1] != 256:
            raise RuntimeError(
                f"Uni-RXN reactant node embeddings have dim={nodes.shape[-1]} but no PCA model was provided "
                "to project them into the 256-dim teacher space."
            )
        self.cache[canon] = nodes
        return nodes


class ProductGraphBuilder:
    def __init__(self, extra_nodes: int):
        self.extra_nodes = extra_nodes

    def build_data(self, product_smiles: str, idx: int = 0) -> Data:
        mapped_product = add_atom_maps(product_smiles)
        mol = Chem.MolFromSmiles(mapped_product)
        if mol is None:
            raise ValueError(f"Failed to parse mapped product SMILES: {product_smiles}")

        mapping = RetroBridgeDataset.compute_nodes_order_mapping(mol)
        p_num_nodes = mol.GetNumAtoms()
        max_nodes = p_num_nodes + RetroBridgeDatasetInfos.max_n_dummy_nodes if self.extra_nodes else p_num_nodes

        p_x, p_edge_index, p_edge_attr = RetroBridgeDataset.compute_graph(
            mol,
            mapping,
            max_nodes,
            types=RetroBridgeDataset.types,
            bonds=RetroBridgeDataset.bonds,
        )

        return Data(
            x=p_x.clone(),
            edge_index=p_edge_index.clone(),
            edge_attr=p_edge_attr.clone(),
            y=torch.zeros(size=(1, 0), dtype=torch.float),
            idx=idx,
            p_x=p_x,
            p_edge_index=p_edge_index,
            p_edge_attr=p_edge_attr,
            r_smiles="",
            p_smiles=product_smiles,
        )

    def build(self, product_smiles: str, idx: int = 0) -> Batch:
        return Batch.from_data_list([self.build_data(product_smiles, idx=idx)])

    def build_repeated(self, product_smiles: str, batch_size: int) -> Batch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        return Batch.from_data_list(
            [self.build_data(product_smiles, idx=i) for i in range(batch_size)]
        )


def load_retrobridge_model(args: argparse.Namespace) -> Tuple[Any, Dict[str, Any], RetroBridgeDatasetInfos]:
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    torch_load_kwargs = {"map_location": args.device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        torch_load_kwargs["weights_only"] = False
    checkpoint = torch.load(args.checkpoint, **torch_load_kwargs)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    filtered_state_dict = {
        key: value for key, value in state_dict.items()
        if not key.startswith("sampling_metrics.")
    }
    expected_x_in = filtered_state_dict["model.mlp_in_X.0.weight"].shape[1]
    expected_y_in = filtered_state_dict["model.mlp_in_y.0.weight"].shape[1]

    datamodule = RetroBridgeDataModule(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        extra_nodes=args.extra_nodes,
        evaluation=False,
        swap=args.swap,
    )
    dataset_infos = RetroBridgeDatasetInfos(datamodule)
    extra_features = ExtraFeatures(config["extra_features"], dataset_infos)
    use_extra_molecular_features = bool(config.get("extra_molecular_features", True))
    domain_features = (
        ExtraMolecularFeatures(dataset_infos=dataset_infos)
        if use_extra_molecular_features
        else DummyExtraFeatures()
    )
    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=config["use_context"],
    )

    if (
        use_extra_molecular_features
        and (
            dataset_infos.input_dims["X"] != expected_x_in
            or dataset_infos.input_dims["y"] != expected_y_in
        )
    ):
        dataset_infos = RetroBridgeDatasetInfos(datamodule)
        extra_features = ExtraFeatures(config["extra_features"], dataset_infos)
        domain_features = DummyExtraFeatures()
        dataset_infos.compute_input_output_dims(
            datamodule=datamodule,
            extra_features=extra_features,
            domain_features=domain_features,
            use_context=config["use_context"],
        )

    model_args = SimpleNamespace(
        model=args.model,
        dataset=args.dataset,
        logs=args.logs,
        checkpoints=args.checkpoints_dir,
        embeddings_dir=args.embeddings_dir,
    )
    model = create_model_from_args(
        model_args,
        config,
        dataset_infos,
        datamodule,
        extra_features,
        domain_features,
    )
    model.load_state_dict(filtered_state_dict, strict=False)
    model = model.to(args.device)
    model.eval()
    model.visualization_tools = None
    model.T = args.n_steps if args.n_steps is not None else config["diffusion_steps"]
    return model, config, dataset_infos


def make_sample_frame(product_smiles: str, sample_records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in sample_records:
        score = float(record.get("score_traj_last", 0.0))
        rows.append(
            {
                "product": product_smiles,
                "pred": record["pred"],
                "sample_idx": int(record["sample_idx"]),
                "score_original": 0.0,
                "score_A_prod_alignment": 0.0,
                "score_B_internal_consistency": 0.0,
                "score_traj_avg": score,
                "score_traj_max": score,
                "score_traj_last": score,
                "score_traj_tailmean_5": score,
                "score_traj_tailmax_5": score,
                "score_traj_tailmean_10": score,
                "score_traj_tailmax_10": score,
                "score_traj_tailmean_20": score,
                "score_traj_tailmax_20": score,
                "score_traj_tailmean_50": score,
                "score_traj_tailmax_50": score,
                "score_traj_tailmean_100": score,
                "score_traj_tailmax_100": score,
                "score_traj_decay_mean_90": score,
                "score_traj_decay_mean_95": score,
            }
        )
    return pd.DataFrame(rows)


def rank_valid_records(valid_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counter = Counter(record["pred"] for record in valid_records)
    ranked = []
    total = sum(counter.values())
    for pred, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        ranked.append(
            {
                "pred": pred,
                "count": int(count),
                "frequency_prob_empirical": float(count / total) if total else 0.0,
            }
        )
    return ranked


def find_prediction_rank(ranked_records: List[Dict[str, Any]], target_pred: str) -> Optional[int]:
    for index, record in enumerate(ranked_records, start=1):
        if record["pred"] == target_pred:
            return index
    return None


def score_valid_records(
    product_smiles: str,
    valid_records: List[Dict[str, Any]],
    search_mode: str,
    rerank_lambda: float,
    top_m: int,
    max_reactants_per_step: int,
) -> List[Dict[str, Any]]:
    if not valid_records:
        return []

    scored = augment_dataframe_with_scores(make_sample_frame(product_smiles, valid_records))
    if scored.empty:
        return []

    rank_col = "frequency_prob_empirical"
    if search_mode == "pseudo_node":
        rank_col = "combo_freq_trajlast_lin_085_015"
        if not math.isclose(rerank_lambda, 0.15):
            score_col = (
                (1.0 - rerank_lambda) * scored["frequency_prob_empirical"]
                + rerank_lambda * scored["sim_last_step_norm"]
            )
            scored = scored.copy()
            scored["combo_dynamic"] = score_col.clip(0.0, 1.0)
            rank_col = "combo_dynamic"

    scored = scored.sort_values(
        [rank_col, "frequency_prob_empirical", "pred"],
        ascending=[False, False, True],
        kind="mergesort",
    ).head(top_m)

    raw_scores = pd.to_numeric(scored[rank_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    total_score = float(raw_scores.sum())
    if total_score <= 0:
        priors = [1.0 / len(scored)] * len(scored)
    else:
        priors = (raw_scores / total_score).tolist()

    actions: List[Dict[str, Any]] = []
    for (_, row), prior in zip(scored.iterrows(), priors):
        reactants = split_reactant_set(row["pred"])
        if not reactants or len(reactants) > max_reactants_per_step:
            continue
        actions.append(
            {
                "pred": row["pred"],
                "reactants": reactants,
                "prior": float(prior),
                "rank_score": float(row[rank_col]),
                "rank_col": rank_col,
                "frequency_prob_empirical": float(row["frequency_prob_empirical"]),
                "sim_last_step_norm": float(row.get("sim_last_step_norm", 0.0)),
            }
        )
    return actions


class RetroBridgeExpander:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device)
        self.model, self.config, self.dataset_infos = load_retrobridge_model(args)
        self.graph_builder = ProductGraphBuilder(args.extra_nodes)
        self.counter = 0
        self.cache: Dict[str, List[Dict[str, Any]]] = {}
        self.diagnostics_cache: Dict[str, Dict[str, Any]] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.atom_count_cache: Dict[str, int] = {}
        self.failure_counter: Counter[str] = Counter()
        self.valid_sample_count = 0
        self.invalid_sample_count = 0

        if args.cache_path and os.path.exists(args.cache_path) and not args.skip_existing_cache:
            with open(args.cache_path, "r", encoding="utf-8") as handle:
                cached = json.load(handle)
            self.cache = {key: value for key, value in cached.items()}

        self.use_pseudo = args.search_mode == "pseudo_node"
        self.reactant_encoder: Optional[UniRxnReactantEncoder] = None
        self.node_projector = None
        self.empty_edge_index = None
        self.empty_edge_input = None
        if self.use_pseudo:
            self.reactant_encoder = UniRxnReactantEncoder(
                args.unirxn_config_path,
                args.unirxn_checkpoint,
                self.device,
                react_node_pca_path=os.path.join(args.embeddings_dir, "pca_react_nodes_256.pkl"),
            )
            if hasattr(self.model, "node_alignment_projector"):
                self.node_projector = self.model.node_alignment_projector.to(self.device)
                self.node_projector.eval()
                edge_input_dim = int(self.node_projector.edge_encoder[0].in_features)
                self.empty_edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)
                self.empty_edge_input = torch.empty((0, edge_input_dim), dtype=torch.float32, device=self.device)
            elif hasattr(self.model, "node_alignment_mlp"):
                self.node_projector = self.model.node_alignment_mlp.to(self.device)
                self.node_projector.eval()
            else:
                raise AttributeError(
                    "Pseudo-node reranking requested but the checkpoint does not expose a node alignment projector."
                )

    def flush_cache(self) -> None:
        if not self.args.cache_path:
            return
        cache_path = Path(self.args.cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump(self.cache, handle)

    def atom_count(self, smiles: str) -> int:
        if smiles not in self.atom_count_cache:
            mol = Chem.MolFromSmiles(smiles)
            self.atom_count_cache[smiles] = int(mol.GetNumAtoms()) if mol is not None else -1
        return self.atom_count_cache[smiles]

    def _score_pseudo_nodes(self, pred_smiles: str, node_repr: torch.Tensor) -> float:
        assert self.reactant_encoder is not None
        target_nodes = self.reactant_encoder.encode_reactant_nodes(pred_smiles)
        if target_nodes is None:
            return 0.0
        target_nodes = F.normalize(target_nodes.to(self.device), dim=-1, eps=1e-8)

        mask = node_repr.abs().sum(dim=-1) > 0
        if mask.sum().item() == 0:
            return 0.0
        pred_nodes = node_repr[mask].to(self.device).float()
        target_len = int(target_nodes.shape[0])
        if target_len <= 0:
            return 0.0
        pred_nodes = pred_nodes[:target_len]
        if pred_nodes.numel() == 0:
            return 0.0

        if hasattr(self.model, "node_alignment_projector"):
            projected = self.node_projector(pred_nodes, self.empty_edge_index, self.empty_edge_input)
        else:
            projected = self.node_projector(pred_nodes)
        pred_aligned = F.normalize(projected, dim=-1, eps=1e-8)

        min_len = min(pred_aligned.shape[0], target_nodes.shape[0])
        if min_len == 0:
            return 0.0
        node_cos = F.cosine_similarity(pred_aligned[:min_len], target_nodes[:min_len], dim=-1)
        return float(node_cos.mean().item())

    def _sample_records_from_batch(self, batch: Batch, start_sample_idx: int) -> List[Dict[str, Any]]:
        batch_size = int(batch.num_graphs)
        set_deterministic(self.args.sampling_seed + start_sample_idx)

        outputs = self.model.sample_batch(
            data=batch,
            batch_id=0,
            batch_size=batch_size,
            keep_chain=0,
            number_chain_steps_to_save=1,
            save_final=0,
            sample_idx=start_sample_idx,
            save_true_reactants=False,
            use_one_hot=self.args.use_one_hot,
            return_node_repr=self.use_pseudo,
        )

        if self.use_pseudo:
            molecule_list, _, _, _, _, _, _, node_reprs = outputs
        else:
            molecule_list, _, _, _, _, _, _ = outputs
            node_reprs = None

        records: List[Dict[str, Any]] = []
        for local_idx, mol_repr in enumerate(molecule_list):
            sample_idx = start_sample_idx + local_idx
            pred_mol, n_dummy_atoms = build_molecule(
                mol_repr[0],
                mol_repr[1],
                self.dataset_infos.atom_decoder,
                return_n_dummy_atoms=True,
            )
            pred_smiles, reason, raw_smiles = sanitize_and_canonicalize_reactant_mol(pred_mol)
            if pred_smiles is None:
                records.append(
                    {
                        "status": "invalid",
                        "reason": reason,
                        "raw_smiles": raw_smiles,
                        "sample_idx": sample_idx,
                        "n_dummy_atoms": int(n_dummy_atoms),
                    }
                )
                continue

            score = 0.0
            if node_reprs is not None:
                score = self._score_pseudo_nodes(pred_smiles, node_reprs[local_idx])

            records.append(
                {
                    "status": "ok",
                    "reason": "ok",
                    "pred": pred_smiles,
                    "raw_smiles": raw_smiles,
                    "sample_idx": sample_idx,
                    "n_dummy_atoms": int(n_dummy_atoms),
                    "score_traj_last": score,
                }
            )
        return records

    @staticmethod
    def _repeat_template_batch(template_batch: Batch, batch_size: int) -> Batch:
        data_list = template_batch.to_data_list()
        if len(data_list) != 1:
            raise ValueError(
                f"Expected a single-graph template batch, got {len(data_list)} graphs."
            )
        template = data_list[0]
        repeated = []
        for idx in range(batch_size):
            data = template.clone()
            data.idx = idx
            repeated.append(data)
        return Batch.from_data_list(repeated)

    def sample_product(self, product_smiles: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        product_smiles = canonicalize_smiles(product_smiles)
        raw_records: List[Dict[str, Any]] = []
        valid_records: List[Dict[str, Any]] = []
        sample_batch_size = max(1, int(getattr(self.args, "sample_batch_size", 1)))
        for sample_idx in range(0, int(self.args.n_samples), sample_batch_size):
            current_batch_size = min(sample_batch_size, int(self.args.n_samples) - sample_idx)
            batch = self.graph_builder.build_repeated(product_smiles, current_batch_size).to(self.device)
            try:
                records = self._sample_records_from_batch(batch, sample_idx)
            except Exception as exc:
                records = [
                    {
                        "status": "invalid",
                        "reason": classify_failure_reason(exc, "sample_exception"),
                        "raw_smiles": "",
                        "sample_idx": sample_idx + offset,
                        "n_dummy_atoms": -1,
                    }
                    for offset in range(current_batch_size)
                ]
            raw_records.extend(records)
            for record in records:
                if record["status"] == "ok":
                    self.valid_sample_count += 1
                    valid_records.append(record)
                else:
                    self.invalid_sample_count += 1
                    self.failure_counter[record["reason"]] += 1

        unique_valid_predictions = sorted({record["pred"] for record in valid_records})
        diagnostics = {
            "product": product_smiles,
            "n_attempted": len(raw_records),
            "n_valid": len(valid_records),
            "n_invalid": len(raw_records) - len(valid_records),
            "n_unique_valid": len(unique_valid_predictions),
            "valid_rate": float(len(valid_records) / len(raw_records)) if raw_records else 0.0,
            "unique_valid_predictions": unique_valid_predictions,
            "failure_reason_counts": dict(Counter(record["reason"] for record in raw_records if record["status"] != "ok")),
            "raw_records": raw_records,
        }
        return valid_records, diagnostics

    def sample_batch(self, batch: Batch, product_smiles: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        product_smiles = canonicalize_smiles(product_smiles)
        raw_records: List[Dict[str, Any]] = []
        valid_records: List[Dict[str, Any]] = []
        sample_batch_size = max(1, int(getattr(self.args, "sample_batch_size", 1)))
        for sample_idx in range(0, int(self.args.n_samples), sample_batch_size):
            current_batch_size = min(sample_batch_size, int(self.args.n_samples) - sample_idx)
            repeated_batch = self._repeat_template_batch(batch, current_batch_size).to(self.device)
            try:
                records = self._sample_records_from_batch(repeated_batch, sample_idx)
            except Exception as exc:
                records = [
                    {
                        "status": "invalid",
                        "reason": classify_failure_reason(exc, "sample_exception"),
                        "raw_smiles": "",
                        "sample_idx": sample_idx + offset,
                        "n_dummy_atoms": -1,
                    }
                    for offset in range(current_batch_size)
                ]
            raw_records.extend(records)
            for record in records:
                if record["status"] == "ok":
                    self.valid_sample_count += 1
                    valid_records.append(record)
                else:
                    self.invalid_sample_count += 1
                    self.failure_counter[record["reason"]] += 1

        unique_valid_predictions = sorted({record["pred"] for record in valid_records})
        diagnostics = {
            "product": product_smiles,
            "n_attempted": len(raw_records),
            "n_valid": len(valid_records),
            "n_invalid": len(raw_records) - len(valid_records),
            "n_unique_valid": len(unique_valid_predictions),
            "valid_rate": float(len(valid_records) / len(raw_records)) if raw_records else 0.0,
            "unique_valid_predictions": unique_valid_predictions,
            "failure_reason_counts": dict(Counter(record["reason"] for record in raw_records if record["status"] != "ok")),
            "raw_records": raw_records,
        }
        return valid_records, diagnostics

    def expand(self, product_smiles: str) -> List[Dict[str, Any]]:
        product_smiles = canonicalize_smiles(product_smiles)
        if product_smiles in self.cache:
            self.cache_hits += 1
            return self.cache[product_smiles]

        self.cache_misses += 1
        valid_records, diagnostics = self.sample_product(product_smiles)
        self.diagnostics_cache[product_smiles] = diagnostics
        if not valid_records:
            self.cache[product_smiles] = []
            return []

        actions = score_valid_records(
            product_smiles=product_smiles,
            valid_records=valid_records,
            search_mode=self.args.search_mode,
            rerank_lambda=self.args.rerank_lambda,
            top_m=self.args.top_m,
            max_reactants_per_step=self.args.max_reactants_per_step,
        )

        self.cache[product_smiles] = actions
        return actions

    def get_diagnostics(self, product_smiles: str) -> Dict[str, Any]:
        product_smiles = canonicalize_smiles(product_smiles)
        if product_smiles not in self.diagnostics_cache:
            _ = self.expand(product_smiles)
        return self.diagnostics_cache.get(product_smiles, {})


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
    cost: float
    next_id: int

    def clone(self) -> "SearchState":
        return SearchState(
            molecules=copy.deepcopy(self.molecules),
            reactions=copy.deepcopy(self.reactions),
            unresolved=tuple(self.unresolved),
            cost=float(self.cost),
            next_id=int(self.next_id),
        )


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
    cursor = mol_id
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


def unresolved_signature(state: SearchState) -> Tuple[str, ...]:
    return tuple(sorted(state.molecules[mol_id]["smiles"] for mol_id in state.unresolved))


def better_partial(candidate: SearchState, incumbent: Optional[SearchState]) -> bool:
    if incumbent is None:
        return True
    cand_key = (len(candidate.unresolved), candidate.cost)
    inc_key = (len(incumbent.unresolved), incumbent.cost)
    return cand_key < inc_key


def search_target(
    target_smiles: str,
    stock: set[str],
    expander: RetroBridgeExpander,
    max_depth: int,
    max_expansions: int,
    max_routes: int,
    max_frontier: int,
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
        cost=0.0,
        next_id=1,
    )

    if root_in_stock:
        return [state_to_route_tree(init_state)], {
            "target": target_smiles,
            "solved": True,
            "n_routes": 1,
            "expansions": 0,
            "cache_hits": expander.cache_hits,
            "cache_misses": expander.cache_misses,
        }

    route_hashes = set()
    solved_routes: List[Dict[str, Any]] = []
    best_partial: Optional[SearchState] = init_state
    queue: List[QueueItem] = []
    push_counter = count()
    heappush(queue, QueueItem(priority=0.0, tie_breaker=next(push_counter), state=init_state))

    expansions = 0
    best_seen_cost: Dict[Tuple[str, ...], float] = {}

    while queue and expansions < max_expansions and len(solved_routes) < max_routes:
        current = heappop(queue).state
        best_partial = current if better_partial(current, best_partial) else best_partial

        if not current.unresolved:
            route = state_to_route_tree(current)
            route_key = json.dumps(route, sort_keys=True)
            if route_key not in route_hashes:
                route_hashes.add(route_key)
                solved_routes.append(route)
            continue

        leaf_id = choose_leaf_to_expand(current, expander)
        leaf = current.molecules[leaf_id]
        leaf_depth = int(leaf["depth"])
        if leaf_depth >= max_depth:
            continue

        actions = expander.expand(leaf["smiles"])
        expansions += 1
        if not actions:
            continue

        ancestor_set = ancestor_smiles(current, leaf_id)
        for action in actions:
            reactants = action["reactants"]
            if not reactants:
                continue
            if any(reactant in ancestor_set for reactant in reactants):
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
            new_state.cost = current.cost - math.log(max(float(action["prior"]), 1e-8))

            signature = unresolved_signature(new_state)
            prev_best = best_seen_cost.get(signature)
            if prev_best is not None and new_state.cost >= prev_best - 1e-8:
                continue
            best_seen_cost[signature] = new_state.cost

            heappush(
                queue,
                QueueItem(priority=new_state.cost, tie_breaker=next(push_counter), state=new_state),
            )

        if len(queue) > max_frontier:
            queue = sorted(queue)[:max_frontier]

    routes = solved_routes
    solved = bool(routes)
    if not routes and best_partial is not None:
        routes = [state_to_route_tree(best_partial)]

    stats = {
        "target": target_smiles,
        "solved": solved,
        "n_routes": len(routes),
        "expansions": expansions,
        "frontier_remaining": len(queue),
        "cache_hits": expander.cache_hits,
        "cache_misses": expander.cache_misses,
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

    targets = load_targets(args.targets_file, args.start_index, args.max_targets)
    stock = load_stock(args.stock_file)
    expander = RetroBridgeExpander(args)

    all_routes: List[List[Dict[str, Any]]] = []
    stats_rows: List[Dict[str, Any]] = []

    for local_idx, target in enumerate(targets):
        routes, stats = search_target(
            target_smiles=target,
            stock=stock,
            expander=expander,
            max_depth=args.max_depth,
            max_expansions=args.max_expansions,
            max_routes=args.max_routes,
            max_frontier=args.max_frontier,
        )
        stats["target_index"] = args.start_index + local_idx
        all_routes.append(routes)
        stats_rows.append(stats)

        if (local_idx + 1) % 10 == 0:
            expander.flush_cache()

    expander.flush_cache()

    write_routes(args.output_json, all_routes)
    stats_df = pd.DataFrame(stats_rows)
    Path(args.output_stats).parent.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(args.output_stats, index=False)

    summary = {
        "method_label": args.method_label,
        "search_mode": args.search_mode,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "config": str(Path(args.config).resolve()),
        "targets_file": str(Path(args.targets_file).resolve()),
        "stock_file": str(Path(args.stock_file).resolve()),
        "n_targets": len(targets),
        "start_index": int(args.start_index),
        "n_samples": int(args.n_samples),
        "top_m": int(args.top_m),
        "max_depth": int(args.max_depth),
        "max_expansions": int(args.max_expansions),
        "max_routes": int(args.max_routes),
        "solved_targets": int(stats_df["solved"].sum()) if not stats_df.empty else 0,
        "solved_rate": float(stats_df["solved"].mean()) if not stats_df.empty else 0.0,
        "mean_expansions": float(stats_df["expansions"].mean()) if not stats_df.empty else 0.0,
        "cache_hits": int(expander.cache_hits),
        "cache_misses": int(expander.cache_misses),
        "valid_sample_count": int(expander.valid_sample_count),
        "invalid_sample_count": int(expander.invalid_sample_count),
        "failure_reason_counts": dict(expander.failure_counter),
    }
    Path(args.output_summary).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_summary, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
