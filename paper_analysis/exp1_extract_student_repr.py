#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch_geometric.utils import to_dense_batch


def parse_int_list(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract graph-level y states and node-level X states for experiment 1."
    )
    parser.add_argument("--repo-root", required=True, help="Target repo root on the remote server.")
    parser.add_argument("--checkpoint", required=True, help="Lightning checkpoint path.")
    parser.add_argument("--config", required=True, help="Config yaml path.")
    parser.add_argument("--data-root", required=True, help="Dataset root, e.g. data/uspto50k.")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--layers", default="2,3,4", help="Comma-separated layer ids.")
    parser.add_argument(
        "--timesteps",
        default="350,400,450,500",
        help="Comma-separated denoising steps. Use 0 for clean reactants and T for pure product side.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, help="Output .pt path.")
    return parser.parse_args()


def add_repo_to_path(repo_root: Path) -> None:
    repo_root = repo_root.resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    os.chdir(repo_root)


def load_config(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_extra_features(config: Dict, dataset_infos):
    from src.features.extra_features import DummyExtraFeatures, ExtraFeatures

    extra_name = config.get("extra_features")
    extra_features = (
        ExtraFeatures(extra_name, dataset_info=dataset_infos)
        if extra_name is not None
        else DummyExtraFeatures()
    )

    try:
        from src.features.extra_features_molecular import ExtraMolecularFeatures
    except ImportError:
        ExtraMolecularFeatures = None

    if config.get("extra_molecular_features", False) and ExtraMolecularFeatures is not None:
        domain_features = ExtraMolecularFeatures(dataset_infos=dataset_infos)
    else:
        domain_features = DummyExtraFeatures()

    return extra_features, domain_features


def instantiate_model(args, config: Dict, output_path: Path, device: torch.device):
    from src.data.retrobridge_dataset import RetroBridgeDataModule, RetroBridgeDatasetInfos
    from src.frameworks.markov_bridge import MarkovBridge
    from src.metrics.sampling_metrics import SamplingMolecularMetrics

    try:
        from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
    except ImportError:
        from src.metrics.train_metrics import TrainMolecularMetricsDiscrete

    datamodule = RetroBridgeDataModule(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        extra_nodes=config.get("extra_nodes", True),
        evaluation=False,
        swap=config.get("swap", False),
    )
    dataset_infos = RetroBridgeDatasetInfos(datamodule)
    extra_features, domain_features = build_extra_features(config, dataset_infos)
    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=config.get("use_context", False),
    )
    train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)
    sampling_metrics = SamplingMolecularMetrics(dataset_infos, datamodule.train_smiles)

    runtime_root = output_path.parent / "_runtime" / Path(args.repo_root).name
    (runtime_root / "chains").mkdir(parents=True, exist_ok=True)
    (runtime_root / "graphs").mkdir(parents=True, exist_ok=True)
    (runtime_root / "checkpoints").mkdir(parents=True, exist_ok=True)

    model_kwargs = {
        "experiment_name": "exp1_extract",
        "chains_dir": str((runtime_root / "chains").resolve()),
        "graphs_dir": str((runtime_root / "graphs").resolve()),
        "checkpoints_dir": str((runtime_root / "checkpoints").resolve()),
        "diffusion_steps": config["diffusion_steps"],
        "diffusion_noise_schedule": config["diffusion_noise_schedule"],
        "transition": config["transition"],
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "n_layers": config["n_layers"],
        "hidden_mlp_dims": config["hidden_mlp_dims"],
        "hidden_dims": config["hidden_dims"],
        "lambda_train": config["lambda_train"],
        "dataset_infos": dataset_infos,
        "train_metrics": train_metrics,
        "sampling_metrics": sampling_metrics,
        "visualization_tools": None,
        "extra_features": extra_features,
        "domain_features": domain_features,
        "use_context": config.get("use_context", False),
        "log_every_steps": config.get("log_every_steps", 50),
        "sample_every_val": config.get("sample_every_val", 1),
        "samples_to_generate": config.get("samples_to_generate", 0),
        "samples_to_save": config.get("samples_to_save", 0),
        "samples_per_input": config.get("samples_per_input", 1),
        "chains_to_save": config.get("chains_to_save", 0),
        "number_chain_steps_to_save": config.get("number_chain_steps_to_save", 1),
    }

    signature = inspect.signature(MarkovBridge.__init__)
    optional_keys = {
        "fix_product_nodes": config.get("fix_product_nodes", False),
        "node_alignment_layer": config.get("node_alignment_layer", 2),
        "loss_type": config.get("loss_type", "cross_entropy"),
        "embeddings_dir": config.get("embeddings_dir", "embeddings"),
    }
    for key, value in optional_keys.items():
        if key in signature.parameters:
            model_kwargs[key] = value

    model = MarkovBridge(**model_kwargs)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    ignored_prefixes = (
        "train_metrics.",
        "train_loss.",
        "val_loss.",
        "sampling_metrics.",
    )
    relevant_missing = [key for key in missing_keys if not key.startswith(ignored_prefixes)]
    relevant_unexpected = [key for key in unexpected_keys if not key.startswith(ignored_prefixes)]
    if relevant_missing or relevant_unexpected:
        raise RuntimeError(
            "Checkpoint load mismatch.\n"
            f"Relevant missing keys: {relevant_missing[:20]}\n"
            f"Relevant unexpected keys: {relevant_unexpected[:20]}"
        )

    model.visualization_tools = None
    model.eval().to(device)
    return model, datamodule


def register_layer_hooks(model, layers: List[int]):
    x_cache: Dict[int, torch.Tensor] = {}
    y_cache: Dict[int, torch.Tensor] = {}
    handles = []

    tf_layers = list(model.model.tf_layers)
    for layer_idx in layers:
        module = tf_layers[layer_idx - 1]

        def hook(_, __, output, layer_idx=layer_idx):
            if not isinstance(output, tuple) or len(output) < 3:
                raise RuntimeError(f"Unexpected transformer layer output at layer {layer_idx}: {type(output)}")
            x_cache[layer_idx] = output[0].detach()
            y_cache[layer_idx] = output[2].detach()

        handles.append(module.register_forward_hook(hook))

    return x_cache, y_cache, handles


@torch.no_grad()
def sample_fixed_t(model, product, reactants, node_mask: torch.Tensor, t_int: int):
    from src.frameworks import diffusion_utils

    device = product.X.device
    t_int_tensor = torch.full((product.X.size(0), 1), float(t_int), device=device)
    t_float = t_int_tensor / model.T

    alpha_t_bar = model.noise_schedule.get_alpha_bar(t_normalized=t_float)
    qtb = model.transition_model.get_Qt_bar(
        alpha_bar_t=alpha_t_bar,
        X_T=reactants.X,
        E_T=reactants.E,
        y_T=reactants.y,
        node_mask=node_mask,
        device=device,
    )
    prob_x = (product.X.unsqueeze(-2) @ qtb.X).squeeze(-2)
    prob_e = (product.E.unsqueeze(-2) @ qtb.E).squeeze(-2)
    sampled_t = diffusion_utils.sample_discrete_features(probX=prob_x, probE=prob_e, node_mask=node_mask)

    x_t = F.one_hot(sampled_t.X, num_classes=model.Xdim_output)
    e_t = F.one_hot(sampled_t.E, num_classes=model.Edim_output)
    return {
        "X_t": x_t,
        "E_t": e_t,
        "y_t": reactants.y,
        "t": t_float,
        "node_mask": node_mask,
    }


def build_noisy_data(model, reactants, product, node_mask: torch.Tensor, t_int: int):
    batch_size = reactants.X.size(0)
    device = reactants.X.device
    if t_int == 0:
        return {
            "X_t": reactants.X,
            "E_t": reactants.E,
            "y_t": reactants.y,
            "t": torch.zeros((batch_size, 1), device=device),
            "node_mask": node_mask,
        }
    if t_int == int(model.T):
        return {
            "X_t": product.X,
            "E_t": product.E,
            "y_t": product.y,
            "t": torch.ones((batch_size, 1), device=device),
            "node_mask": node_mask,
        }
    return sample_fixed_t(model, product, reactants, node_mask, t_int=t_int)


def reorder_valid_nodes(
    layer_x_i: torch.Tensor,
    reactant_order_i: torch.Tensor,
    valid_mask_i: torch.Tensor,
    atom_types_i: torch.Tensor,
):
    valid_positions = torch.nonzero(valid_mask_i, as_tuple=False).view(-1)
    if valid_positions.numel() == 0:
        return torch.empty((0, layer_x_i.size(-1))), torch.empty((0,), dtype=torch.long)

    layer_valid = layer_x_i[valid_positions].detach().cpu()
    atom_valid = atom_types_i[valid_positions].detach().cpu()
    rdkit_order = reactant_order_i[valid_positions].detach().cpu().long()
    if (rdkit_order < 0).any():
        raise RuntimeError("Found negative RDKit indices in reactant_order.")

    sort_idx = torch.argsort(rdkit_order)
    return layer_valid[sort_idx], atom_valid[sort_idx]


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    add_repo_to_path(repo_root)

    from src.data import utils
    from src.utils import disable_rdkit_logging, set_deterministic

    disable_rdkit_logging()
    set_deterministic(args.seed)

    config = load_config(Path(args.config))
    device = torch.device(args.device)
    layers = parse_int_list(args.layers)
    timesteps = parse_int_list(args.timesteps)

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_csv = Path(args.data_root) / "raw" / f"uspto50k_{args.split}.csv"
    num_samples = len(pd.read_csv(raw_csv))

    model, datamodule = instantiate_model(args, config, output_path, device)
    dataloader = datamodule.val_dataloader() if args.split == "val" else datamodule.test_dataloader()

    x_cache, y_cache, hook_handles = register_layer_hooks(model, layers)
    forward_signature = inspect.signature(model.forward)

    graph_outputs = {layer: {t: [None] * num_samples for t in timesteps} for layer in layers}
    node_outputs = {layer: {t: [None] * num_samples for t in timesteps} for layer in layers}
    atom_types_out: List[torch.Tensor | None] = [None] * num_samples
    seen_indices = set()

    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)

            reactants, r_mask = utils.to_dense(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            product, p_mask = utils.to_dense(batch.p_x, batch.p_edge_index, batch.p_edge_attr, batch.batch)
            reactants = reactants.mask(r_mask)
            product = product.mask(p_mask)
            node_mask = p_mask
            sample_ids = [int(v) for v in batch.idx.detach().cpu().tolist()]
            duplicated = [idx for idx in sample_ids if idx in seen_indices]
            if duplicated:
                raise RuntimeError(f"Duplicated raw sample indices found: {duplicated[:10]}")
            seen_indices.update(sample_ids)
            atom_types = torch.argmax(reactants.X, dim=-1)
            dummy_mask = reactants.X[..., -1] > 0.5

            reactant_order_dense, _ = to_dense_batch(
                batch.reactant_order.view(-1, 1),
                batch.batch,
                fill_value=-1,
            )
            reactant_order_dense = reactant_order_dense.squeeze(-1)

            context = product if config.get("use_context", False) else None

            for t_int in timesteps:
                x_cache.clear()
                y_cache.clear()
                noisy_data = build_noisy_data(model, reactants, product, node_mask, t_int=t_int)
                extra_data = model.compute_extra_data(noisy_data, context=context, condition_on_t=True)
                if "return_intermediate_outputs" in forward_signature.parameters:
                    model.forward(noisy_data, extra_data, node_mask, return_intermediate_outputs=False)
                else:
                    model.forward(noisy_data, extra_data, node_mask)

                for layer in layers:
                    layer_x = x_cache.get(layer)
                    layer_y = y_cache.get(layer)
                    if layer_x is None:
                        raise RuntimeError(f"Layer-{layer} X state was not captured.")
                    if layer_y is None:
                        raise RuntimeError(f"Layer-{layer} y state was not captured.")

                    for batch_pos, sample_idx in enumerate(sample_ids):
                        graph_outputs[layer][t_int][sample_idx] = layer_y[batch_pos].detach().cpu()

                        valid_mask = node_mask[batch_pos] & (~dummy_mask[batch_pos])
                        reordered_x, reordered_types = reorder_valid_nodes(
                            layer_x[batch_pos],
                            reactant_order_dense[batch_pos],
                            valid_mask,
                            atom_types[batch_pos],
                        )
                        node_outputs[layer][t_int][sample_idx] = reordered_x
                        if atom_types_out[sample_idx] is None:
                            atom_types_out[sample_idx] = reordered_types

    for handle in hook_handles:
        handle.remove()

    valid_indices = sorted(seen_indices)
    if not valid_indices:
        raise RuntimeError("No valid samples were extracted.")

    stacked_graph = {}
    for layer in layers:
        stacked_graph[layer] = {}
        for t_int in timesteps:
            values = graph_outputs[layer][t_int]
            missing = [idx for idx in valid_indices if values[idx] is None]
            if missing:
                raise RuntimeError(
                    f"Missing graph states for layer={layer}, t={t_int}; first missing idx={missing[0]}"
                )
            stacked_graph[layer][t_int] = torch.stack([values[idx] for idx in valid_indices], dim=0)

    for idx in valid_indices:
        if atom_types_out[idx] is None:
            raise RuntimeError(f"Missing atom types for sample idx={idx}")

    stacked_nodes = {}
    for layer in layers:
        stacked_nodes[layer] = {}
        for t_int in timesteps:
            stacked_nodes[layer][t_int] = [node_outputs[layer][t_int][idx] for idx in valid_indices]

    payload = {
        "meta": {
            "repo_root": str(repo_root),
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "config": str(Path(args.config).resolve()),
            "data_root": str(Path(args.data_root).resolve()),
            "split": args.split,
            "layers": layers,
            "timesteps": timesteps,
            "num_raw_samples": num_samples,
            "num_valid_samples": len(valid_indices),
            "valid_indices": valid_indices,
            "device": str(device),
        },
        "graph_y": stacked_graph,
        "node_x": stacked_nodes,
        "atom_types": [atom_types_out[idx] for idx in valid_indices],
    }
    torch.save(payload, output_path)
    print(
        json.dumps(
            {
                "saved_to": str(output_path),
                "num_raw_samples": num_samples,
                "num_valid_samples": len(valid_indices),
                "timesteps": timesteps,
            }
        )
    )


if __name__ == "__main__":
    main()
