#!/usr/bin/env python
"""
Extract RetroBridge node representations at t=0, 350, and 500 from a selected
Transformer layer on the validation split for downstream t-SNE analysis.

The --layer option supports layers 2, 3, and 4. Labels are atom-type indices;
only C, N, and O atoms are retained by default, and the output "class" field
stores the corresponding atom-type index.
"""
import argparse
import os
import random
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader as GeoDataLoader
from tqdm import tqdm

from src.features.extra_features import ExtraFeatures
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.frameworks import diffusion_utils
from src.frameworks.markov_bridge import MarkovBridge
from src.frameworks.noise_schedule import PredefinedNoiseScheduleDiscrete, InterpolationTransition
from src.data.retrobridge_dataset import RetroBridgeDataModule, RetroBridgeDatasetInfos
from src.data import utils
from src.utils import set_deterministic


def parse_args():
    parser = argparse.ArgumentParser(description="Extract REPA node representations at t=0, 350, and 500")
    parser.add_argument("--config", type=str, required=True, help="Path to the configuration file")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the REPA checkpoint")
    parser.add_argument("--data_root", type=str, default="data/uspto50k", help="Dataset root directory")
    parser.add_argument("--n_per_class", type=int, default=100,
                        help="Number of validation samples per reaction class")
    parser.add_argument("--batch_size", type=int, default=32, help="DataLoader batch size")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default="embeddings/tsne_nodes/repa_layer4_t0_t350_t500.pt",
                        help="Output path for extracted features")
    parser.add_argument("--layer", type=int, default=4, choices=[2, 3, 4],
                        help="Transformer layer from which to extract node representations")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_model(config: Dict, dataset_infos, datamodule, extra_features, domain_features, device: str):
    transition = InterpolationTransition(
        x_classes=dataset_infos.output_dims["X"],
        e_classes=dataset_infos.output_dims["E"],
        y_classes=dataset_infos.output_dims["y"],
    )
    noise_schedule = PredefinedNoiseScheduleDiscrete(
        noise_schedule=config["diffusion_noise_schedule"],
        timesteps=config["diffusion_steps"],
    )

    model = MarkovBridge(
        experiment_name=f"{config['experiment_name']}_extract",
        chains_dir=config["logs"],
        graphs_dir=config["logs"],
        checkpoints_dir=config["checkpoints"],
        diffusion_steps=config["diffusion_steps"],
        diffusion_noise_schedule=config["diffusion_noise_schedule"],
        transition=transition,
        lr=config["lr"],
        weight_decay=config["weight_decay"],
        n_layers=config["n_layers"],
        hidden_mlp_dims=config["hidden_mlp_dims"],
        hidden_dims=config["hidden_dims"],
        lambda_train=config["lambda_train"],
        dataset_infos=dataset_infos,
        train_metrics=None,
        sampling_metrics=None,
        visualization_tools=None,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=config["use_context"],
        log_every_steps=config["log_every_steps"],
        sample_every_val=config["sample_every_val"],
        samples_to_generate=config["samples_to_generate"],
        samples_to_save=config["samples_to_save"],
        samples_per_input=config["samples_per_input"],
        chains_to_save=config["chains_to_save"],
        number_chain_steps_to_save=config["number_chain_steps_to_save"],
        fix_product_nodes=config.get("fix_product_nodes", False),
        node_alignment_layer=config.get("node_alignment_layer", 4),
        loss_type=config.get("loss_type", "cross_entropy"),
        embeddings_dir=config.get("embeddings_dir", "embeddings"),
    )
    model.noise_schedule = noise_schedule
    model.transition_model = transition
    model = model.to(device)
    return model


@torch.no_grad()
def sample_fixed_t(model: MarkovBridge, product, reactants, node_mask, t_int: int):
    device = product.X.device
    t_int_tensor = torch.full((product.X.size(0), 1), float(t_int), device=device)
    t_float = t_int_tensor / model.T

    beta_t = model.noise_schedule(t_normalized=t_float)
    alpha_t_bar = model.noise_schedule.get_alpha_bar(t_normalized=t_float)

    Qtb = model.transition_model.get_Qt_bar(
        alpha_bar_t=alpha_t_bar,
        X_T=reactants.X,
        E_T=reactants.E,
        y_T=reactants.y,
        node_mask=node_mask,
        device=device,
    )
    probX = (product.X.unsqueeze(-2) @ Qtb.X).squeeze(-2)
    probE = (product.E.unsqueeze(-2) @ Qtb.E).squeeze(-2)
    sampled_t = diffusion_utils.sample_discrete_features(probX=probX, probE=probE, node_mask=node_mask)

    X_t = F.one_hot(sampled_t.X, num_classes=model.Xdim_output)
    E_t = F.one_hot(sampled_t.E, num_classes=model.Edim_output)

    return {
        "X_t": X_t,
        "E_t": E_t,
        "y_t": reactants.y,
        "t": t_float,
        "node_mask": node_mask,
    }


def collect_nodes(layer_x: torch.Tensor, node_mask: torch.Tensor, dummy_mask: torch.Tensor,
                  atom_types: torch.Tensor, target_atom_idx: torch.Tensor,
                  sample_ids: torch.Tensor, bucket: Dict[str, List[torch.Tensor]]):
    """Collect valid batch nodes whose atom types are in target_atom_idx."""
    layer_cpu = layer_x.detach().cpu()
    mask_cpu = node_mask.detach().cpu().bool()
    dummy_cpu = dummy_mask.detach().cpu().bool()
    atom_cpu = atom_types.detach().cpu().long()
    sample_cpu = sample_ids.detach().cpu().long()

    for i in range(layer_cpu.shape[0]):
        type_mask = None
        for t_idx in target_atom_idx:
            cur = (atom_cpu[i] == int(t_idx))
            type_mask = cur if type_mask is None else (type_mask | cur)
        if type_mask is None:
            continue
        valid = mask_cpu[i] & (~dummy_cpu[i]) & type_mask
        if not valid.any():
            continue
        feats = layer_cpu[i][valid]
        atom_labels = atom_cpu[i][valid]
        node_indices = torch.nonzero(valid, as_tuple=False).view(-1)

        bucket["features"].append(feats)
        bucket["class"].append(atom_labels)
        bucket["sample_idx"].append(torch.full((feats.shape[0],), int(sample_cpu[i]), dtype=torch.long))
        bucket["node_idx"].append(node_indices.long())


def forward_and_collect(model: MarkovBridge, noisy_data: Dict, context, node_mask: torch.Tensor,
                        atom_types: torch.Tensor, target_atom_idx: torch.Tensor,
                        sample_ids: torch.Tensor, bucket: Dict[str, List[torch.Tensor]],
                        layer_idx: int):
    extra_data = model.compute_extra_data(noisy_data, context=context, condition_on_t=True)
    _, intermediates = model.forward(noisy_data, extra_data, node_mask, return_intermediate_outputs=True)
    layer_key = f"layer_{layer_idx}_X"
    if layer_key not in intermediates:
        raise RuntimeError(f"Intermediate output {layer_key} was not found; node features cannot be exported.")
    layer_x = intermediates[layer_key]
    dummy_mask = noisy_data["X_t"][..., -1] > 0.5
    collect_nodes(layer_x, node_mask, dummy_mask, atom_types, target_atom_idx, sample_ids, bucket)


def main():
    args = parse_args()
    set_deterministic(args.seed)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    config = load_config(args.config)
    device = torch.device(args.device)

    print("Preparing the dataset and data module...")
    datamodule = RetroBridgeDataModule(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        extra_nodes=config.get("extra_nodes", True),
        evaluation=True,
        swap=config.get("swap", False),
    )
    dataset_infos = RetroBridgeDatasetInfos(datamodule)
    extra_features = ExtraFeatures(config["extra_features"], dataset_infos)
    domain_features = ExtraMolecularFeatures(dataset_infos=dataset_infos)
    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=config["use_context"],
        y_embedding_dim=config.get("y_embedding_dim", None),
        embeddings_dir=config.get("embeddings_dir", "embeddings"),
        checkpoint_path=args.checkpoint,
        use_continuous_y=config.get("use_continuous_y", False),
    )

    print("Creating and loading the model...")
    model = build_model(config, dataset_infos, datamodule, extra_features, domain_features, device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state_dict = ckpt["state_dict"]
    filtered = {k: v for k, v in state_dict.items() if not k.startswith("sampling_metrics.")}
    removed_keys = sorted(set(state_dict.keys()) - set(filtered.keys()))
    if removed_keys:
        print(f"Ignoring {len(removed_keys)} unrelated weights such as sampling_metrics.*.")
    model.load_state_dict(filtered, strict=False)
    model.eval()

    # Randomly select n_per_class validation examples from each reaction class.
    val_csv = pd.read_csv(os.path.join(args.data_root, "raw", "uspto50k_val.csv"))
    class_col = val_csv["class"].values
    selected_indices: List[int] = []
    rng = random.Random(args.seed)
    for cls in sorted(np.unique(class_col)):
        cls_indices = [int(i) for i, c in enumerate(class_col) if c == cls]
        rng.shuffle(cls_indices)
        cls_pick = cls_indices[: args.n_per_class]
        selected_indices.extend(cls_pick)
    selected_indices = sorted(selected_indices)
    print(f"Selected {len(selected_indices)} validation samples ({args.n_per_class} per class).")

    val_dataset = datamodule.dataloaders["val"].dataset
    dataset_ids = val_dataset.data.idx.view(-1).cpu().numpy()
    id2pos = {int(v): i for i, v in enumerate(dataset_ids)}
    matched_positions: List[int] = []
    missing_ids: List[int] = []
    for cid in selected_indices:
        pos = id2pos.get(int(cid))
        if pos is None:
            missing_ids.append(int(cid))
        else:
            matched_positions.append(pos)
    if missing_ids:
        print(
            f"Warning: {len(missing_ids)} selected samples are missing from the processed dataset "
            f"and will be skipped. First missing id: {missing_ids[0]}."
        )
    if not matched_positions:
        raise RuntimeError("None of the selected validation samples exist in the processed dataset.")
    subset = Subset(val_dataset, matched_positions)
    loader = GeoDataLoader(
        subset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    # Map atom symbols with dataset_infos.atom_encoder.
    target_atom_idx = torch.tensor(
        [dataset_infos.atom_encoder['N'], dataset_infos.atom_encoder['C'], dataset_infos.atom_encoder['O']],
        device=device,
    )

    buckets = {
        "t0": {"features": [], "class": [], "sample_idx": [], "node_idx": []},
        "t350": {"features": [], "class": [], "sample_idx": [], "node_idx": []},
        "t500": {"features": [], "class": [], "sample_idx": [], "node_idx": []},
    }
    layer_idx = args.layer

    print("Extracting node representations at t=0, 350, and 500...")
    for batch in tqdm(loader, desc="Val batches"):
        batch = batch.to(device)

        sample_ids = batch.idx

        reactants, r_mask = utils.to_dense(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        product, p_mask = utils.to_dense(batch.p_x, batch.p_edge_index, batch.p_edge_attr, batch.batch)
        reactants = reactants.mask(r_mask)
        product = product.mask(p_mask)
        node_mask = p_mask
        atom_types = torch.argmax(reactants.X, dim=-1)  # (bs, n)

        noisy_t0 = {
            "X_t": reactants.X,
            "E_t": reactants.E,
            "y_t": reactants.y,
            "t": torch.zeros((reactants.X.size(0), 1), device=device),
            "node_mask": node_mask,
        }
        forward_and_collect(model, noisy_t0, context=product, node_mask=node_mask,
                            atom_types=atom_types, target_atom_idx=target_atom_idx,
                            sample_ids=sample_ids, bucket=buckets["t0"],
                            layer_idx=layer_idx)

        noisy_t500 = {
            "X_t": product.X,
            "E_t": product.E,
            "y_t": product.y,
            "t": torch.ones((product.X.size(0), 1), device=device),
            "node_mask": node_mask,
        }
        forward_and_collect(model, noisy_t500, context=product, node_mask=node_mask,
                            atom_types=atom_types, target_atom_idx=target_atom_idx,
                            sample_ids=sample_ids, bucket=buckets["t500"],
                            layer_idx=layer_idx)

        noisy_t350 = sample_fixed_t(model, product, reactants, node_mask, t_int=350)
        forward_and_collect(model, noisy_t350, context=product, node_mask=node_mask,
                            atom_types=atom_types, target_atom_idx=target_atom_idx,
                            sample_ids=sample_ids, bucket=buckets["t350"],
                            layer_idx=layer_idx)

    print("Concatenating and saving extracted features...")
    output = {}
    for key, val in buckets.items():
        output[key] = {
            "features": torch.cat(val["features"], dim=0) if val["features"] else torch.empty(0, model.hparams.hidden_dims["dx"]),
            "class": torch.cat(val["class"], dim=0) if val["class"] else torch.empty(0, dtype=torch.long),
            "sample_idx": torch.cat(val["sample_idx"], dim=0) if val["sample_idx"] else torch.empty(0, dtype=torch.long),
            "node_idx": torch.cat(val["node_idx"], dim=0) if val["node_idx"] else torch.empty(0, dtype=torch.long),
        }
        print(f"{key}: {output[key]['features'].shape[0]} nodes")

    torch.save(output, args.output)
    print(f"Saved features to {args.output}")


if __name__ == "__main__":
    main()
