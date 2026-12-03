#!/usr/bin/env python
"""
Sample the first N test examples from a checkpoint, with optional multi-GPU execution.
"""
import argparse
import math
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from rdkit import Chem
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader as GeoDataLoader
from tqdm import tqdm

from src.alignment.pca_utils import prepare_and_cache_embeddings
from src.analysis.rdkit_functions import build_molecule
from src.data.retrobridge_dataset import RetroBridgeDataModule, RetroBridgeDatasetInfos
from src.features.extra_features import ExtraFeatures
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.frameworks.markov_bridge import MarkovBridge
from src.frameworks.noise_schedule import PredefinedNoiseScheduleDiscrete, InterpolationTransition
from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
from src.metrics.sampling_metrics import SamplingMolecularMetrics
from src.utils import disable_rdkit_logging, set_deterministic
import pytorch_lightning as pl


def parse_device_list(devices: str):
    """Parse comma-separated GPU ids to a list of ints."""
    if devices is None:
        return []
    return [int(d.strip()) for d in devices.split(',') if d.strip()]


def infer_run_name_from_checkpoint(checkpoint_path: str) -> str:
    """Infer <run_name> from a checkpoint path.

    Expected layout:
      output/checkpoints/<run_name>/(top_1_accuracy|top_5_accuracy)/epoch=...*.ckpt
      output/checkpoints/<run_name>/last.ckpt
    """
    path = Path(checkpoint_path)
    parent = path.parent
    if path.name == "last.ckpt":
        return parent.name
    if parent.name in {"top_1_accuracy", "top_5_accuracy", "useful", "useful2"} and parent.parent.name:
        return parent.parent.name
    return parent.name


def resolve_sampling_output_dir(base_output_dir: str, checkpoint_path: str, layout: str) -> str:
    """Resolve final output dir for sampling artifacts."""
    if layout == "flat":
        return base_output_dir
    run_name = infer_run_name_from_checkpoint(checkpoint_path)
    checkpoint_name = Path(checkpoint_path).stem
    return os.path.join(base_output_dir, run_name, checkpoint_name)


def ensure_test_embeddings(emb_dir: str) -> torch.Tensor:
    cached_path = os.path.join(emb_dir, 'prod_64_test.pt')
    if os.path.exists(cached_path):
        return torch.load(cached_path, map_location='cpu')
    pca_path = os.path.join(emb_dir, 'pca_prod.pkl')
    raw_path = os.path.join(emb_dir, 'rxn_encoded_prod_uspto50k_test.pt')
    if not os.path.exists(pca_path):
        raise FileNotFoundError(
            f"Missing PCA model file '{pca_path}'. Run prepare_and_cache_embeddings before sampling.")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Missing raw product embeddings '{raw_path}'.")
    with open(pca_path, 'rb') as handle:
        pca_prod = pickle.load(handle)
    raw_embeddings = torch.load(raw_path, map_location='cpu').numpy()
    transformed = pca_prod.transform(raw_embeddings)
    norms = np.linalg.norm(transformed, axis=1, keepdims=True)
    transformed = transformed / (norms + 1e-8)
    tensor = torch.from_numpy(transformed).float()
    torch.save(tensor, cached_path)
    return tensor


def resolve_test_csv_path(args, data_root: str) -> str:
    test_csv = getattr(args, 'test_csv', None)
    if test_csv:
        return os.path.expandvars(os.path.expanduser(test_csv))
    return os.path.join(data_root, 'raw', 'uspto50k_test.csv')


def merge_sampling_config(args, parser, argv):
    """Merge YAML settings with parser defaults and explicit CLI overrides."""
    config_handle = args.config
    config_path = config_handle.name
    config = yaml.safe_load(config_handle) or {}
    config_handle.close()
    if not isinstance(config, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")

    merged = vars(args).copy()
    merged.update(config)

    option_dest = {
        option: action.dest
        for action in parser._actions
        for option in action.option_strings
    }
    explicit_keys = {
        option_dest[token.split('=', 1)[0]]
        for token in argv
        if token.split('=', 1)[0] in option_dest
    }
    for key in explicit_keys:
        merged[key] = getattr(args, key)

    merged['config'] = config_path
    return argparse.Namespace(**merged)


def create_model_from_args(args, config, dataset_infos, datamodule, extra_features, domain_features):
    """Create a model using the same setup as train.py."""

    experiment = f"{args.model}_{args.dataset}"
    chains_dir = os.path.join(args.logs, f'{args.dataset}_chains')
    graphs_dir = os.path.join(args.logs, f'{args.dataset}_graphs')
    checkpoints_dir = args.checkpoints
    os.makedirs(chains_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    if config['transition'] is None:
        noise_schedule = PredefinedNoiseScheduleDiscrete(
            noise_schedule=config['diffusion_noise_schedule'],
            timesteps=config['diffusion_steps']
        )
        transition = InterpolationTransition(
            x_classes=dataset_infos.output_dims['X'],
            e_classes=dataset_infos.output_dims['E'],
            y_classes=dataset_infos.output_dims['y']
        )
    else:
        transition = config['transition']

    train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)
    sampling_metrics = SamplingMolecularMetrics(
        dataset_infos, datamodule.train_smiles)

    visualization_tools = None

    model = MarkovBridge(
        experiment_name=experiment,
        chains_dir=chains_dir,
        graphs_dir=graphs_dir,
        checkpoints_dir=checkpoints_dir,
        diffusion_steps=config['diffusion_steps'],
        diffusion_noise_schedule=config['diffusion_noise_schedule'],
        transition=transition,
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        n_layers=config['n_layers'],
        hidden_mlp_dims=config['hidden_mlp_dims'],
        hidden_dims=config['hidden_dims'],
        lambda_train=config['lambda_train'],
        dataset_infos=dataset_infos,
        train_metrics=train_metrics,
        sampling_metrics=sampling_metrics,
        visualization_tools=visualization_tools,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=config['use_context'],
        log_every_steps=config['log_every_steps'],
        sample_every_val=config['sample_every_val'],
        samples_to_generate=config['samples_to_generate'],
        samples_to_save=config['samples_to_save'],
        samples_per_input=config['samples_per_input'],
        chains_to_save=config['chains_to_save'],
        number_chain_steps_to_save=config['number_chain_steps_to_save'],
        fix_product_nodes=config['fix_product_nodes'],
        node_alignment_layer=config.get('node_alignment_layer', 2),
        node_alignment_weight=config.get('node_alignment_weight', 0.5),
        node_alignment_dim=config.get('node_alignment_dim', 256),
        loss_type=config['loss_type'],
        use_continuous_y=config.get('use_continuous_y', False),
        y_embedding_dim=config.get('y_embedding_dim', None),
        embeddings_dir=getattr(args, 'embeddings_dir', config.get('embeddings_dir', 'embeddings')),
        align_y=config.get('align_y', False),
        align_y_weight=config.get('align_y_weight', 0.0),
        align_y_dim=config.get('align_y_dim', 64),
        align_y_prod_layer=config.get('align_y_prod_layer', 2),
        align_y_react_layer=config.get('align_y_react_layer', 4),
        align_y_final_w=config.get('align_y_final_w', 0.6),
    )

    return model


def run_sampling_job(args, torch_device, start_idx, end_idx, worker_suffix=None, worker_output=None):
    """Sample an index range on one device and write the results."""
    print(f"Using device {torch_device} for sample range [{start_idx}, {end_idx})")

    data_root = os.path.join(args.data, args.dataset)
    checkpoint_name = os.path.basename(args.checkpoint).replace('.ckpt', '')

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    suffix = worker_suffix if worker_suffix else None
    output_file = f'{checkpoint_name}_top{args.sample_limit}_{args.n_samples}samples'
    if suffix:
        output_file += f'_{suffix}'
    output_file += '.csv'
    output_path = worker_output or os.path.join(output_dir, output_file)

    print(f"Sampling results will be saved to: {output_path}")

    if isinstance(args.config, str):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        with open(args.config.name, 'r') as f:
            config = yaml.safe_load(f)

    print("Preparing the data module...")
    datamodule = RetroBridgeDataModule(
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        extra_nodes=args.extra_nodes,
        evaluation=False,
        swap=args.swap,
    )
    dataset_infos = RetroBridgeDatasetInfos(datamodule)

    extra_features = ExtraFeatures(config['extra_features'], dataset_infos)
    domain_features = ExtraMolecularFeatures(dataset_infos=dataset_infos)
    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=config['use_context'],
        y_embedding_dim=getattr(args, 'y_embedding_dim', None),
        embeddings_dir=args.embeddings_dir,
        checkpoint_path=args.checkpoint,
        use_continuous_y=getattr(args, 'use_continuous_y', False),
    )

    print(f"Output dims: {dataset_infos.output_dims}")

    print("Creating the model...")
    model = create_model_from_args(
        args, config, dataset_infos, datamodule, extra_features, domain_features)

    print("Loading checkpoint...")
    checkpoint = torch.load(args.checkpoint, map_location=torch_device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(torch_device)
    model.eval()

    if args.skip_alignment_score or getattr(model, "alignment_mlp2", None) is None:
        if (not args.skip_alignment_score) and getattr(model, "alignment_mlp2", None) is None:
            print("Warning: align_y is disabled; skipping alignment-score computation.")
        prod_embeddings = None
        alignment_mlp2 = None
    else:
        prod_embeddings = ensure_test_embeddings(args.embeddings_dir).to(torch_device)
        alignment_mlp2 = model.alignment_mlp2.to(torch_device)

    model.visualization_tools = None
    model.T = args.n_steps if args.n_steps is not None else config['diffusion_steps']

    worker_seed = args.sampling_seed + start_idx
    set_deterministic(worker_seed)

    test_csv_path = resolve_test_csv_path(args, data_root)
    print(f"Loading test data from: {test_csv_path}")
    test_df = pd.read_csv(test_csv_path)
    test_df = test_df.head(args.sample_limit)
    limit_end = min(end_idx, len(test_df))
    if start_idx >= limit_end:
        print(f"Sample range [{start_idx}, {end_idx}) is outside the available data; skipping.")
        return output_path

    print(f"This worker will process {limit_end - start_idx} test examples.")

    test_dataset = datamodule.test_dataloader().dataset
    subset_indices = list(range(start_idx, limit_end))
    subset = Subset(test_dataset, subset_indices)
    dataloader = GeoDataLoader(
        subset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    all_results = []

    for batch_idx, data in enumerate(tqdm(dataloader, desc=f"Batches [{start_idx},{limit_end})")):
        bs = len(data.batch.unique())
        sample_indices = data.idx.cpu()
        data = data.to(torch_device)

        for sample_idx in tqdm(range(args.n_samples), desc=f"Sampling batch {batch_idx + 1}", leave=False):
            outputs = model.sample_batch(
                data=data,
                batch_id=batch_idx,
                batch_size=bs,
                save_final=0,
                keep_chain=0,
                number_chain_steps_to_save=1,
                sample_idx=sample_idx,
                save_true_reactants=True,
                use_one_hot=args.use_one_hot,
            )
            pred_molecule_list, true_molecule_list, products_list, _, nlls, ells, trajectories = outputs
            final_y_reps = trajectories[:, 0, 1, :].detach()

            for mol_idx in range(bs):
                prod_idx = int(sample_indices[mol_idx])
                if prod_idx >= limit_end:
                    continue

                product_mol = build_molecule(
                    products_list[mol_idx][0],
                    products_list[mol_idx][1],
                    dataset_infos.atom_decoder
                )
                product_smi = Chem.MolToSmiles(product_mol)

                true_mol, true_n_dummy_atoms = build_molecule(
                    true_molecule_list[mol_idx][0],
                    true_molecule_list[mol_idx][1],
                    dataset_infos.atom_decoder,
                    return_n_dummy_atoms=True
                )
                true_smi = Chem.MolToSmiles(true_mol)

                pred_mol, n_dummy_atoms = build_molecule(
                    pred_molecule_list[mol_idx][0],
                    pred_molecule_list[mol_idx][1],
                    dataset_infos.atom_decoder,
                    return_n_dummy_atoms=True
                )
                pred_smi = Chem.MolToSmiles(pred_mol)

                if prod_embeddings is not None:
                    prod_emb = prod_embeddings[prod_idx].unsqueeze(0)
                    reactant_y_rep = final_y_reps[mol_idx].unsqueeze(
                        0).to(torch_device)
                    aligned_reactant_emb = F.normalize(
                        alignment_mlp2(reactant_y_rep), dim=-1, eps=1e-8)
                    similarity_score = F.cosine_similarity(
                        aligned_reactant_emb, prod_emb, dim=-1).item()
                else:
                    similarity_score = None

                row = test_df.iloc[prod_idx]
                result = {
                    'id': row['id'],
                    'class': row['class'],
                    'sample_idx': sample_idx,
                    'product': product_smi,
                    'pred': pred_smi,
                    'true': true_smi,
                    'score': similarity_score,
                    'true_n_atoms': RetroBridgeDatasetInfos.max_n_dummy_nodes - true_n_dummy_atoms,
                    'pred_n_atoms': RetroBridgeDatasetInfos.max_n_dummy_nodes - n_dummy_atoms,
                    'nll': nlls[mol_idx],
                    'ell': ells[mol_idx],
                }
                all_results.append(result)

        if all_results:
            df = pd.DataFrame(all_results)
            df.to_csv(output_path, index=False)
            print(f"Saved {len(all_results)} results to {output_path}")

    print(f"Sampling complete: generated {len(all_results)} samples.")
    print(f"Results saved to: {output_path}")
    return output_path


def dispatch_sampling(args):
    """Dispatch sampling across the requested devices and merge worker outputs."""
    args.output_dir = resolve_sampling_output_dir(
        args.output_dir,
        args.checkpoint,
        getattr(args, "output_layout", "run_checkpoint"),
    )
    data_root = os.path.join(args.data, args.dataset)
    test_csv_path = resolve_test_csv_path(args, data_root)
    print(f"Reading test CSV: {test_csv_path}")
    test_df = pd.read_csv(test_csv_path)
    test_df = test_df.head(args.sample_limit)
    total_items = len(test_df)
    if total_items == 0:
        raise RuntimeError("The test set is empty; sampling cannot proceed.")

    # Prepare embeddings in the parent process to avoid duplicate worker jobs.
    if args.prepare_embeddings:
        try:
            prepare_and_cache_embeddings(
                args.embeddings_dir, n_components=64, force_recompute=False)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Failed to prepare embeddings: {exc}. Ensure the embeddings directory contains the "
                "required raw Uni-RXN outputs or generate the rxn_encoded_* files during training."
            )

    if args.device != 'gpu':
        run_sampling_job(args, 'cpu', 0, total_items)
        return

    device_ids = parse_device_list(args.devices)
    if not device_ids:
        device_ids = list(range(torch.cuda.device_count()))
    if not device_ids:
        raise RuntimeError("No available GPU was detected.")

    total_items = min(total_items, args.sample_limit)
    chunk = math.ceil(total_items / len(device_ids))

    if len(device_ids) == 1 or chunk == total_items:
        torch_device = f'cuda:{device_ids[0]}'
        run_sampling_job(args, torch_device, 0, total_items)
        return

    mp.set_start_method('spawn', force=True)
    processes = []
    worker_outputs = []
    checkpoint_name = os.path.basename(args.checkpoint).replace('.ckpt', '')

    for rank, dev_id in enumerate(device_ids):
        start = rank * chunk
        end = min(total_items, (rank + 1) * chunk)
        if start >= end:
            continue
        suffix = f'gpu{dev_id}'
        output_file = f'{checkpoint_name}_top{args.sample_limit}_{args.n_samples}samples_{suffix}.csv'
        output_path = os.path.join(args.output_dir, output_file)
        worker_outputs.append(output_path)
        p = mp.Process(
            target=run_sampling_job,
            args=(args, f'cuda:{dev_id}', start, end, suffix, output_path),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    failed_workers = [f"{p.name} (exit code {p.exitcode})" for p in processes if p.exitcode != 0]
    if failed_workers:
        raise RuntimeError(f"Sampling workers failed: {', '.join(failed_workers)}")

    merged = []
    missing_outputs = []
    for path in worker_outputs:
        if os.path.exists(path):
            merged.append(pd.read_csv(path))
        else:
            missing_outputs.append(path)

    if missing_outputs:
        raise FileNotFoundError(f"Missing worker output files: {missing_outputs}")

    if merged:
        final_df = pd.concat(merged, ignore_index=True)
        final_path = os.path.join(
            args.output_dir,
            f"{checkpoint_name}_top{args.sample_limit}_{args.n_samples}samples.csv"
        )
        final_df.to_csv(final_path, index=False)
        print(f"Merged results saved to: {final_path}")
    else:
        print("No worker output was found; results could not be merged.")


if __name__ == '__main__':
    disable_rdkit_logging()
    parser = argparse.ArgumentParser(description='Sample test examples from a checkpoint')

    # Configuration
    parser.add_argument('--config', type=argparse.FileType(mode='r'), required=True,
                        help='Path to the configuration file')

    # Core paths and identifiers
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to the checkpoint file')
    parser.add_argument('--output_dir', type=str, default='../output/sampling_results',
                        help='Base output directory')
    parser.add_argument(
        '--output_layout',
        type=str,
        default='run_checkpoint',
        choices=['run_checkpoint', 'flat'],
        help='Output layout under --output_dir.',
    )
    parser.add_argument('--data', type=str, default='datasets',
                        help='Dataset root directory')
    parser.add_argument('--dataset', type=str, default='uspto50k',
                        help='Dataset name')
    parser.add_argument('--test_csv', type=str, default=None,
                        help='Optional test CSV path overriding <data>/<dataset>/<dataset>_test.csv')
    parser.add_argument('--model', type=str, default='RetroBridge',
                        help='Model name')
    parser.add_argument('--logs', type=str, default='../output/logs',
                        help='Log directory')
    parser.add_argument('--checkpoints', type=str, default='../output/checkpoints',
                        help='Checkpoint directory')
    parser.add_argument('--embeddings_dir', type=str, default='embeddings',
                        help='Embedding directory')

    # Model options
    parser.add_argument('--extra_nodes', type=int, default=10,
                        help='Number of extra dummy nodes')
    parser.add_argument('--swap', action='store_true',
                        help='Swap products and reactants')
    parser.add_argument('--use_one_hot', action='store_true',
                        help='Use one-hot encoding')

    # Sampling options
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Number of samples per test example')
    parser.add_argument('--n_steps', type=int, default=None,
                        help='Number of diffusion steps')
    parser.add_argument('--sampling_seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--sample_limit', type=int, default=500,
                        help='Maximum number of test examples to sample')
    parser.add_argument('--prepare_embeddings', action='store_true', default=False,
                        help='Prepare and cache embeddings before sampling; disabled by default')
    parser.add_argument('--skip_alignment_score', action='store_true', default=False,
                        help='Skip product-reactant alignment scores and their PCA/CLS dependencies')

    # Runtime options
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of DataLoader workers')
    parser.add_argument('--device', type=str, default='gpu', choices=['cpu', 'gpu'],
                        help='Execution device')
    parser.add_argument('--devices', type=str, default='',
                        help='Comma-separated GPU ids, e.g. "0,1,2,3"; empty uses all visible GPUs')

    args = merge_sampling_config(parser.parse_args(), parser, sys.argv[1:])

    dispatch_sampling(args)
