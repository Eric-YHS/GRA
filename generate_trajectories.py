import argparse
import copy
import os
from typing import Dict, List, Optional

import torch
import torch.multiprocessing as mp
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader as GeoDataLoader
from tqdm import tqdm
from rdkit import Chem

from src.utils import disable_rdkit_logging, parse_yaml_config, set_deterministic
from src.analysis.rdkit_functions import build_molecule
from src.frameworks.markov_bridge import MarkovBridge
from src.data.retrobridge_dataset import RetroBridgeDataModule, RetroBridgeDatasetInfos
from src.features.extra_features import DummyExtraFeatures, ExtraFeatures
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.metrics.molecular_metrics_discrete import DummyTrainMolecularMetricsDiscrete
from src.metrics.sampling_metrics import DummySamplingMolecularMetrics


def prepare_runtime_args(args):
    config_args = parse_yaml_config(
        argparse.Namespace(config=open(args.config, 'r')))
    for key, value in vars(args).items():
        if value is not None:
            setattr(config_args, key, value)
        elif not hasattr(config_args, key):
            setattr(config_args, key, value)
    return config_args


def create_datamodule(args):
    datamodule = RetroBridgeDataModule(
        data_root=os.path.join(args.data, args.dataset),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        extra_nodes=args.extra_nodes,
        evaluation=True,
        swap=args.swap,
    )
    dataset_infos = RetroBridgeDatasetInfos(datamodule)

    extra_features = ExtraFeatures(
        args.extra_features, dataset_info=dataset_infos) if args.extra_features is not None else DummyExtraFeatures()
    domain_features = ExtraMolecularFeatures(
        dataset_infos=dataset_infos) if args.extra_molecular_features else DummyExtraFeatures()

    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=args.use_context,
        embeddings_dir=getattr(args, 'embeddings_dir', 'embeddings'),
        checkpoint_path=getattr(args, 'checkpoint', None),
        use_continuous_y=getattr(args, 'use_continuous_y', False),
    )

    args.extra_features = extra_features
    args.domain_features = domain_features

    return datamodule, dataset_infos


def build_model(args, dataset_infos, datamodule):
    model_kwargs = {
        'chains_dir': os.path.join(args.logs, 'chains'),
        'graphs_dir': os.path.join(args.logs, 'graphs'),
        'checkpoints_dir': args.checkpoints,
        'transition': getattr(args, 'transition', None),
        'dataset_infos': dataset_infos,
        'train_metrics': DummyTrainMolecularMetricsDiscrete(),
        'sampling_metrics': DummySamplingMolecularMetrics(),
        'visualization_tools': None,
        'extra_features': args.extra_features,
        'domain_features': args.domain_features,
        'log_every_steps': getattr(args, 'log_every_steps', None),
        'sample_every_val': getattr(args, 'sample_every_val', None),
        'samples_to_generate': getattr(args, 'samples_to_generate', None),
        'samples_to_save': getattr(args, 'samples_to_save', None),
        'samples_per_input': getattr(args, 'samples_per_input', None),
        'chains_to_save': getattr(args, 'chains_to_save', None),
        'number_chain_steps_to_save': getattr(args, 'number_chain_steps_to_save', 1),
    }

    model = MarkovBridge.load_from_checkpoint(
        args.checkpoint, map_location=args.torch_device, strict=False, **model_kwargs
    )
    model.eval().to(args.torch_device)
    if args.n_steps:
        model.T = args.n_steps
    return model


def run_sampling(
    args,
    subset_indices: Optional[List[int]] = None,
    max_items: Optional[int] = None,
    rank: int = 0,
    disable_progress: bool = False,
):
    set_deterministic(args.sampling_seed)

    datamodule, dataset_infos = create_datamodule(args)
    base_loader = datamodule.test_dataloader(
    ) if args.mode == 'test' else datamodule.val_dataloader()
    dataset = base_loader.dataset
    if subset_indices is not None:
        dataset = Subset(dataset, subset_indices)

    dataloader = GeoDataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=base_loader.collate_fn,
    )

    if args.torch_device.type == 'cuda':
        torch.cuda.set_device(args.torch_device)

    model = build_model(args, dataset_infos, datamodule)

    group_size = args.n_samples
    max_batches = getattr(args, 'limit_batches', None)
    results_list = []
    written = 0

    progress_desc = 'Generating trajectories' if rank == 0 else f'Rank {rank}: generating trajectories'

    for batch_idx, data in enumerate(tqdm(dataloader, desc=progress_desc, disable=disable_progress)):
        if max_batches is not None and batch_idx >= max_batches:
            break

        data = data.to(args.torch_device)
        bs = len(data.batch.unique())

        batch_mol_samples = [[] for _ in range(bs)]
        batch_traj_samples = [[] for _ in range(bs)]
        batch_node_repr_samples = [[] for _ in range(bs)] if args.save_node_repr else None

        for sample_idx in range(group_size):
            outputs = model.sample_batch(
                data=data,
                batch_id=batch_idx,
                batch_size=bs,
                keep_chain=0,
                number_chain_steps_to_save=1,
                save_final=0,
                sample_idx=sample_idx,
                save_true_reactants=True,
                use_one_hot=False,
                return_node_repr=args.save_node_repr,
            )
            if args.save_node_repr:
                pred_molecule_list, true_molecule_list, products_list, _, _, _, trajectories, node_reprs = outputs
            else:
                pred_molecule_list, true_molecule_list, products_list, _, _, _, trajectories = outputs

            for mol_idx in range(bs):
                batch_mol_samples[mol_idx].append(pred_molecule_list[mol_idx])
                batch_traj_samples[mol_idx].append(
                    trajectories[mol_idx].detach().cpu())
                if args.save_node_repr:
                    batch_node_repr_samples[mol_idx].append(
                        node_reprs[mol_idx].detach().cpu())

            if sample_idx == 0:
                ground_truth = true_molecule_list
                input_products = products_list

        original_indices = data.idx.cpu().tolist()

        bs_to_write = bs
        if max_items is not None:
            remaining = max(0, max_items - written)
            if remaining == 0:
                break
            bs_to_write = min(bs, remaining)

        for mol_idx in range(bs_to_write):
            true_mol_data = ground_truth[mol_idx]
            product_mol_data = input_products[mol_idx]

            true_mol_rdkit, _ = build_molecule(
                true_mol_data[0], true_mol_data[1], dataset_infos.atom_decoder, return_n_dummy_atoms=True
            )
            true_smi = Chem.MolToSmiles(
                true_mol_rdkit) if true_mol_rdkit else 'INVALID'

            product_mol_rdkit = build_molecule(
                product_mol_data[0], product_mol_data[1], dataset_infos.atom_decoder
            )
            product_smi = Chem.MolToSmiles(
                product_mol_rdkit) if product_mol_rdkit else 'INVALID'

            samples = []
            for sample_idx in range(group_size):
                pred_mol_data = batch_mol_samples[mol_idx][sample_idx]
                pred_mol_rdkit, _ = build_molecule(
                    pred_mol_data[0], pred_mol_data[1], dataset_infos.atom_decoder, return_n_dummy_atoms=True
                )
                pred_smi = Chem.MolToSmiles(
                    pred_mol_rdkit) if pred_mol_rdkit else 'INVALID'
                sample_entry = {
                    'predicted_reactant_smiles': pred_smi,
                    'trajectory': batch_traj_samples[mol_idx][sample_idx],
                }
                if args.save_node_repr:
                    sample_entry['node_repr'] = batch_node_repr_samples[mol_idx][sample_idx]
                samples.append(sample_entry)

            results_list.append({
                'original_index': original_indices[mol_idx],
                'product_smiles': product_smi,
                'true_reactant_smiles': true_smi,
                'samples': samples,
            })
            written += 1

        if max_items is not None and written >= max_items:
            break

    return results_list


def worker_entry(rank: int, base_args, indices: List[int], shared_results):
    worker_args = copy.deepcopy(base_args)
    if torch.cuda.is_available():
        worker_args.device = f'cuda:{rank}'
    else:
        worker_args.device = base_args.device
    worker_args.torch_device = torch.device(worker_args.device)
    worker_args.sampling_seed = base_args.sampling_seed + rank

    results = run_sampling(
        worker_args,
        subset_indices=indices,
        max_items=None,
        rank=rank,
        disable_progress=(rank != 0),
    )
    shared_results.extend(results)


def merge_and_save(results: List[Dict], output_path: str):
    results_sorted = sorted(results, key=lambda x: x['original_index'])
    for entry in results_sorted:
        entry.pop('original_index', None)
    torch.save(results_sorted, output_path)
    print(f'Saved {len(results_sorted)} trajectory entries to {output_path}')


def determine_indices(args, world_size: int) -> List[int]:
    temp_args = copy.deepcopy(args)
    temp_args.device = 'cpu'
    temp_args.torch_device = torch.device('cpu')
    datamodule, _ = create_datamodule(temp_args)
    base_loader = datamodule.test_dataloader(
    ) if temp_args.mode == 'test' else datamodule.val_dataloader()
    dataset = base_loader.dataset
    total_indices = list(range(len(dataset)))
    if args.limit_items is not None:
        total_indices = total_indices[:args.limit_items]
    return total_indices


def main(raw_args):
    args = prepare_runtime_args(raw_args)

    checkpoint_name = os.path.basename(args.checkpoint).replace('.ckpt', '')
    os.makedirs(args.output_dir, exist_ok=True)
    output_filename = f"{checkpoint_name}_mode={args.mode}_n={args.n_samples}_seed={args.sampling_seed}_trajectories.pt"
    output_path = os.path.join(args.output_dir, output_filename)

    if args.limit_batches is not None and args.num_devices > 1:
        raise ValueError(
            'limit_batches is not supported when using multi-device execution.')

    if args.num_devices > 1 and torch.cuda.is_available():
        available = min(args.num_devices, torch.cuda.device_count())
        all_indices = determine_indices(args, available)
        if not all_indices:
            torch.save([], output_path)
            print('No trajectories to generate. Saved empty list.')
            return

        available = min(available, len(all_indices))
        index_chunks = [all_indices[i::available] for i in range(available)]

        ctx = mp.get_context('spawn')
        manager = ctx.Manager()
        shared_results = manager.list()
        processes = []

        for rank in range(available):
            worker_args = copy.deepcopy(args)
            p = ctx.Process(target=worker_entry, args=(
                rank, worker_args, index_chunks[rank], shared_results))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        merge_and_save(list(shared_results), output_path)
        return

    args.torch_device = torch.device(args.device)
    set_deterministic(args.sampling_seed)
    results = run_sampling(args, subset_indices=None,
                           max_items=args.limit_items, rank=0, disable_progress=False)
    merge_and_save(results, output_path)


if __name__ == '__main__':
    disable_rdkit_logging()
    parser = argparse.ArgumentParser(
        description='Generate full latent trajectories during RetroBridge sampling.')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to the model checkpoint.')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to the base YAML config.')
    parser.add_argument('--output_dir', type=str, default='trajectory_data',
                        help='Directory to store trajectory files.')
    parser.add_argument('--data', type=str, default='data',
                        help='Root directory containing datasets.')
    parser.add_argument('--dataset', type=str,
                        default='uspto50k', help='Dataset name.')
    parser.add_argument('--logs', type=str, default='logs',
                        help='Directory for logs.')
    parser.add_argument('--checkpoints', type=str,
                        default='checkpoints', help='Directory for checkpoints.')
    parser.add_argument('--n_samples', type=int, default=10,
                        help='Number of samples per product.')
    parser.add_argument('--mode', type=str, default='test',
                        choices=['train', 'val', 'test'], help='Dataset split to sample.')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for sampling.')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of dataloader workers.')
    parser.add_argument('--n_steps', type=int, default=500,
                        help='Number of diffusion steps.')
    parser.add_argument('--sampling_seed', type=int,
                        default=42, help='Random seed used for sampling.')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available()
                        else 'cpu', help='Device for inference.')
    parser.add_argument('--num_devices', type=int, default=1,
                        help='Number of GPUs to use via parallel workers.')
    parser.add_argument('--extra_nodes', type=int, default=10)
    parser.add_argument('--swap', action='store_true')
    parser.add_argument('--use_context', action='store_true')
    parser.add_argument('--extra_features', default=None)
    parser.add_argument('--extra_molecular_features', action='store_true')
    parser.add_argument('--transition', default=None)
    parser.add_argument('--log_every_steps', type=int, default=None)
    parser.add_argument('--sample_every_val', type=int, default=None)
    parser.add_argument('--samples_to_generate', type=int, default=None)
    parser.add_argument('--samples_to_save', type=int, default=None)
    parser.add_argument('--samples_per_input', type=int, default=None)
    parser.add_argument('--chains_to_save', type=int, default=None)
    parser.add_argument('--number_chain_steps_to_save', type=int, default=1)
    parser.add_argument('--limit_batches', type=int, default=None)
    parser.add_argument('--limit_items', type=int, default=None)
    parser.add_argument('--save_node_repr', action='store_true',
                        help='Store node-level representations (aligned layer) for each sample in the trajectory .pt.')

    parsed_args = parser.parse_args()
    main(parsed_args)
