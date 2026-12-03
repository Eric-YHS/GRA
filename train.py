from pytorch_lightning import Trainer, callbacks, loggers
from src.frameworks.one_shot_model import OneShotModel
from src.frameworks.discrete_diffusion import DiscreteDiffusion
from src.frameworks.markov_bridge import MarkovBridge
from src.analysis.visualization import MolecularVisualization
from src.metrics.sampling_metrics import SamplingMolecularMetrics
from src.metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.features.extra_features import DummyExtraFeatures, ExtraFeatures
from src.data.retrobridge_dataset import RetroBridgeDataModule, RetroBridgeDatasetInfos
from src.utils import disable_rdkit_logging, parse_yaml_config, set_deterministic
import os
import argparse
import torch

from datetime import datetime
import re

# Enable Tensor Core acceleration where supported.
torch.set_float32_matmul_precision('medium')


def find_last_checkpoint(checkpoints_dir):
    """Return the latest available checkpoint, or None if no checkpoint exists.

    Search order:
      1. checkpoints_dir/last.ckpt
      2. Highest epoch under checkpoints_dir/top_5_accuracy
      3. Highest epoch under checkpoints_dir/top_1_accuracy
    """
    last_ckpt_path = os.path.join(checkpoints_dir, 'last.ckpt')
    if os.path.isfile(last_ckpt_path):
        return last_ckpt_path

    candidate_paths = []
    epoch_pattern = re.compile(r'epoch[=\-]?(\d+)')
    for subdir in ('top_5_accuracy', 'top_1_accuracy'):
        ckpt_dir = os.path.join(checkpoints_dir, subdir)
        if not os.path.isdir(ckpt_dir):
            continue
        for fname in os.listdir(ckpt_dir):
            if not fname.endswith('.ckpt'):
                continue
            match = epoch_pattern.search(fname)
            epoch = int(match.group(1)) if match else None
            full_path = os.path.join(ckpt_dir, fname)
            mtime = os.path.getmtime(full_path)
            candidate_paths.append((epoch, mtime, full_path))

    if not candidate_paths:
        return None

    # Prefer the highest epoch, then the most recently modified file.
    candidate_paths.sort(key=lambda item: (
        -1 if item[0] is None else item[0], item[1]
    ), reverse=True)
    return candidate_paths[0][2]


def main(args):
    start_time = datetime.now().strftime('%d_%m_%H_%M_%S')
    run_name = f'{args.experiment_name}_{start_time}'
    experiment = run_name if args.resume is None else args.resume
    print(f'EXPERIMENT: {experiment}')

    data_root = os.path.join(args.data, args.dataset)
    checkpoints_dir = os.path.join(args.checkpoints, experiment)
    graphs_dir = os.path.join(args.logs, 'graphs', experiment)
    chains_dir = os.path.join(args.logs, 'chains', experiment)

    os.makedirs(args.logs, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)
    os.makedirs(chains_dir, exist_ok=True)

    set_deterministic(args.seed)

    datamodule = RetroBridgeDataModule(
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=args.shuffle,
        extra_nodes=args.extra_nodes,
        swap=args.swap,
        evaluation=False,
    )
    dataset_infos = RetroBridgeDatasetInfos(datamodule)

    extra_features = (
        ExtraFeatures(args.extra_features, dataset_info=dataset_infos)
        if args.extra_features is not None
        else DummyExtraFeatures()
    )
    domain_features = (
        ExtraMolecularFeatures(dataset_infos=dataset_infos)
        if args.extra_molecular_features
        else DummyExtraFeatures()
    )
    dataset_infos.compute_input_output_dims(
        datamodule=datamodule,
        extra_features=extra_features,
        domain_features=domain_features,
        use_context=args.use_context,
        y_embedding_dim=getattr(args, 'y_embedding_dim', None),
        embeddings_dir=getattr(args, 'embeddings_dir', 'embeddings'),
        checkpoint_path=None,
        use_continuous_y=getattr(args, 'use_continuous_y', False),
    )
    train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)
    sampling_metrics = SamplingMolecularMetrics(
        dataset_infos, datamodule.train_smiles)
    # Set to None to disable visualization during validation sampling
    visualization_tools = None

    if args.model == 'RetroBridge':
        model = MarkovBridge(
            experiment_name=experiment,
            chains_dir=chains_dir,
            graphs_dir=graphs_dir,
            checkpoints_dir=checkpoints_dir,
            diffusion_steps=args.diffusion_steps,
            diffusion_noise_schedule=args.diffusion_noise_schedule,
            transition=args.transition,
            lr=args.lr,
            weight_decay=args.weight_decay,
            n_layers=args.n_layers,
            hidden_mlp_dims=args.hidden_mlp_dims,
            hidden_dims=args.hidden_dims,
            lambda_train=args.lambda_train,
            dataset_infos=dataset_infos,
            train_metrics=train_metrics,
            sampling_metrics=sampling_metrics,
            visualization_tools=visualization_tools,
            extra_features=extra_features,
            domain_features=domain_features,
            use_context=args.use_context,
            log_every_steps=args.log_every_steps,
            sample_every_val=args.sample_every_val,
            samples_to_generate=args.samples_to_generate,
            samples_to_save=args.samples_to_save,
            samples_per_input=args.samples_per_input,
            chains_to_save=args.chains_to_save,
            number_chain_steps_to_save=args.number_chain_steps_to_save,
            fix_product_nodes=args.fix_product_nodes,
            node_alignment_layer=args.node_alignment_layer,
            node_alignment_weight=getattr(args, 'node_alignment_weight', 0.5),
            node_alignment_dim=getattr(args, 'node_alignment_dim', 256),
            loss_type=args.loss_type,
            use_continuous_y=getattr(args, 'use_continuous_y', False),
            y_embedding_dim=getattr(args, 'y_embedding_dim', None),
            embeddings_dir=getattr(args, 'embeddings_dir', 'embeddings'),
            align_y=getattr(args, 'align_y', False),
            align_y_weight=getattr(args, 'align_y_weight', 0.0),
            align_y_dim=getattr(args, 'align_y_dim', 64),
            align_y_prod_layer=getattr(args, 'align_y_prod_layer', 2),
            align_y_react_layer=getattr(args, 'align_y_react_layer', 4),
            align_y_final_w=getattr(args, 'align_y_final_w', 0.6),
            align_y_react_only=getattr(args, 'align_y_react_only', False),
            react_cls_embedding_pattern=getattr(args, 'react_cls_embedding_pattern', None),
            node_alignment_projector=getattr(args, 'node_alignment_projector', 'mlp'),
            node_alignment_edgegin_layers=getattr(args, 'node_alignment_edgegin_layers', 2),
            node_alignment_teacher_instance_norm=getattr(args, 'node_alignment_teacher_instance_norm', False),
        )
    elif args.model == 'DiGress':
        model = DiscreteDiffusion(
            experiment_name=experiment,
            chains_dir=chains_dir,
            graphs_dir=graphs_dir,
            checkpoints_dir=checkpoints_dir,
            diffusion_steps=args.diffusion_steps,
            diffusion_noise_schedule=args.diffusion_noise_schedule,
            transition=args.transition,
            lr=args.lr,
            weight_decay=args.weight_decay,
            n_layers=args.n_layers,
            hidden_mlp_dims=args.hidden_mlp_dims,
            hidden_dims=args.hidden_dims,
            lambda_train=args.lambda_train,
            dataset_infos=dataset_infos,
            train_metrics=train_metrics,
            sampling_metrics=sampling_metrics,
            visualization_tools=visualization_tools,
            extra_features=extra_features,
            domain_features=domain_features,
            log_every_steps=args.log_every_steps,
            sample_every_val=args.sample_every_val,
            samples_to_generate=args.samples_to_generate,
            samples_to_save=args.samples_to_save,
            samples_per_input=args.samples_per_input,
            chains_to_save=args.chains_to_save,
            number_chain_steps_to_save=args.number_chain_steps_to_save,
            fix_product_nodes=args.fix_product_nodes,
            use_context=args.use_context,
        )
    elif args.model == 'OneShot':
        model = OneShotModel(
            experiment_name=experiment,
            chains_dir=chains_dir,
            graphs_dir=graphs_dir,
            checkpoints_dir=checkpoints_dir,
            lr=args.lr,
            weight_decay=args.weight_decay,
            n_layers=args.n_layers,
            hidden_mlp_dims=args.hidden_mlp_dims,
            hidden_dims=args.hidden_dims,
            lambda_train=args.lambda_train,
            dataset_infos=dataset_infos,
            train_metrics=train_metrics,
            sampling_metrics=sampling_metrics,
            visualization_tools=visualization_tools,
            extra_features=extra_features,
            domain_features=domain_features,
            log_every_steps=args.log_every_steps,
            sample_every_val=args.sample_every_val,
            samples_to_generate=args.samples_to_generate,
            samples_to_save=args.samples_to_save,
            samples_per_input=args.samples_per_input,
        )

    top_1_checkpoints_dir = os.path.join(checkpoints_dir, 'top_1_accuracy')
    top_5_checkpoints_dir = os.path.join(checkpoints_dir, 'top_5_accuracy')
    os.makedirs(top_1_checkpoints_dir, exist_ok=True)
    os.makedirs(top_5_checkpoints_dir, exist_ok=True)

    # Retain checkpoints based on validation accuracy.
    checkpoint_callbacks = [
        callbacks.ModelCheckpoint(
            dirpath=top_1_checkpoints_dir,
            filename='{epoch:03d}_{top_1_accuracy:.3f}',
            save_top_k=5,
            monitor='top_1_accuracy',
            mode='max',
            every_n_epochs=args.sample_every_val,
        ),
        callbacks.ModelCheckpoint(
            dirpath=top_5_checkpoints_dir,
            filename='{epoch:03d}_{top_5_accuracy:.3f}',
            save_top_k=5,
            monitor='top_5_accuracy',
            mode='max',
            every_n_epochs=args.sample_every_val,
        )
    ]

    wandb_logger = None if args.disable_wandb else loggers.WandbLogger(
        save_dir=args.logs,
        project='RetroBridge',
        group=args.dataset,
        name=experiment,
        id=experiment,
        resume='must' if args.resume is not None else 'allow',
        entity=args.wandb_entity,
    )
    trainer = Trainer(
        max_epochs=args.n_epochs,
        logger=wandb_logger,
        callbacks=checkpoint_callbacks,
        accelerator=args.device,
        devices=1,
        num_sanity_val_steps=0,
        enable_progress_bar=args.enable_progress_bar,
        log_every_n_steps=args.log_every_steps,
        check_val_every_n_epoch=args.sample_every_val,
    )

    if args.resume is None:
        last_checkpoint = None
        print('No checkpoint was passed - training from scratch')
    else:
        last_checkpoint = find_last_checkpoint(checkpoints_dir)
        if last_checkpoint is None:
            print('No checkpoint was found for the requested run; training from scratch.')
        else:
            print(
                f'Training will be resumed from the latest checkpoint {last_checkpoint}')

    print('Start training')
    trainer.fit(model=model,  datamodule=datamodule, ckpt_path=last_checkpoint)


if __name__ == '__main__':
    disable_rdkit_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config', type=argparse.FileType(mode='r'), required=True)
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--disable_wandb', action='store_true',
                        required=False, default=False)
    main(args=parse_yaml_config(parser.parse_args()))
