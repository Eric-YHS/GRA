import argparse
import os
import pickle
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.utils import disable_rdkit_logging, parse_yaml_config
from src.frameworks.markov_bridge import MarkovBridge
from src.data.retrobridge_dataset import RetroBridgeDataModule, RetroBridgeDatasetInfos
from src.features.extra_features import DummyExtraFeatures, ExtraFeatures
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.metrics.molecular_metrics_discrete import DummyTrainMolecularMetricsDiscrete
from src.metrics.sampling_metrics import DummySamplingMolecularMetrics
from src.alignment.pca_utils import prepare_and_cache_embeddings


def ensure_test_embeddings(emb_dir: str) -> torch.Tensor:
    cached_path = os.path.join(emb_dir, 'prod_64_test.pt')
    if os.path.exists(cached_path):
        return torch.load(cached_path, map_location='cpu')

    pca_path = os.path.join(emb_dir, 'pca_prod.pkl')
    raw_path = os.path.join(emb_dir, 'rxn_encoded_prod_uspto50k_test.pt')
    if not os.path.exists(pca_path):
        raise FileNotFoundError(
            f"Missing PCA model file '{pca_path}'. Run prepare_and_cache_embeddings before analysis.")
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


def select_product_embeddings(mode: str, cached: Dict[str, torch.Tensor], emb_dir: str) -> torch.Tensor:
    if mode == 'train':
        return cached['prod_train']
    if mode == 'val':
        return cached['prod_val']
    if mode == 'test':
        return ensure_test_embeddings(emb_dir)
    raise ValueError(f"Unsupported mode '{mode}'. Use train, val, or test.")


def prepare_runtime_args(args, defaults: Dict[str, object]):
    config_args = parse_yaml_config(argparse.Namespace(config=open(args.config, 'r')))
    defaults = defaults or {}
    for key, value in vars(args).items():
        if key == 'config':
            continue
        default_value = defaults.get(key, None)
        if value != default_value:
            setattr(config_args, key, value)
        elif not hasattr(config_args, key):
            setattr(config_args, key, value)
    setattr(config_args, 'config', args.config)
    return config_args


def load_react_node_embeddings(mode: str, emb_dir: str, n_components: int = 256) -> torch.Tensor:
    """
    Load precomputed reactant node embeddings (PCA->L2). Expects files named like:
      react_nodes_{n_components}_{split}.pt
    """
    split = {'train': 'train', 'val': 'val', 'test': 'test'}[mode]
    path = os.path.join(emb_dir, f'react_nodes_{n_components}_{split}.pt')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Reactant node embeddings not found for split '{mode}'. "
            f"Expected: {path}. Please generate node-level embeddings and PCA ({n_components}d)."
        )
    embeddings = torch.load(path, map_location='cpu')
    if not isinstance(embeddings, (list, tuple, torch.Tensor)):
        raise RuntimeError(f"Unexpected format in {path}; expected list/tuple or Tensor.")
    if isinstance(embeddings, (list, tuple)):
        # list of per-sample tensors with variable #nodes
        return embeddings
    return embeddings

def resolve_torch_device(device_spec) -> torch.device:
    """Normalize various user-friendly device strings into a torch.device."""
    if isinstance(device_spec, torch.device):
        return device_spec

    spec = str(device_spec).strip() if device_spec is not None else ''
    if not spec:
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    lower = spec.lower()
    if lower in {'gpu', 'cuda'}:
        if torch.cuda.is_available():
            return torch.device('cuda:0')
        return torch.device('cpu')

    if lower.startswith('gpu:'):
        index = lower.split(':', 1)[1] or '0'
        if torch.cuda.is_available():
            return torch.device(f'cuda:{index}')
        return torch.device('cpu')

    if lower.startswith('cuda') and torch.cuda.is_available():
        try:
            return torch.device(lower if ':' in lower else 'cuda:0')
        except Exception:
            return torch.device('cuda:0')

    try:
        return torch.device(lower)
    except Exception:
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')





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



def _softmax_from_array(values: np.ndarray, temperature: float, unit_interval: bool = False) -> np.ndarray:
    """Stable softmax with optional cosine-to-probability projection."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    mask = np.isfinite(arr)
    if not mask.any():
        return np.full_like(arr, fill_value=1.0 / arr.size)
    working = arr[mask]
    if unit_interval:
        working = (np.clip(working, -1.0, 1.0) + 1.0) / 2.0
    denom = max(temperature, 1e-6)
    working = working / denom
    working = working - working.max()
    exp_vals = np.exp(working)
    total = exp_vals.sum()
    if total <= 0:
        exp_vals = np.full_like(exp_vals, fill_value=1.0 / exp_vals.size)
    else:
        exp_vals /= total
    result = np.zeros_like(arr, dtype=np.float64)
    result[mask] = exp_vals
    return result


def _assign_group_softmax(df: pd.DataFrame, value_col: str, out_col: str, temperature: float, unit_interval: bool = False) -> None:
    """Apply softmax across candidates grouped by product."""
    df[out_col] = 0.0
    for _, indices in df.groupby('product').groups.items():
        values = df.loc[indices, value_col].to_numpy(dtype=np.float64)
        probs = _softmax_from_array(values, temperature=temperature, unit_interval=unit_interval)
        df.loc[indices, out_col] = probs


def _entropy_from_probs(series: pd.Series) -> float:
    values = series.to_numpy(dtype=np.float64)
    mask = np.isfinite(values) & (values > 0)
    if not mask.any():
        return 0.0
    valid = values[mask]
    return float(-np.sum(valid * np.log(valid)))


def augment_dataframe_with_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Derive additional frequency, similarity, and fusion scores for downstream reranking."""
    if df.empty:
        return df

    df = df.copy()
    group_cols = ['product', 'pred']
    beta_values = (0.90, 0.95)

    def add_minmax_normalized(frame: pd.DataFrame, source_col: str, target_col: str, fallback: float = 0.5) -> None:
        if source_col not in frame.columns:
            frame[target_col] = fallback
            return
        values = pd.to_numeric(frame[source_col], errors='coerce')
        min_vals = frame.groupby('product')[source_col].transform('min')
        max_vals = frame.groupby('product')[source_col].transform('max')
        range_vals = (max_vals - min_vals).replace(0, np.nan)
        norm = (values - min_vals) / range_vals
        norm = norm.clip(0.0, 1.0).fillna(fallback)
        frame[target_col] = norm

    def get_series(frame: pd.DataFrame, column: str, fallback: float) -> pd.Series:
        if column in frame.columns:
            series = pd.to_numeric(frame[column], errors='coerce')
            return series.fillna(fallback)
        return pd.Series(np.full(len(frame), fallback, dtype=float), index=frame.index)

    def gated_boost(base: np.ndarray, signal: np.ndarray, threshold: float, boost: float) -> np.ndarray:
        factor = np.where(signal >= threshold, 1.0 + boost, 1.0)
        return (base * factor).clip(0.0, 1.0)

    def gated_mix(base: np.ndarray, signal: np.ndarray, threshold: float, add_weight: float) -> np.ndarray:
        addition = np.where(signal >= threshold, add_weight * signal, 0.0)
        return (base + addition).clip(0.0, 1.0)

    def penalize_low_signal(base: np.ndarray, signal: np.ndarray, threshold: float, penalty: float) -> np.ndarray:
        factor = np.where(signal < threshold, 1.0 - penalty, 1.0)
        return (base * factor).clip(0.0, 1.0)

    df['product_max_sample_idx'] = df.groupby('product')['sample_idx'].transform('max')
    recency_summaries: Dict[float, pd.DataFrame] = {}
    for beta in beta_values:
        weight_col = f'recency_weight_beta{int(beta * 100)}'
        df[weight_col] = np.power(beta, (df['product_max_sample_idx'] - df['sample_idx']).astype(np.float64))
        score_col = f'frequency_recency_score_beta{int(beta * 100)}'
        recency_summaries[beta] = (
            df.groupby(group_cols)[weight_col]
            .sum()
            .reset_index()
            .rename(columns={weight_col: score_col})
        )

    candidate_agg = df.groupby(group_cols, as_index=False).agg(
        frequency_count=('pred', 'size'),
        score_original_mean=('score_original', 'mean'),
        score_A_prod_alignment_mean=('score_A_prod_alignment', 'mean'),
        score_B_internal_consistency_mean=('score_B_internal_consistency', 'mean'),
        score_traj_avg_mean=('score_traj_avg', 'mean'),
        score_traj_max_max=('score_traj_max', 'max'),
        score_traj_last_mean=('score_traj_last', 'mean'),
        score_traj_tailmean_5_mean=('score_traj_tailmean_5', 'mean'),
        score_traj_tailmax_5_max=('score_traj_tailmax_5', 'max'),
        score_traj_tailmean_10_mean=('score_traj_tailmean_10', 'mean'),
        score_traj_tailmax_10_max=('score_traj_tailmax_10', 'max'),
        score_traj_tailmean_20_mean=('score_traj_tailmean_20', 'mean'),
        score_traj_tailmax_20_max=('score_traj_tailmax_20', 'max'),
        score_traj_tailmean_50_mean=('score_traj_tailmean_50', 'mean'),
        score_traj_tailmax_50_max=('score_traj_tailmax_50', 'max'),
        score_traj_tailmean_100_mean=('score_traj_tailmean_100', 'mean'),
        score_traj_tailmax_100_max=('score_traj_tailmax_100', 'max'),
        score_traj_tailmean_50_var=('score_traj_tailmean_50', lambda s: float(np.nanvar(s, ddof=0))),
        score_traj_decay_mean_90_mean=('score_traj_decay_mean_90', 'mean'),
        score_traj_decay_mean_95_mean=('score_traj_decay_mean_95', 'mean'),
    )

    candidate_agg['product_sample_total'] = candidate_agg.groupby('product')['frequency_count'].transform('sum')
    candidate_agg['product_unique_pred'] = candidate_agg.groupby('product')['pred'].transform('count')
    candidate_agg['frequency_prob_empirical'] = (
        candidate_agg['frequency_count'] / candidate_agg['product_sample_total'].replace(0, np.nan)
    ).fillna(0.0)

    candidate_agg['frequency_prob'] = candidate_agg['frequency_prob_empirical']

    for tau in (2.0, 4.0):
        col_name = f'frequency_softmax_tau{int(tau)}'
        _assign_group_softmax(candidate_agg, 'frequency_count', col_name, temperature=tau)

    for beta, summary in recency_summaries.items():
        score_col = f'frequency_recency_score_beta{int(beta * 100)}'
        prob_col = f'frequency_recency_prob_beta{int(beta * 100)}'
        candidate_agg = candidate_agg.merge(summary, on=group_cols, how='left')
        candidate_agg[score_col] = candidate_agg[score_col].fillna(0.0)
        denom = candidate_agg.groupby('product')[score_col].transform('sum').replace(0, np.nan)
        candidate_agg[prob_col] = (candidate_agg[score_col] / denom).fillna(0.0)

    drop_cols = ['product_max_sample_idx'] + [f'recency_weight_beta{int(beta * 100)}' for beta in beta_values]
    df.drop(columns=[col for col in drop_cols if col in df.columns], inplace=True)

    candidate_agg['frequency_entropy'] = candidate_agg.groupby('product')['frequency_prob_empirical'].transform(
        _entropy_from_probs
    )

    rename_map = {
        'score_original_mean': 'sim_react_prod_final',
        'score_A_prod_alignment_mean': 'sim_predprod_targetprod',
        'score_B_internal_consistency_mean': 'sim_predreact_predprod',
        'score_traj_avg_mean': 'sim_traj_avg',
        'score_traj_max_max': 'sim_traj_max',
        'score_traj_last_mean': 'sim_last_step',
        'score_traj_tailmean_5_mean': 'sim_tailmean_5',
        'score_traj_tailmax_5_max': 'sim_tailmax_5',
        'score_traj_tailmean_10_mean': 'sim_tailmean_10',
        'score_traj_tailmax_10_max': 'sim_tailmax_10',
        'score_traj_tailmean_20_mean': 'sim_tailmean_20',
        'score_traj_tailmax_20_max': 'sim_tailmax_20',
        'score_traj_tailmean_50_mean': 'sim_last50_mean',
        'score_traj_tailmax_50_max': 'sim_last50_max',
        'score_traj_tailmean_100_mean': 'sim_tailmean_100',
        'score_traj_tailmax_100_max': 'sim_tailmax_100',
        'score_traj_tailmean_50_var': 'sim_last50_var',
        'score_traj_decay_mean_90_mean': 'sim_decay90_mean',
        'score_traj_decay_mean_95_mean': 'sim_decay95_mean',
    }
    candidate_agg = candidate_agg.rename(columns=rename_map)
    candidate_agg['sim_last50_var'] = candidate_agg['sim_last50_var'].fillna(0.0)

    sim_specs = {
        'sim_last50_mean': ('sim_last50_prob_tau0.1', 0.1),
        'sim_predprod_targetprod': ('sim_predprod_targetprod_prob_tau0.1', 0.1),
        'sim_predreact_predprod': ('sim_predreact_predprod_prob_tau0.1', 0.1),
        'sim_traj_avg': ('sim_traj_avg_prob_tau0.1', 0.1),
        'sim_react_prod_final': ('sim_react_prod_final_prob_tau0.1', 0.1),
        'sim_last50_max': ('sim_last50_max_prob_tau0.1', 0.1),
    }
    for source_col, (out_col, temp) in sim_specs.items():
        _assign_group_softmax(candidate_agg, source_col, out_col, temperature=temp, unit_interval=True)

    for src, tgt in [
        ('sim_last_step', 'sim_last_step_norm'),
        ('sim_tailmax_5', 'sim_tailmax_5_norm'),
        ('sim_tailmean_5', 'sim_tailmean_5_norm'),
        ('sim_tailmax_10', 'sim_tailmax_10_norm'),
        ('sim_tailmean_10', 'sim_tailmean_10_norm'),
        ('sim_tailmax_20', 'sim_tailmax_20_norm'),
        ('sim_tailmean_20', 'sim_tailmean_20_norm'),
        ('sim_predprod_targetprod', 'sim_predprod_targetprod_norm'),
        ('sim_react_prod_final', 'sim_react_prod_final_norm'),
        ('sim_last50_max', 'sim_last50_max_norm'),
        ('sim_last50_mean', 'sim_last50_mean_norm'),
    ]:
        add_minmax_normalized(candidate_agg, src, tgt)
    add_minmax_normalized(candidate_agg, 'frequency_entropy', 'frequency_entropy_norm', fallback=0.0)

    candidate_agg['sim_last_minus_tailmean10'] = (
        candidate_agg.get('sim_last_step', 0.0) - candidate_agg.get('sim_tailmean_10', 0.0)
    )
    candidate_agg['sim_tailmax10_minus_tailmean10'] = (
        candidate_agg.get('sim_tailmax_10', 0.0) - candidate_agg.get('sim_tailmean_10', 0.0)
    )
    add_minmax_normalized(candidate_agg, 'sim_last_minus_tailmean10', 'sim_last_minus_tailmean10_norm')
    add_minmax_normalized(candidate_agg, 'sim_tailmax10_minus_tailmean10', 'sim_tailmax10_minus_tailmean10_norm')

    entropy_norm = get_series(candidate_agg, 'frequency_entropy_norm', 0.0).clip(0.0, 1.0)
    freq = get_series(candidate_agg, 'frequency_prob', 0.0).clip(0.0, 1.0)
    last_norm = get_series(candidate_agg, 'sim_last_step_norm', 0.5)
    tailmax10_norm = get_series(candidate_agg, 'sim_tailmax_10_norm', 0.5)
    tailmean10_norm = get_series(candidate_agg, 'sim_tailmean_10_norm', 0.5)
    prod_align_norm = get_series(candidate_agg, 'sim_predprod_targetprod_norm', 0.5)
    sim_last50_max_norm = get_series(candidate_agg, 'sim_last50_max_norm', 0.5)
    sim_last50_prob = get_series(candidate_agg, 'sim_last50_prob_tau0.1', 0.0).clip(0.0, 1.0)
    freq_rec95 = get_series(candidate_agg, 'frequency_recency_prob_beta95', 0.0).clip(0.0, 1.0)
    freq_rec90 = get_series(candidate_agg, 'frequency_recency_prob_beta90', 0.0).clip(0.0, 1.0)
    entropy_norm = get_series(candidate_agg, 'frequency_entropy_norm', 0.0).clip(0.0, 1.0)
    last_norm = last_norm.clip(0.0, 1.0)
    tailmax10_norm = tailmax10_norm.clip(0.0, 1.0)
    tailmean10_norm = tailmean10_norm.clip(0.0, 1.0)
    prod_align_norm = prod_align_norm.clip(0.0, 1.0)
    sim_last50_max_norm = sim_last50_max_norm.clip(0.0, 1.0)


    candidate_agg['combo_freq_trajlast_lin_085_015'] = (0.85 * freq + 0.15 * last_norm).clip(0.0, 1.0)
    candidate_agg['combo_freq_trajlast_lin_08_02'] = (0.80 * freq + 0.20 * last_norm).clip(0.0, 1.0)
    candidate_agg['combo_freq_tailmax10_lin_08_02'] = (0.80 * freq + 0.20 * tailmax10_norm).clip(0.0, 1.0)
    candidate_agg['combo_freq_tailmean10_lin_08_02'] = (0.80 * freq + 0.20 * tailmean10_norm).clip(0.0, 1.0)
    candidate_agg['combo_freq_prodalign_lin_08_02'] = (0.80 * freq + 0.20 * prod_align_norm).clip(0.0, 1.0)
    candidate_agg['combo_freq_laststep_tailmax10_lin'] = (
        0.70 * freq + 0.15 * last_norm + 0.15 * tailmax10_norm
    ).clip(0.0, 1.0)
    candidate_agg['combo_freq_prodalign_tailmax10_lin'] = (
        0.70 * freq + 0.20 * prod_align_norm + 0.10 * tailmax10_norm
    ).clip(0.0, 1.0)
    candidate_agg['combo_freq_laststep_boost_03'] = (
        freq * (1.0 + 0.3 * (last_norm - 0.5))
    ).clip(0.0, 1.0)
    candidate_agg['combo_freq_tailmax10_boost_035'] = (
        freq * (1.0 + 0.35 * (tailmax10_norm - 0.5))
    ).clip(0.0, 1.0)
    candidate_agg['combo_freq_trajlast_geom_08_02'] = (
        np.power(freq.clip(1e-6, 1.0), 0.8) * np.power(last_norm.clip(1e-6, 1.0), 0.2)
    )
    candidate_agg['combo_freq_prodalign_geom_08_02'] = (
        np.power(freq.clip(1e-6, 1.0), 0.8) * np.power(prod_align_norm.clip(1e-6, 1.0), 0.2)
    )
    candidate_agg['combo_freq_simlast50max_lin_08_02'] = (0.80 * freq + 0.20 * sim_last50_max_norm).clip(0.0, 1.0)

    candidate_agg['fusion_freq_last50mean_arith'] = (0.5 * freq + 0.5 * sim_last50_prob).clip(0.0, 1.0)

    candidate_agg['combo_freq_laststep_power_05'] = (freq * np.power(last_norm.clip(1e-6, 1.0), 0.5)).clip(0.0, 1.0)
    candidate_agg['combo_freq_laststep_penalty_06'] = penalize_low_signal(freq, last_norm, 0.6, 0.35)
    candidate_agg['combo_freq_entropy_mix'] = ((1.0 - entropy_norm) * freq + entropy_norm * last_norm).clip(0.0, 1.0)
    candidate_agg['combo_freq_entropy_scaled'] = (freq * (1.0 - 0.5 * entropy_norm) + 0.2 * entropy_norm * last_norm).clip(0.0, 1.0)

    candidate_agg['combo_freq_laststep_power_05'] = (freq * (1.0 + 0.5 * np.power(last_norm.clip(1e-6, 1.0), 2.0))).clip(0.0, 1.0)
    candidate_agg['combo_freq_laststep_priority'] = np.where(
        last_norm >= 0.85,
        np.clip(0.9 * last_norm + 0.1 * freq, 0.0, 1.0),
        freq
    )
    candidate_agg['combo_freq_tailmax_priority'] = np.where(
        tailmax10_norm >= 0.85,
        np.clip(0.85 * tailmax10_norm + 0.15 * freq, 0.0, 1.0),
        freq
    )
    candidate_agg['combo_freq_laststep_entropy_switch'] = np.where(
        entropy_norm <= 0.4,
        freq,
        np.clip(0.6 * freq + 0.4 * last_norm, 0.0, 1.0)
    )
    candidate_agg['combo_freq_tailmax_superboost'] = np.clip(freq + 0.35 * tailmax10_norm, 0.0, 1.0)
    candidate_agg['combo_freq_laststep_entropy_penalty'] = np.clip(freq * (1.0 - 0.5 * entropy_norm) + last_norm * 0.3 * entropy_norm, 0.0, 1.0)

    diff_norm = get_series(candidate_agg, 'sim_last_minus_tailmean10_norm', 0.5).clip(0.0, 1.0)
    tailpeak_diff_norm = get_series(candidate_agg, 'sim_tailmax10_minus_tailmean10_norm', 0.5).clip(0.0, 1.0)

    candidate_agg['combo_freq_laststep_diff_gate_strict'] = np.where(
        (last_norm >= 0.85) & (diff_norm >= 0.65),
        np.clip(freq + 0.3 * last_norm, 0.0, 1.0),
        freq
    )

    if 'frequency_recency_prob_beta95' in candidate_agg.columns:
        candidate_agg['combo_freqrec95_trajlast_lin_085_015'] = (
            0.85 * freq_rec95 + 0.15 * last_norm
        ).clip(0.0, 1.0)
    if 'frequency_recency_prob_beta90' in candidate_agg.columns:
        candidate_agg['combo_freqrec90_trajlast_lin_085_015'] = (
            0.85 * freq_rec90 + 0.15 * last_norm
        ).clip(0.0, 1.0)

    candidate_agg['combo_laststep_norm'] = last_norm
    candidate_agg['combo_tailmax10_norm'] = tailmax10_norm

    prod_last_min = np.minimum(last_norm, prod_align_norm)

    candidate_agg['combo_freq_laststep_gate_08'] = gated_boost(freq, last_norm, 0.8, 0.20)
    candidate_agg['combo_freq_tailmax10_gate_08'] = gated_boost(freq, tailmax10_norm, 0.8, 0.20)
    candidate_agg['combo_freq_laststep_diff_gate'] = gated_boost(freq, diff_norm, 0.6, 0.25)
    candidate_agg['combo_freq_tailpeakdiff_gate'] = gated_boost(freq, tailpeak_diff_norm, 0.6, 0.25)
    candidate_agg['combo_freq_laststep_mix_08'] = gated_mix(freq, last_norm, 0.8, 0.10)
    candidate_agg['combo_freq_tailmax10_mix_08'] = gated_mix(freq, tailmax10_norm, 0.8, 0.10)
    candidate_agg['combo_freq_laststep_prodalign_gate'] = gated_boost(freq, prod_last_min, 0.75, 0.20)
    candidate_agg['combo_freq_laststep_prodalign_mix'] = gated_mix(freq, prod_last_min, 0.75, 0.12)

    candidate_agg['rank_freq_prob'] = candidate_agg.groupby('product')['frequency_prob'].rank(
        method='first', ascending=False
    )
    candidate_agg['rank_sim_last50'] = candidate_agg.groupby('product')['sim_last50_prob_tau0.1'].rank(
        method='first', ascending=False
    )
    candidate_agg['fusion_rank_sum'] = candidate_agg['rank_freq_prob'] + candidate_agg['rank_sim_last50']
    candidate_agg.drop(columns=['rank_freq_prob', 'rank_sim_last50'], inplace=True)

    candidate_agg.drop(columns=['product_sample_total', 'product_unique_pred', 'frequency_count'], inplace=True)

    df = df.merge(candidate_agg, on=group_cols, how='left')
    return df

def score_trajectories(trajectory_data, prod_embeddings, model, device, limit_items=None):
    alignment_mlp1 = model.alignment_mlp1.to(device)
    alignment_mlp2 = model.alignment_mlp2.to(device)
    alignment_mlp1.eval()
    alignment_mlp2.eval()

    prod_embeddings = prod_embeddings.to(device)
    total_entries = len(trajectory_data)
    if limit_items is not None:
        total_entries = min(total_entries, limit_items)

    tail_windows = (5, 10, 20, 50, 100)
    decay_factors = (0.90, 0.95)

    results = []

    with torch.no_grad():
        for idx in tqdm(range(total_entries), desc='Scoring trajectories'):
            entry = trajectory_data[idx]
            if idx >= prod_embeddings.size(0):
                break

            prod_emb = prod_embeddings[idx].unsqueeze(0)
            prod_smi = entry.get('product_smiles', '')
            true_smi = entry.get('true_reactant_smiles', '')
            samples = entry.get('samples', [])

            for sample_idx, sample in enumerate(samples):
                pred_smi = sample.get('predicted_reactant_smiles', 'INVALID')
                if pred_smi in (None, 'INVALID'):
                    continue

                trajectory = sample['trajectory'].to(device)
                final_prod = trajectory[0, 0, :].unsqueeze(0)
                final_react = trajectory[0, 1, :].unsqueeze(0)

                aligned_prod = F.normalize(alignment_mlp1(final_prod), dim=-1, eps=1e-8)
                aligned_react = F.normalize(alignment_mlp2(final_react), dim=-1, eps=1e-8)

                score_original = F.cosine_similarity(aligned_react, prod_emb, dim=-1).item()
                score_prod_alignment = F.cosine_similarity(aligned_prod, prod_emb, dim=-1).item()
                score_internal = F.cosine_similarity(aligned_prod, aligned_react, dim=-1).item()

                full_react = trajectory[:, 1, :]
                aligned_traj = F.normalize(alignment_mlp2(full_react), dim=-1, eps=1e-8)
                traj_similarities = F.cosine_similarity(aligned_traj, prod_emb, dim=-1).detach().cpu().numpy()

                if traj_similarities.size == 0:
                    score_traj_avg = float('nan')
                    score_traj_max = float('nan')
                    score_traj_last = float('nan')
                    tail_stats = {}
                    for window in tail_windows:
                        tail_stats[f'score_traj_tailmean_{window}'] = float('nan')
                        tail_stats[f'score_traj_tailmax_{window}'] = float('nan')
                    decay_scores = {}
                    for decay in decay_factors:
                        key = int(round(decay * 100))
                        decay_scores[f'score_traj_decay_mean_{key}'] = float('nan')
                else:
                    score_traj_avg = float(traj_similarities.mean())
                    score_traj_max = float(traj_similarities.max())
                    score_traj_last = float(traj_similarities[-1])

                    tail_stats = {}
                    for window in tail_windows:
                        window_slice = traj_similarities[-window:] if traj_similarities.size >= window else traj_similarities
                        tail_stats[f'score_traj_tailmean_{window}'] = float(window_slice.mean())
                        tail_stats[f'score_traj_tailmax_{window}'] = float(window_slice.max())

                    decay_scores = {}
                    indices = np.arange(traj_similarities.size, dtype=np.float32)
                    for decay in decay_factors:
                        weights = decay ** (traj_similarities.size - 1 - indices)
                        weights_sum = np.sum(weights)
                        if weights_sum <= 0:
                            weighted_mean = float('nan')
                        else:
                            weighted_mean = float(np.sum(traj_similarities * weights) / weights_sum)
                        key = int(round(decay * 100))
                        decay_scores[f'score_traj_decay_mean_{key}'] = weighted_mean

                record = {
                    'trajectory_index': idx,
                    'sample_idx': sample_idx,
                    'product': prod_smi,
                    'pred': pred_smi,
                    'true': true_smi,
                    'score': score_original,
                    'score_original': score_original,
                    'score_A_prod_alignment': score_prod_alignment,
                    'score_B_internal_consistency': score_internal,
                    'score_traj_avg': score_traj_avg,
                    'score_traj_max': score_traj_max,
                    'score_traj_last': score_traj_last,
                }
                record.update(tail_stats)
                record.update(decay_scores)
                results.append(record)

    df = pd.DataFrame(results)
    if df.empty:
        return df

    # Add placeholder columns expected by augment_dataframe_with_scores but unavailable in node-mode
    placeholder_cols = [
        'score_original',
        'score_A_prod_alignment',
        'score_B_internal_consistency',
        'score_traj_avg',
        'score_traj_max',
        'score_traj_decay_mean_90',
        'score_traj_decay_mean_95',
    ]
    for col in placeholder_cols:
        if col not in df.columns:
            df[col] = 0.0

    df['frequency_count'] = df.groupby(['product', 'pred'])['pred'].transform('count')
    df['product_sample_count'] = df.groupby('product')['pred'].transform('count')
    denom = df['product_sample_count'].replace(0, np.nan)
    df['frequency_prob'] = (df['frequency_count'] / denom).fillna(0.0)

    df = augment_dataframe_with_scores(df)
    return df


def score_trajectories_node(trajectory_data, react_node_embeddings, model, device, limit_items=None):
    """
    Node-alignment version of trajectory scoring.
    Uses saved node_repr from trajectories and reactant node embeddings to compute per-sample cosine scores.
    """
    node_mlp = model.node_alignment_mlp.to(device)
    node_mlp.eval()

    results = []
    total_entries = len(trajectory_data)
    if limit_items is not None:
        total_entries = min(total_entries, limit_items)

    missing_target_warned = False

    with torch.no_grad():
        for idx in tqdm(range(total_entries), desc='Scoring trajectories (node)'):
            if idx >= len(react_node_embeddings):
                if not missing_target_warned:
                    print(f"Warning: node embeddings shorter than trajectories ({len(react_node_embeddings)} < {len(trajectory_data)}); truncating.")
                    missing_target_warned = True
                break

            entry = trajectory_data[idx]
            target_nodes = react_node_embeddings[idx]
            if target_nodes is None:
                continue
            target_nodes = target_nodes.to(device)
            target_len = target_nodes.shape[0]
            target_nodes = F.normalize(target_nodes, dim=-1, eps=1e-8)

            prod_smi = entry.get('product_smiles', '')
            true_smi = entry.get('true_reactant_smiles', '')
            samples = entry.get('samples', [])

            for sample_idx, sample in enumerate(samples):
                pred_smi = sample.get('predicted_reactant_smiles', 'INVALID')
                if pred_smi in (None, 'INVALID'):
                    continue
                node_repr = sample.get('node_repr', None)
                if node_repr is None:
                    continue
                node_repr = node_repr.to(device).float()

                mask = (node_repr.abs().sum(dim=-1) > 0)
                if mask.sum() == 0:
                    continue

                pred_nodes = node_repr[mask]
                pred_nodes_aligned = F.normalize(node_mlp(pred_nodes), dim=-1, eps=1e-8)
                min_len = min(pred_nodes_aligned.shape[0], target_len)
                if min_len == 0:
                    continue

                pred_use = pred_nodes_aligned[:min_len]
                target_use = target_nodes[:min_len]
                node_cos = F.cosine_similarity(pred_use, target_use, dim=-1)

                score_last = float(node_cos.mean().item())
                # Only the final-step node representation was saved, so reuse it for tail statistics.
                tail_score = score_last

                record = {
                    'trajectory_index': idx,
                    'sample_idx': sample_idx,
                    'product': prod_smi,
                    'pred': pred_smi,
                    'true': true_smi,
                    'score_traj_last': score_last,
                    'score_traj_tailmean_5': tail_score,
                    'score_traj_tailmean_10': tail_score,
                    'score_traj_tailmean_20': tail_score,
                    'score_traj_tailmean_50': tail_score,
                    'score_traj_tailmean_100': tail_score,
                    'score_traj_tailmax_5': tail_score,
                    'score_traj_tailmax_10': tail_score,
                    'score_traj_tailmax_20': tail_score,
                    'score_traj_tailmax_50': tail_score,
                    'score_traj_tailmax_100': tail_score,
                }
                results.append(record)

    df = pd.DataFrame(results)
    if df.empty:
        return df

    # Add placeholder columns expected by augment_dataframe_with_scores but absent in node-mode
    placeholder_cols = [
        'score_original',
        'score_A_prod_alignment',
        'score_B_internal_consistency',
        'score_traj_avg',
        'score_traj_max',
        'score_traj_decay_mean_90',
        'score_traj_decay_mean_95',
    ]
    for col in placeholder_cols:
        if col not in df.columns:
            df[col] = 0.0

    df['frequency_count'] = df.groupby(['product', 'pred'])['pred'].transform('count')
    df['product_sample_count'] = df.groupby('product')['pred'].transform('count')
    denom = df['product_sample_count'].replace(0, np.nan)
    df['frequency_prob'] = (df['frequency_count'] / denom).fillna(0.0)

    df = augment_dataframe_with_scores(df)
    return df

def main(raw_args, defaults):
    disable_rdkit_logging()
    args = prepare_runtime_args(raw_args, defaults)
    device = resolve_torch_device(getattr(args, 'device', None))
    args.torch_device = device
    args.device = str(device)

    if not os.path.exists(args.trajectory_file):
        raise FileNotFoundError(f"Trajectory file not found: {args.trajectory_file}")

    print(f"Loading trajectory data from {args.trajectory_file}")
    trajectory_data = torch.load(args.trajectory_file, map_location='cpu')
    if not isinstance(trajectory_data, list):
        raise ValueError('Trajectory file must contain a list of trajectory entries.')

    datamodule, dataset_infos = create_datamodule(args)
    model = build_model(args, dataset_infos, datamodule)

    if args.use_node_embeddings:
        react_node_embeddings = load_react_node_embeddings(args.mode, args.embeddings_dir, n_components=args.node_emb_dim)
        if len(react_node_embeddings) < len(trajectory_data):
            print(f"Warning: node embeddings ({len(react_node_embeddings)}) shorter than trajectory entries ({len(trajectory_data)}).")
        df = score_trajectories_node(
            trajectory_data=trajectory_data,
            react_node_embeddings=react_node_embeddings,
            model=model,
            device=args.torch_device,
            limit_items=args.limit_items,
        )
    else:
        cached_embeddings = prepare_and_cache_embeddings(args.embeddings_dir, n_components=64, force_recompute=False)
        prod_embeddings = select_product_embeddings(args.mode, cached_embeddings, args.embeddings_dir)

        if len(prod_embeddings) < len(trajectory_data):
            print(f"Warning: embeddings ({len(prod_embeddings)}) shorter than trajectory entries ({len(trajectory_data)}).")

        df = score_trajectories(
            trajectory_data=trajectory_data,
            prod_embeddings=prod_embeddings,
            model=model,
            device=args.torch_device,
            limit_items=args.limit_items,
        )

    os.makedirs(os.path.dirname(args.output_csv) or '.', exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"Saved {len(df)} rows to {args.output_csv}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyse RetroBridge trajectories and export scored samples.')
    parser.add_argument('trajectory_file', type=str, help='Path to the trajectories .pt generated by generate_trajectories.py')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint for alignment MLP.')
    parser.add_argument('--config', type=str, required=True, help='Base YAML config file.')
    parser.add_argument('--output_csv', type=str, required=True, help='Destination CSV path for scored samples.')
    parser.add_argument('--data', type=str, default='data', help='Root directory containing datasets.')
    parser.add_argument('--dataset', type=str, default='uspto50k', help='Dataset name.')
    parser.add_argument('--logs', type=str, default='logs', help='Logs directory.')
    parser.add_argument('--checkpoints', type=str, default='checkpoints', help='Checkpoints directory.')
    parser.add_argument('--embeddings_dir', type=str, default='embeddings', help='Directory with embedding files.')
    parser.add_argument('--mode', type=str, default='test', choices=['train', 'val', 'test'], help='Dataset split to analyse.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for datamodule initialisation.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of dataloader workers.')
    parser.add_argument('--n_steps', type=int, default=500, help='Diffusion steps (overrides checkpoint if set).')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu', help='Device for computation.')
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
    parser.add_argument('--limit_items', type=int, default=None, help='Optional cap on number of trajectory entries to score.')
    parser.add_argument('--use_node_embeddings', action='store_true',
                        help='Score trajectories in node-alignment space (requires react_nodes_{dim}_{split}.pt).')
    parser.add_argument('--node_emb_dim', type=int, default=256,
                        help='Dimension of node embeddings to load (e.g., 256 for react_nodes_256_{split}.pt).')

    defaults = {}
    for action in parser._actions:
        if not action.dest or action.dest == 'help':
            continue
        default_val = action.default
        if default_val is argparse.SUPPRESS:
            continue
        defaults[action.dest] = default_val

    parsed_args = parser.parse_args()
    main(parsed_args, defaults)
