import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from rdkit import Chem

from analyze_trajectories import augment_dataframe_with_scores
from analyze_trajectories import prepare_runtime_args, create_datamodule
from src.frameworks.markov_bridge import MarkovBridge
from src.features.extra_features import DummyExtraFeatures, ExtraFeatures
from src.features.extra_features_molecular import ExtraMolecularFeatures
from src.metrics.molecular_metrics_discrete import DummyTrainMolecularMetricsDiscrete
from src.metrics.sampling_metrics import DummySamplingMolecularMetrics


def load_embedding_map(embedding_path: str, mapping_csv: str) -> Dict[Tuple[int, int], torch.Tensor]:
    embeddings = torch.load(embedding_path, map_location="cpu")
    if not isinstance(embeddings, (list, tuple)):
        raise ValueError(f"Expected list/tuple from {embedding_path}, got {type(embeddings)}")

    df = pd.read_csv(mapping_csv)
    if "traj_idx" not in df or "sample_idx" not in df:
        raise ValueError("mapping_csv must contain columns traj_idx and sample_idx.")
    if len(df) != len(embeddings):
        raise ValueError(
            f"Mapping rows ({len(df)}) and embedding count ({len(embeddings)}) mismatch."
        )

    mapping: Dict[Tuple[int, int], torch.Tensor] = {}
    for row, emb in zip(df.itertuples(index=False), embeddings):
        key = (int(row.traj_idx), int(row.sample_idx))
        mapping[key] = emb
    return mapping


def compute_node_scores(
    trajectory_data: List[dict],
    emb_map: Dict[Tuple[int, int], torch.Tensor],
    model: MarkovBridge,
    device: torch.device,
) -> pd.DataFrame:
    node_mlp = model.node_alignment_mlp.to(device)
    node_mlp.eval()

    records = []

    with torch.no_grad():
        for traj_idx, entry in enumerate(tqdm(trajectory_data, desc="Scoring trajectories (sample embeddings)")):
            product = entry.get("product_smiles", "")
            true = entry.get("true_reactant_smiles", "")
            samples = entry.get("samples", [])

            for sample_idx, sample in enumerate(samples):
                pred = sample.get("predicted_reactant_smiles", "INVALID")
                if pred in (None, "", "INVALID"):
                    continue
                key = (traj_idx, sample_idx)
                if key not in emb_map:
                    continue
                target_nodes = emb_map[key]
                if target_nodes is None:
                    continue
                target_nodes = F.normalize(target_nodes.to(device), dim=-1, eps=1e-8)

                node_repr = sample.get("node_repr", None)
                if node_repr is None:
                    continue
                node_repr = node_repr.to(device).float()
                mask = (node_repr.abs().sum(dim=-1) > 0)
                if mask.sum() == 0:
                    continue
                pred_nodes = node_repr[mask]
                pred_aligned = F.normalize(node_mlp(pred_nodes), dim=-1, eps=1e-8)

                min_len = min(pred_aligned.shape[0], target_nodes.shape[0])
                if min_len == 0:
                    continue
                pred_use = pred_aligned[:min_len]
                target_use = target_nodes[:min_len]
                node_cos = F.cosine_similarity(pred_use, target_use, dim=-1)
                score_last = float(node_cos.mean().item())

                record = {
                    "trajectory_index": traj_idx,
                    "sample_idx": sample_idx,
                    "product": product,
                    "pred": pred,
                    "true": true,
                    "score_traj_last": score_last,
                    "score_traj_tailmean_5": score_last,
                    "score_traj_tailmean_10": score_last,
                    "score_traj_tailmean_20": score_last,
                    "score_traj_tailmean_50": score_last,
                    "score_traj_tailmean_100": score_last,
                    "score_traj_tailmax_5": score_last,
                    "score_traj_tailmax_10": score_last,
                    "score_traj_tailmax_20": score_last,
                    "score_traj_tailmax_50": score_last,
                    "score_traj_tailmax_100": score_last,
                }
                records.append(record)

    df = pd.DataFrame(records)
    if df.empty:
        return df

    placeholder_cols = [
        "score_original",
        "score_A_prod_alignment",
        "score_B_internal_consistency",
        "score_traj_avg",
        "score_traj_max",
        "score_traj_decay_mean_90",
        "score_traj_decay_mean_95",
    ]
    for col in placeholder_cols:
        if col not in df.columns:
            df[col] = 0.0

    df["frequency_count"] = df.groupby(["product", "pred"])["pred"].transform("count")
    df["product_sample_count"] = df.groupby("product")["pred"].transform("count")
    denom = df["product_sample_count"].replace(0, np.nan)
    df["frequency_prob"] = (df["frequency_count"] / denom).fillna(0.0)

    df = augment_dataframe_with_scores(df)
    return df


def topk_metrics(df: pd.DataFrame, score_col: str, ascending: bool, ks=(1, 3, 5, 10)):
    hits = {k: 0 for k in ks}
    total = 0
    for _, group in df.groupby("product"):
        sorted_group = group.sort_values(score_col, ascending=ascending)
        preds = sorted_group["pred"].tolist()
        true = group["true"].iloc[0]
        total += 1
        for k in ks:
            if true in preds[:k]:
                hits[k] += 1
    results = []
    for k in ks:
        acc = 100.0 * hits[k] / total if total else 0.0
        results.append((k, hits[k], total, acc))
    return results


NON_SCORE_COLUMNS = {
    "trajectory_index",
    "sample_idx",
    "product_sample_count",
    "confidence",
    "ranking_score",
    "true_canonical",
    "pred_canonical",
}
ASCENDING_KEYWORDS = ("rank", "loss", "error", "distance")


def canonicalize_smiles(smi: str) -> str:
    if not smi or pd.isna(smi):
        return "INVALID_SMILES"
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return "INVALID_SMILES"
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return "INVALID_SMILES"


def ensure_canonical_columns(df: pd.DataFrame) -> None:
    missing = []
    if "true_canonical" not in df.columns:
        missing.append("true_canonical")
    if "pred_canonical" not in df.columns:
        missing.append("pred_canonical")
    if not missing:
        return
    tqdm.pandas(desc="Canonicalising SMILES")
    if "true_canonical" in missing:
        df["true_canonical"] = df["true"].progress_apply(canonicalize_smiles)
    if "pred_canonical" in missing:
        df["pred_canonical"] = df["pred"].progress_apply(canonicalize_smiles)


def infer_ascending(column_name: str) -> bool:
    lower = column_name.lower()
    return any(keyword in lower for keyword in ASCENDING_KEYWORDS)


def gather_score_columns(df: pd.DataFrame, include_frequency: bool = True) -> List[Tuple[str, bool]]:
    candidates: List[Tuple[str, bool]] = []
    if include_frequency:
        candidates.append(("frequency", False))

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col in NON_SCORE_COLUMNS:
            continue
        ascending = infer_ascending(col)
        candidates.append((col, ascending))

    seen = set()
    ordered: List[Tuple[str, bool]] = []
    for col, asc in candidates:
        if col in seen:
            continue
        seen.add(col)
        ordered.append((col, asc))
    return ordered


def prepare_dataframe(df: pd.DataFrame, score_column: str, ascending: bool):
    ensure_canonical_columns(df)
    total_products = df["product"].nunique()
    ground_truths = (
        df.drop_duplicates(subset=["product"]).set_index("product")["true_canonical"].to_dict()
    )

    if score_column.lower() == "frequency":
        counts = df.groupby(["product", "pred_canonical"])["pred_canonical"].transform("count")
        total_per_product = df.groupby("product")["pred_canonical"].transform("count")
        df["confidence"] = counts / total_per_product.replace(0, pd.NA)
        df_unique = df.drop_duplicates(subset=["product", "pred_canonical"]).copy()
        df_unique["ranking_score"] = df_unique["confidence"]
        ascending_order = False
    else:
        if score_column not in df.columns:
            raise ValueError(f"Column '{score_column}' not found in DataFrame.")
        df_unique = df.drop_duplicates(subset=["product", "pred_canonical"]).copy()
        df_unique["ranking_score"] = pd.to_numeric(df_unique[score_column], errors="coerce")
        ascending_order = ascending
        if ascending_order:
            df_unique["ranking_score"] = df_unique["ranking_score"].fillna(float("inf"))
        else:
            df_unique["ranking_score"] = df_unique["ranking_score"].fillna(float("-inf"))

    df_sorted = df_unique.sort_values(["product", "ranking_score"], ascending=[True, ascending_order])
    return df_sorted, total_products, ground_truths


def compute_topk(df_sorted: pd.DataFrame, topks: List[int], total_products: int, ground_truth: Dict[str, str]):
    if total_products == 0:
        raise ValueError("No products available for evaluation.")

    results = []
    for k in topks:
        topk_df = df_sorted.groupby("product").head(k)
        merged = topk_df.merge(pd.Series(ground_truth, name="ground_truth"), left_on="product", right_index=True)
        hits = merged[merged["pred_canonical"] == merged["ground_truth"]]["product"].nunique()
        acc = (hits / total_products) * 100 if total_products > 0 else 0.0
        results.append((k, hits, total_products, acc))
    return results


def format_results(df: pd.DataFrame, output_path: str):
    if df.empty:
        raise RuntimeError("No data to format; scored DataFrame is empty.")
    ensure_canonical_columns(df)
    score_cols = gather_score_columns(df, include_frequency=True)
    if not score_cols:
        raise RuntimeError("No score columns found to evaluate.")

    lines: List[str] = []

    for col, suggested_asc in score_cols:
        try:
            df_sorted, total_products, ground_truths = prepare_dataframe(df, col, suggested_asc)
        except ValueError as exc:
            print(f"Skipping column '{col}': {exc}")
            continue

        lines.append(f"[Score: {col}] ascending={suggested_asc}")
        metrics = compute_topk(df_sorted, [1, 3, 5, 10], total_products, ground_truths)
        for k, hits, total, acc in metrics:
            lines.append(f"Top-{k}\t: hits={hits}  total={total}  accuracy={acc:.2f}%")
        lines.append("")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).strip() + "\n")
    print(f"Wrote results to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Score trajectories using sample-based Uni-RXN node embeddings (no GT embeddings)."
    )
    parser.add_argument("trajectory_file", type=str, help="trajectory_data .pt from generate_trajectories.py")
    parser.add_argument("embedding_file", type=str, help="PCA'd node embeddings from apply_pca_to_sample_nodes.py")
    parser.add_argument("mapping_csv", type=str, help="CSV produced by export_samples_for_unirxn.py")
    parser.add_argument("--checkpoint", type=str, required=True, help="RetroBridge checkpoint (.ckpt)")
    parser.add_argument("--output_scored_csv", type=str, default="scored_samples_pseudo.csv")
    parser.add_argument("--output_results", type=str, default="rerank_results_pseudo")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data", type=str, default="data")
    parser.add_argument("--dataset", type=str, default="uspto50k")
    parser.add_argument("--logs", type=str, default="logs")
    parser.add_argument("--checkpoints", type=str, default="checkpoints")
    parser.add_argument("--extra_nodes", type=int, default=10)
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--use_context", action="store_true")
    parser.add_argument("--extra_features", default=None)
    parser.add_argument("--extra_molecular_features", action="store_true")
    parser.add_argument("--transition", default=None)
    parser.add_argument("--log_every_steps", type=int, default=None)
    parser.add_argument("--sample_every_val", type=int, default=None)
    parser.add_argument("--samples_to_generate", type=int, default=None)
    parser.add_argument("--samples_to_save", type=int, default=None)
    parser.add_argument("--samples_per_input", type=int, default=None)
    parser.add_argument("--chains_to_save", type=int, default=None)
    parser.add_argument("--number_chain_steps_to_save", type=int, default=1)
    parser.add_argument("--n_steps", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)

    trajectory_data = torch.load(args.trajectory_file, map_location="cpu")
    if not isinstance(trajectory_data, list):
        raise ValueError("trajectory_file must contain a list of trajectory entries.")

    emb_map = load_embedding_map(args.embedding_file, args.mapping_csv)

    # Prepare runtime args and datamodule/dataset_infos, mirroring generate_trajectories.py
    defaults = {action.dest: action.default for action in parser._actions if action.dest and action.dest != "help"}
    runtime_args = prepare_runtime_args(args, defaults)
    datamodule, dataset_infos = create_datamodule(runtime_args)

    model_kwargs = {
        "chains_dir": os.path.join(runtime_args.logs, "chains"),
        "graphs_dir": os.path.join(runtime_args.logs, "graphs"),
        "checkpoints_dir": runtime_args.checkpoints,
        "transition": getattr(runtime_args, "transition", None),
        "dataset_infos": dataset_infos,
        "train_metrics": DummyTrainMolecularMetricsDiscrete(),
        "sampling_metrics": DummySamplingMolecularMetrics(),
        "visualization_tools": None,
        "extra_features": runtime_args.extra_features,
        "domain_features": runtime_args.domain_features,
        "log_every_steps": getattr(runtime_args, "log_every_steps", None),
        "sample_every_val": getattr(runtime_args, "sample_every_val", None),
        "samples_to_generate": getattr(runtime_args, "samples_to_generate", None),
        "samples_to_save": getattr(runtime_args, "samples_to_save", None),
        "samples_per_input": getattr(runtime_args, "samples_per_input", None),
        "chains_to_save": getattr(runtime_args, "chains_to_save", None),
        "number_chain_steps_to_save": getattr(runtime_args, "number_chain_steps_to_save", 1),
    }

    model = MarkovBridge.load_from_checkpoint(
        args.checkpoint,
        map_location=device,
        strict=False,
        **model_kwargs,
    )
    if runtime_args.n_steps:
        model.T = runtime_args.n_steps
    model = model.to(device)
    model.eval()

    df = compute_node_scores(trajectory_data, emb_map, model, device)
    if df.empty:
        raise RuntimeError("No scored samples were produced.")

    os.makedirs(os.path.dirname(args.output_scored_csv) or ".", exist_ok=True)
    df.to_csv(args.output_scored_csv, index=False)
    print(f"Saved scored samples to {args.output_scored_csv} (rows={len(df)})")

    format_results(df, args.output_results)


if __name__ == "__main__":
    main()
