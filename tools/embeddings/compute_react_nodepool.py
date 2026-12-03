#!/usr/bin/env python
"""
Compute pooled reactant embeddings from Uni-RXN node embeddings.

Pipeline:
  1) Fit PCA (whiten=True) on training node embeddings.
  2) Transform each reaction's node embeddings -> [n_atoms, d_pca].
  3) (Optional) L2-normalize per-node vectors.
  4) Mean-pool per reaction -> [d_pca].
  5) (Optional) L2-normalize pooled vectors.

Outputs:
  embeddings/react_nodepool_<d>_train.pt
  embeddings/react_nodepool_<d>_val.pt
  embeddings/pca_react_nodes_<d>.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import torch


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (norm + eps)


def _resolve_path(root: Path, path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (root / p)


def _load_node_list(path: Path) -> Sequence[torch.Tensor]:
    data = torch.load(path, map_location="cpu")
    if isinstance(data, torch.Tensor):
        if data.dim() == 3:
            data = [data[i] for i in range(data.shape[0])]
        else:
            raise RuntimeError(
                f"Expected a 3D tensor or list of tensors, got shape {tuple(data.shape)} in {path}"
            )
    if not isinstance(data, (list, tuple)):
        raise RuntimeError(f"Expected a list/tuple of tensors in {path}, got {type(data)}")
    return data


def _iter_node_batches(node_list: Sequence[torch.Tensor], batch_size: int, min_rows: int) -> Iterable[np.ndarray]:
    buffer: List[np.ndarray] = []
    total = 0
    for tensor in node_list:
        arr = tensor.float().numpy()
        if arr.size == 0:
            continue
        buffer.append(arr)
        total += arr.shape[0]
        if total >= batch_size:
            batch = np.concatenate(buffer, axis=0)
            buffer = []
            total = 0
            if batch.shape[0] >= min_rows:
                yield batch
    if total >= min_rows and buffer:
        yield np.concatenate(buffer, axis=0)


def _fit_pca(train_nodes: Sequence[torch.Tensor], n_components: int, fit_mode: str, batch_size: int):
    if fit_mode == "full":
        try:
            from sklearn.decomposition import PCA
        except Exception as e:
            raise RuntimeError("scikit-learn is required to fit PCA.") from e

        train_concat = np.concatenate([t.float().numpy() for t in train_nodes], axis=0)
        pca = PCA(n_components=n_components, whiten=True, svd_solver="auto", random_state=0)
        pca.fit(train_concat)
        return pca

    try:
        from sklearn.decomposition import IncrementalPCA
    except Exception as e:
        raise RuntimeError("scikit-learn is required to fit PCA.") from e

    pca = IncrementalPCA(n_components=n_components, whiten=True, batch_size=batch_size)
    fitted = False
    for batch in _iter_node_batches(train_nodes, batch_size=batch_size, min_rows=n_components):
        pca.partial_fit(batch)
        fitted = True
    if not fitted:
        raise RuntimeError("No batches were large enough to fit PCA.")
    return pca


def _transform_and_pool(node_list: Sequence[torch.Tensor], pca, node_l2: bool, pool_l2: bool) -> torch.Tensor:
    pooled = []
    for tensor in node_list:
        arr = tensor.float().numpy()
        if arr.shape[0] == 0:
            vec = np.zeros((pca.n_components_,), dtype=np.float32)
        else:
            transformed = pca.transform(arr)
            if node_l2:
                transformed = _l2_normalize(transformed)
            vec = transformed.mean(axis=0)
        if pool_l2:
            vec = _l2_normalize(vec.reshape(1, -1))[0]
        pooled.append(vec.astype(np.float32))
    return torch.from_numpy(np.stack(pooled, axis=0)).float()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        default="embeddings/rxn_encoded_react_nodes_uspto50k_train.pt",
        help="Path to training node embeddings (List[Tensor]).",
    )
    parser.add_argument(
        "--val",
        default="embeddings/rxn_encoded_react_nodes_uspto50k_val.pt",
        help="Path to validation node embeddings (List[Tensor]).",
    )
    parser.add_argument("--n-components", type=int, default=64, help="Target PCA dimension.")
    parser.add_argument(
        "--fit-mode",
        choices=["incremental", "full"],
        default="incremental",
        help="PCA fitting strategy.",
    )
    parser.add_argument("--batch-size", type=int, default=20000, help="Batch size for IncrementalPCA.")
    parser.add_argument("--no-node-l2", action="store_true", help="Disable L2 on PCA(node) vectors before pooling.")
    parser.add_argument("--no-pool-l2", action="store_true", help="Disable L2 on pooled vectors.")
    parser.add_argument(
        "--output-train",
        default=None,
        help="Output path for pooled training embeddings. Default: embeddings/react_nodepool_<d>_train.pt",
    )
    parser.add_argument(
        "--output-val",
        default=None,
        help="Output path for pooled validation embeddings. Default: embeddings/react_nodepool_<d>_val.pt",
    )
    parser.add_argument(
        "--pca-model",
        default=None,
        help="Output path for PCA model. Default: embeddings/pca_react_nodes_<d>.pkl",
    )
    args = parser.parse_args()

    rgdmr_root = Path(__file__).resolve().parents[2]
    train_path = _resolve_path(rgdmr_root, args.train)
    val_path = _resolve_path(rgdmr_root, args.val)

    out_train = args.output_train or f"embeddings/react_nodepool_{args.n_components}_train.pt"
    out_val = args.output_val or f"embeddings/react_nodepool_{args.n_components}_val.pt"
    pca_model = args.pca_model or f"embeddings/pca_react_nodes_{args.n_components}.pkl"

    out_train_path = _resolve_path(rgdmr_root, out_train)
    out_val_path = _resolve_path(rgdmr_root, out_val)
    pca_path = _resolve_path(rgdmr_root, pca_model)

    if not train_path.exists():
        raise FileNotFoundError(f"Missing training embeddings: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Missing validation embeddings: {val_path}")

    print(f"Loading train node embeddings: {train_path}")
    train_nodes = _load_node_list(train_path)
    print(f"Train reactions: {len(train_nodes)}")

    print(f"Fitting PCA ({args.fit_mode}, n_components={args.n_components})...")
    pca = _fit_pca(
        train_nodes,
        n_components=args.n_components,
        fit_mode=args.fit_mode,
        batch_size=args.batch_size,
    )
    pca_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pca_path, "wb") as f:
        pickle.dump(pca, f)

    print("Transforming + pooling train...")
    train_pooled = _transform_and_pool(
        train_nodes, pca, node_l2=not args.no_node_l2, pool_l2=not args.no_pool_l2
    )
    out_train_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(train_pooled, out_train_path)
    print(f"Saved: {out_train_path} {tuple(train_pooled.shape)}")

    print(f"Loading val node embeddings: {val_path}")
    val_nodes = _load_node_list(val_path)
    print(f"Val reactions: {len(val_nodes)}")

    print("Transforming + pooling val...")
    val_pooled = _transform_and_pool(
        val_nodes, pca, node_l2=not args.no_node_l2, pool_l2=not args.no_pool_l2
    )
    out_val_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(val_pooled, out_val_path)
    print(f"Saved: {out_val_path} {tuple(val_pooled.shape)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

