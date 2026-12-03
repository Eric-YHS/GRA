import argparse
import os
import pickle
from typing import List, Union

import numpy as np
import torch


def _l2_normalize(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / (norm + eps)


def load_raw_embeddings(path: str) -> List[torch.Tensor]:
    data = torch.load(path, map_location="cpu")
    if isinstance(data, torch.Tensor):
        # Allow saving as a single tensor (N, max_nodes, dim); split per item if so
        if data.dim() < 2:
            raise ValueError(f"Tensor at {path} has unexpected shape {data.shape}")
        return [tensor for tensor in data]
    if not isinstance(data, (list, tuple)):
        raise ValueError(f"Expected list/tuple/Tensor from {path}, got {type(data)}")
    return list(data)


def apply_pca(raw_nodes: List[torch.Tensor], pca_path: str) -> List[torch.Tensor]:
    if not os.path.exists(pca_path):
        raise FileNotFoundError(f"PCA file not found: {pca_path}")

    with open(pca_path, "rb") as f:
        pca = pickle.load(f)

    processed: List[torch.Tensor] = []
    for idx, tensor in enumerate(raw_nodes):
        if tensor is None:
            raise ValueError(f"Embedding at index {idx} is None.")
        arr = tensor.cpu().float().numpy()
        if arr.ndim != 2:
            raise ValueError(f"Embedding at index {idx} must be 2D, got shape {arr.shape}")

        transformed = pca.transform(arr)
        transformed = _l2_normalize(transformed)
        processed.append(torch.from_numpy(transformed).float())
    return processed


def main():
    parser = argparse.ArgumentParser(
        description="Apply existing PCA (react_nodes) to raw Uni-RXN node embeddings and save 256d tensors."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Raw node embedding file from Uni-RXN (e.g., rxn_encoded_react_nodes_uspto50k_test_from_samples.pt).",
    )
    parser.add_argument(
        "--pca",
        default=os.path.join("embeddings", "pca_react_nodes_256.pkl"),
        help="Path to trained PCA model used in RetroBridge (default: embeddings/pca_react_nodes_256.pkl).",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("embeddings", "react_nodes_256_test_from_samples.pt"),
        help="Output path for PCA-transformed node embeddings.",
    )
    args = parser.parse_args()

    raw_nodes = load_raw_embeddings(args.input)
    processed = apply_pca(raw_nodes, args.pca)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save(processed, args.output)
    print(f"Saved {len(processed)} embeddings to {args.output}")


if __name__ == "__main__":
    main()
