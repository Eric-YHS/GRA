#!/usr/bin/env python
"""
Compute 16-dimensional CLS-level reactant embeddings from Uni-RXN CLS outputs.

Inputs (under RGDMR/embeddings/):
  - rxn_encoded_react_tensor.pt
  - rxn_encoded_react_tensor_val.pt

Outputs:
  - react_16_train.pt
  - react_16_val.pt
  - pca_react_16.pkl
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norm + eps)


def main() -> int:
    rgdmr_root = Path(__file__).resolve().parents[2]
    emb_dir = rgdmr_root / "embeddings"

    train_path = emb_dir / "rxn_encoded_react_tensor.pt"
    val_path = emb_dir / "rxn_encoded_react_tensor_val.pt"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing reactant CLS embedding file: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Missing reactant CLS embedding file: {val_path}")

    train_tensor = torch.load(train_path, map_location="cpu")
    val_tensor = torch.load(val_path, map_location="cpu")

    if train_tensor.dim() != 2 or val_tensor.dim() != 2:
        raise RuntimeError("Expected rxn_encoded_react_tensor*.pt to contain 2D tensors.")

    try:
        from sklearn.decomposition import PCA
    except Exception as e:
        raise RuntimeError("scikit-learn is required to fit PCA.") from e

    n_components = 16
    pca = PCA(n_components=n_components, whiten=True, svd_solver="auto", random_state=0)

    train_16 = pca.fit_transform(train_tensor.numpy())
    val_16 = pca.transform(val_tensor.numpy())

    train_16 = _l2_normalize(train_16)
    val_16 = _l2_normalize(val_16)

    emb_dir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.from_numpy(train_16).float(), emb_dir / "react_16_train.pt")
    torch.save(torch.from_numpy(val_16).float(), emb_dir / "react_16_val.pt")

    with open(emb_dir / "pca_react_16.pkl", "wb") as f:
        pickle.dump(pca, f)

    print("Saved 16d reactant CLS embeddings under:", emb_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

