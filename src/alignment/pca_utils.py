import os
import pickle
from typing import Dict

import numpy as np
import torch


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norm + eps)


def _try_load(path: str):
    if os.path.exists(path):
        return torch.load(path, map_location='cpu')
    return None


def _save_tensor(path: str, arr: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(torch.from_numpy(arr).float(), path)


def prepare_and_cache_embeddings(
    emb_dir: str,
    n_components: int = 64,
    force_recompute: bool = False,
    include_nodes: bool = False,
    include_cls: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Prepare PCA(whiten)->L2 embeddings for product and react across train/val.

    - Fits PCA separately on train product and train react (512->64, whiten=True)
    - Transforms train/val with the trained PCA, then L2-normalizes
    - Caches PCA params (pickle) and transformed tensors (pt)

    Returns a dict. When include_cls=True, it contains:
        'prod_train', 'react_train', 'prod_val', 'react_val'
    When include_nodes=True, it additionally contains:
        'prod_nodes_train', 'prod_nodes_val', 'react_nodes_train', 'react_nodes_val'
    """
    # Input files
    prod_train_out = os.path.join(emb_dir, 'prod_64_train.pt')
    react_train_out = os.path.join(emb_dir, 'react_64_train.pt')
    prod_val_out = os.path.join(emb_dir, 'prod_64_val.pt')
    react_val_out = os.path.join(emb_dir, 'react_64_val.pt')

    pca_prod_pkl = os.path.join(emb_dir, 'pca_prod.pkl')
    pca_react_pkl = os.path.join(emb_dir, 'pca_react.pkl')

    # Fast path: load cached
    results: Dict[str, torch.Tensor] = {}

    if include_cls:
        fast_path = (
            not force_recompute
            and all(os.path.exists(fp) for fp in [prod_train_out, react_train_out, prod_val_out, react_val_out])
            and all(os.path.exists(fp) for fp in [pca_prod_pkl, pca_react_pkl])
        )

        if fast_path:
            results.update({
                'prod_train': torch.load(prod_train_out, map_location='cpu'),
                'react_train': torch.load(react_train_out, map_location='cpu'),
                'prod_val': torch.load(prod_val_out, map_location='cpu'),
                'react_val': torch.load(react_val_out, map_location='cpu'),
            })
        else:
            prod_train_fp = os.path.join(emb_dir, 'rxn_encoded_prod_uspto50k_train.pt')
            react_train_fp = os.path.join(emb_dir, 'rxn_encoded_react_tensor.pt')
            prod_val_fp = os.path.join(emb_dir, 'rxn_encoded_prod_uspto50k_val.pt')
            react_val_fp = os.path.join(emb_dir, 'rxn_encoded_react_tensor_val.pt')

            missing_cls = [
                fp for fp in [prod_train_fp, react_train_fp, prod_val_fp, react_val_fp]
                if not os.path.exists(fp)
            ]
            if missing_cls:
                missing_list = ", ".join(os.path.basename(fp) for fp in missing_cls)
                raise FileNotFoundError(
                    "Missing CLS-level embeddings required for PCA. "
                    f"Ensure files [{missing_list}] exist under '{emb_dir}'. "
                    "These correspond to the original Uni-RXN outputs "
                    "(e.g., rxn_encoded_prod_uspto50k_train.pt)."
                )

            try:
                from sklearn.decomposition import PCA
            except Exception as e:
                raise RuntimeError(
                    'scikit-learn is required to compute PCA embeddings. '
                    'Please install scikit-learn and retry.'
                ) from e

            prod_train_np = torch.load(prod_train_fp, map_location='cpu').numpy()
            react_train_np = torch.load(react_train_fp, map_location='cpu').numpy()
            prod_val_np = torch.load(prod_val_fp, map_location='cpu').numpy()
            react_val_np = torch.load(react_val_fp, map_location='cpu').numpy()

            pca_prod = PCA(n_components=n_components, whiten=True, svd_solver='auto', random_state=0)
            prod_train_pca = pca_prod.fit_transform(prod_train_np)
            prod_val_pca = pca_prod.transform(prod_val_np)

            pca_react = PCA(n_components=n_components, whiten=True, svd_solver='auto', random_state=0)
            react_train_pca = pca_react.fit_transform(react_train_np)
            react_val_pca = pca_react.transform(react_val_np)

            prod_train_pca = _l2_normalize(prod_train_pca)
            prod_val_pca = _l2_normalize(prod_val_pca)
            react_train_pca = _l2_normalize(react_train_pca)
            react_val_pca = _l2_normalize(react_val_pca)

            with open(pca_prod_pkl, 'wb') as f:
                pickle.dump(pca_prod, f)
            with open(pca_react_pkl, 'wb') as f:
                pickle.dump(pca_react, f)

            _save_tensor(prod_train_out, prod_train_pca)
            _save_tensor(prod_val_out, prod_val_pca)
            _save_tensor(react_train_out, react_train_pca)
            _save_tensor(react_val_out, react_val_pca)

            results.update({
                'prod_train': torch.from_numpy(prod_train_pca).float(),
                'react_train': torch.from_numpy(react_train_pca).float(),
                'prod_val': torch.from_numpy(prod_val_pca).float(),
                'react_val': torch.from_numpy(react_val_pca).float(),
            })

    if include_nodes:
        try:
            results.update(_prepare_and_cache_node_embeddings(emb_dir, n_components, force_recompute))
        except FileNotFoundError as exc:
            print(f"Warning: {exc}. Skipping product node embeddings.")
        results.update(_prepare_and_cache_react_node_embeddings(emb_dir, n_components, force_recompute))

    return results

def _prepare_and_cache_node_embeddings(
    emb_dir: str,
    n_components: int,
    force_recompute: bool,
) -> Dict[str, list]:
    """
    Prepare PCA(whiten)->L2 embeddings for product nodes (train/val).
    Expects per-sample node embeddings saved as list[Tensor[num_nodes, 512]].
    """
    raw_train_path = os.path.join(emb_dir, 'rxn_encoded_prod_nodes_uspto50k_train.pt')
    raw_val_path = os.path.join(emb_dir, 'rxn_encoded_prod_nodes_uspto50k_val.pt')

    suffix = f'{n_components}'
    proc_train_path = os.path.join(emb_dir, f'prod_nodes_{suffix}_train.pt')
    proc_val_path = os.path.join(emb_dir, f'prod_nodes_{suffix}_val.pt')
    pca_nodes_path = os.path.join(emb_dir, f'pca_prod_nodes_{suffix}.pkl')

    fast_path = (
        not force_recompute
        and all(os.path.exists(p) for p in [proc_train_path, proc_val_path, pca_nodes_path])
    )
    if fast_path:
        return {
            'prod_nodes_train': torch.load(proc_train_path, map_location='cpu'),
            'prod_nodes_val': torch.load(proc_val_path, map_location='cpu'),
        }

    if not os.path.exists(raw_train_path) or not os.path.exists(raw_val_path):
        missing = [p for p in [raw_train_path, raw_val_path] if not os.path.exists(p)]
        raise FileNotFoundError(
            f"Missing raw node embeddings: {missing}. Generate node-level product embeddings first."
        )

    try:
        from sklearn.decomposition import PCA
    except Exception as e:
        raise RuntimeError(
            'scikit-learn is required to compute PCA embeddings. '
            'Please install scikit-learn and retry.'
        ) from e

    raw_train = torch.load(raw_train_path, map_location='cpu')
    raw_val = torch.load(raw_val_path, map_location='cpu')

    if not isinstance(raw_train, (list, tuple)) or not isinstance(raw_val, (list, tuple)):
        raise RuntimeError(
            "Expected node embeddings to be saved as a list of tensors (one per sample)."
        )

    train_lengths = [tensor.shape[0] for tensor in raw_train]
    val_lengths = [tensor.shape[0] for tensor in raw_val]

    # Fit PCA on all train nodes
    train_stack = torch.cat([tensor.float() for tensor in raw_train], dim=0).numpy()
    pca_nodes = PCA(n_components=n_components, whiten=True, svd_solver='auto', random_state=0)
    pca_nodes.fit(train_stack)

    def _transform_list(tensors: list) -> list:
        transformed_list = []
        for tensor in tensors:
            arr = tensor.float().numpy()
            transformed = pca_nodes.transform(arr)
            transformed = _l2_normalize(transformed)
            transformed_list.append(torch.from_numpy(transformed).float())
        return transformed_list

    train_nodes_64 = _transform_list(raw_train)
    val_nodes_64 = _transform_list(raw_val)

    # Validate lengths to ensure consistency
    for idx, (original_len, converted) in enumerate(zip(train_lengths, train_nodes_64)):
        if converted.shape[0] != original_len:
            raise RuntimeError(f"Train sample idx={idx} node count changed after PCA. "
                               f"Original={original_len}, transformed={converted.shape[0]}.")
    for idx, (original_len, converted) in enumerate(zip(val_lengths, val_nodes_64)):
        if converted.shape[0] != original_len:
            raise RuntimeError(f"Val sample idx={idx} node count changed after PCA. "
                               f"Original={original_len}, transformed={converted.shape[0]}.")

    os.makedirs(emb_dir, exist_ok=True)
    torch.save(train_nodes_64, proc_train_path)
    torch.save(val_nodes_64, proc_val_path)
    with open(pca_nodes_path, 'wb') as f:
        pickle.dump(pca_nodes, f)

    return {
        'prod_nodes_train': train_nodes_64,
        'prod_nodes_val': val_nodes_64,
    }


def _prepare_and_cache_react_node_embeddings(
    emb_dir: str,
    n_components: int,
    force_recompute: bool,
) -> Dict[str, list]:
    """
    Prepare PCA(whiten)->L2 embeddings for reactant nodes (train/val).
    Mirrors the product node pipeline but consumes reactant node tensors.
    """
    raw_train_path = os.path.join(emb_dir, 'rxn_encoded_react_nodes_uspto50k_train.pt')
    raw_val_path = os.path.join(emb_dir, 'rxn_encoded_react_nodes_uspto50k_val.pt')

    suffix = f'{n_components}'
    proc_train_path = os.path.join(emb_dir, f'react_nodes_{suffix}_train.pt')
    proc_val_path = os.path.join(emb_dir, f'react_nodes_{suffix}_val.pt')
    pca_nodes_path = os.path.join(emb_dir, f'pca_react_nodes_{suffix}.pkl')

    fast_path = (
        not force_recompute
        and all(os.path.exists(p) for p in [proc_train_path, proc_val_path, pca_nodes_path])
    )
    if fast_path:
        return {
            'react_nodes_train': torch.load(proc_train_path, map_location='cpu'),
            'react_nodes_val': torch.load(proc_val_path, map_location='cpu'),
        }

    if not os.path.exists(raw_train_path) or not os.path.exists(raw_val_path):
        missing = [p for p in [raw_train_path, raw_val_path] if not os.path.exists(p)]
        raise FileNotFoundError(
            f"Missing raw reactant node embeddings: {missing}. Generate reactant-level embeddings first."
        )

    try:
        from sklearn.decomposition import PCA
    except Exception as e:
        raise RuntimeError(
            'scikit-learn is required to compute PCA embeddings. '
            'Please install scikit-learn and retry.'
        ) from e

    raw_train = torch.load(raw_train_path, map_location='cpu')
    raw_val = torch.load(raw_val_path, map_location='cpu')

    if not isinstance(raw_train, (list, tuple)) or not isinstance(raw_val, (list, tuple)):
        raise RuntimeError(
            "Expected reactant node embeddings to be saved as a list of tensors (one per sample)."
        )

    train_lengths = [tensor.shape[0] for tensor in raw_train]
    val_lengths = [tensor.shape[0] for tensor in raw_val]

    train_stack = torch.cat([tensor.float() for tensor in raw_train], dim=0).numpy()
    pca_nodes = PCA(n_components=n_components, whiten=True, svd_solver='auto', random_state=0)
    pca_nodes.fit(train_stack)

    def _transform_list(tensors: list) -> list:
        transformed_list = []
        for tensor in tensors:
            arr = tensor.float().numpy()
            transformed = pca_nodes.transform(arr)
            transformed = _l2_normalize(transformed)
            transformed_list.append(torch.from_numpy(transformed).float())
        return transformed_list

    train_nodes_pca = _transform_list(raw_train)
    val_nodes_pca = _transform_list(raw_val)

    for idx, (original_len, converted) in enumerate(zip(train_lengths, train_nodes_pca)):
        if converted.shape[0] != original_len:
            raise RuntimeError(f"Train sample idx={idx} node count changed after PCA. "
                               f"Original={original_len}, transformed={converted.shape[0]}.")
    for idx, (original_len, converted) in enumerate(zip(val_lengths, val_nodes_pca)):
        if converted.shape[0] != original_len:
            raise RuntimeError(f"Val sample idx={idx} node count changed after PCA. "
                               f"Original={original_len}, transformed={converted.shape[0]}.")

    os.makedirs(emb_dir, exist_ok=True)
    torch.save(train_nodes_pca, proc_train_path)
    torch.save(val_nodes_pca, proc_val_path)
    with open(pca_nodes_path, 'wb') as f:
        pickle.dump(pca_nodes, f)

    return {
        'react_nodes_train': train_nodes_pca,
        'react_nodes_val': val_nodes_pca,
    }
