#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run experiment 1 analysis from a manifest.")
    parser.add_argument("--manifest", required=True, help="JSON manifest with teacher/student assets.")
    parser.add_argument("--output-dir", required=True, help="Directory for csv/txt/fig outputs.")
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_tensor(path: str):
    return torch.load(path, map_location="cpu")


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.float()
    y = y.float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xty = x.T @ y
    hsic = torch.norm(xty, p="fro").pow(2)
    x_var = torch.norm(x.T @ x, p="fro")
    y_var = torch.norm(y.T @ y, p="fro")
    denom = x_var * y_var
    if denom.item() == 0:
        return float("nan")
    return float((hsic / denom).item())


def parse_reaction_smiles(row_value: str) -> Tuple[str, str]:
    reactants, _, product = row_value.split(">")
    return reactants, product


def atom_signature(atom: Chem.Atom) -> Tuple:
    neighbors = []
    for bond in atom.GetBonds():
        other = bond.GetOtherAtom(atom)
        other_map = other.GetAtomMapNum()
        if other_map <= 0:
            continue
        neighbors.append((other_map, str(bond.GetBondType()), int(bond.GetIsAromatic())))
    return (
        atom.GetSymbol(),
        atom.GetFormalCharge(),
        atom.GetTotalNumHs(),
        int(atom.GetIsAromatic()),
        tuple(sorted(neighbors)),
    )


def build_rc_mask_for_reactants(rxn_smiles: str) -> torch.Tensor:
    reactants_smi, product_smi = parse_reaction_smiles(rxn_smiles)
    react_mol = Chem.MolFromSmiles(reactants_smi)
    prod_mol = Chem.MolFromSmiles(product_smi)
    if react_mol is None or prod_mol is None:
        raise RuntimeError(f"Failed to parse reaction: {rxn_smiles}")

    react_env = {}
    for atom in react_mol.GetAtoms():
        map_num = atom.GetAtomMapNum()
        if map_num > 0:
            react_env[map_num] = atom_signature(atom)

    prod_env = {}
    for atom in prod_mol.GetAtoms():
        map_num = atom.GetAtomMapNum()
        if map_num > 0:
            prod_env[map_num] = atom_signature(atom)

    changed = set()
    for map_num in set(react_env) | set(prod_env):
        if react_env.get(map_num) != prod_env.get(map_num):
            changed.add(map_num)

    rc_mask = []
    for atom in react_mol.GetAtoms():
        rc_mask.append(atom.GetAtomMapNum() in changed)
    return torch.tensor(rc_mask, dtype=torch.bool)


def build_or_load_rc_masks(csv_path: Path, cache_path: Path) -> List[Optional[torch.Tensor]]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")
    df = pd.read_csv(csv_path)
    masks = []
    for rxn in df["reactants>reagents>production"].tolist():
        try:
            masks.append(build_rc_mask_for_reactants(rxn))
        except Exception:
            masks.append(None)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(masks, cache_path)
    return masks


def flatten_node_dataset(emb_list: List[torch.Tensor], mask_list: List[Optional[torch.Tensor]]):
    feats = []
    labels = []
    for emb, mask in zip(emb_list, mask_list):
        if emb is None or mask is None:
            continue
        if emb.size(0) != mask.numel():
            raise RuntimeError(f"Node count mismatch: emb={tuple(emb.shape)} mask={tuple(mask.shape)}")
        feats.append(emb.float())
        labels.append(mask.long())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def fit_graph_probe(train_x: torch.Tensor, train_y: np.ndarray, val_x: torch.Tensor, val_y: np.ndarray) -> Dict[str, float]:
    clf = LogisticRegression(max_iter=5000, multi_class="auto", n_jobs=-1, random_state=0)
    clf.fit(train_x.numpy(), train_y)
    pred = clf.predict(val_x.numpy())
    return {
        "accuracy": float(accuracy_score(val_y, pred)),
        "macro_f1": float(f1_score(val_y, pred, average="macro")),
    }


def fit_node_probe(train_x: torch.Tensor, train_y: torch.Tensor, val_x: torch.Tensor, val_y: torch.Tensor) -> Dict[str, float]:
    clf = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        max_iter=2000,
        tol=1e-3,
        class_weight="balanced",
        random_state=0,
    )
    clf.fit(train_x.numpy(), train_y.numpy())
    pred = clf.predict(val_x.numpy())
    if hasattr(clf, "predict_proba"):
        prob = clf.predict_proba(val_x.numpy())[:, 1]
    else:
        score = clf.decision_function(val_x.numpy())
        prob = 1.0 / (1.0 + np.exp(-score))
    return {
        "accuracy": float(accuracy_score(val_y.numpy(), pred)),
        "f1": float(f1_score(val_y.numpy(), pred)),
        "auroc": float(roc_auc_score(val_y.numpy(), prob)),
    }


def summarize_graph_cka(
    teacher_graph_val: Dict[str, torch.Tensor],
    student_repr: Dict,
    student_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    timesteps = student_repr["meta"]["timesteps"]
    layers = student_repr["meta"]["layers"]
    valid_indices = student_repr["meta"]["valid_indices"]

    for teacher_name, teacher_emb in teacher_graph_val.items():
        teacher_valid = teacher_emb[valid_indices].float()
        for layer in layers:
            for t_int in timesteps:
                student_emb = student_repr["graph_y"][layer][t_int].float()
                cka = linear_cka(student_emb, teacher_valid)
                rows.append(
                    {
                        "student": student_name,
                        "teacher": teacher_name,
                        "layer": layer,
                        "timestep": t_int,
                        "cka": cka,
                        "n_samples": len(valid_indices),
                    }
                )

    per_t = pd.DataFrame(rows)
    late_mean = (
        per_t.groupby(["student", "teacher", "layer"], as_index=False)["cka"]
        .mean()
        .rename(columns={"cka": "late_mean_cka"})
    )
    return per_t, late_mean


def draw_graph_heatmaps(late_mean_df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for student_name in sorted(late_mean_df["student"].unique()):
        sub_df = late_mean_df[late_mean_df["student"] == student_name]
        pivot = (
            sub_df.pivot(index="teacher", columns="layer", values="late_mean_cka")
            .sort_index()
            .sort_index(axis=1)
        )
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"L{int(v)}" for v in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(list(pivot.index))
        ax.set_title(student_name)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                ax.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        safe_name = student_name.lower().replace(" ", "_").replace("+", "plus")
        fig.savefig(output_dir / f"graph_cka_heatmap_{safe_name}.png", dpi=200)
        plt.close(fig)


def summarize_node_alignment(
    teacher_nodes: List[torch.Tensor],
    rc_masks: List[Optional[torch.Tensor]],
    student_repr: Dict,
    student_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    timesteps = student_repr["meta"]["timesteps"]
    layers = student_repr["meta"]["layers"]
    valid_indices = student_repr["meta"]["valid_indices"]

    for layer in layers:
        for t_int in timesteps:
            xs_all = []
            ys_all = []
            mask_all = []
            skipped = 0
            for sample_pos, raw_idx in enumerate(valid_indices):
                teacher_emb = teacher_nodes[raw_idx]
                student_emb = student_repr["node_x"][layer][t_int][sample_pos]
                rc_mask = rc_masks[raw_idx]
                if student_emb is None:
                    skipped += 1
                    continue
                if teacher_emb is None:
                    skipped += 1
                    continue
                if rc_mask is None:
                    skipped += 1
                    continue
                if student_emb.size(0) != teacher_emb.size(0):
                    skipped += 1
                    continue
                if student_emb.size(0) != rc_mask.numel():
                    skipped += 1
                    continue
                xs_all.append(student_emb.float())
                ys_all.append(teacher_emb.float())
                mask_all.append(rc_mask.bool())

            x_cat = torch.cat(xs_all, dim=0)
            y_cat = torch.cat(ys_all, dim=0)
            rc_cat = torch.cat(mask_all, dim=0)
            cos_all = F.cosine_similarity(x_cat, y_cat, dim=-1)

            scopes = {
                "all": torch.ones_like(rc_cat, dtype=torch.bool),
                "rc": rc_cat,
                "non_rc": ~rc_cat,
            }
            for scope_name, scope_mask in scopes.items():
                x_scope = x_cat[scope_mask]
                y_scope = y_cat[scope_mask]
                cos_scope = cos_all[scope_mask]
                rows.append(
                    {
                        "student": student_name,
                        "layer": layer,
                        "timestep": t_int,
                        "scope": scope_name,
                        "n_nodes": int(scope_mask.sum().item()),
                        "mean_cosine": float(cos_scope.mean().item()),
                        "cka": linear_cka(x_scope, y_scope),
                        "skipped_samples": skipped,
                        "n_samples": len(valid_indices) - skipped,
                    }
                )

    per_t = pd.DataFrame(rows)
    late_mean = (
        per_t.groupby(["student", "layer", "scope"], as_index=False)[["mean_cosine", "cka", "n_nodes"]]
        .mean()
        .rename(columns={"mean_cosine": "late_mean_cosine", "cka": "late_mean_cka", "n_nodes": "avg_nodes"})
    )
    return per_t, late_mean


def flatten_teacher_graph_assets(manifest: Dict, split: str) -> Dict[str, torch.Tensor]:
    return {
        name: load_tensor(paths[split]).float()
        for name, paths in manifest["teachers"]["graph"].items()
    }


def main() -> None:
    args = parse_args()
    manifest = load_json(Path(args.manifest))
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_csv = Path(manifest["labels"]["train_csv"])
    val_csv = Path(manifest["labels"]["val_csv"])
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    train_classes = train_df["class"].to_numpy()
    val_classes = val_df["class"].to_numpy()

    teacher_graph_train = flatten_teacher_graph_assets(manifest, "train")
    teacher_graph_val = flatten_teacher_graph_assets(manifest, "val")

    graph_probe_rows = []
    for teacher_name in sorted(teacher_graph_train):
        metrics = fit_graph_probe(
            teacher_graph_train[teacher_name],
            train_classes,
            teacher_graph_val[teacher_name],
            val_classes,
        )
        graph_probe_rows.append({"teacher": teacher_name, **metrics})
    graph_probe_df = pd.DataFrame(graph_probe_rows).sort_values("teacher")
    graph_probe_df.to_csv(output_dir / "graph_probe_metrics.csv", index=False)

    rc_train = build_or_load_rc_masks(train_csv, output_dir / "cache" / "rc_masks_train.pt")
    rc_val = build_or_load_rc_masks(val_csv, output_dir / "cache" / "rc_masks_val.pt")

    teacher_node_manifest = manifest["teachers"]["node"]["Uni-RXN"]
    teacher_nodes_train = load_tensor(teacher_node_manifest["train"])
    teacher_nodes_val = load_tensor(teacher_node_manifest["val"])
    train_node_x, train_node_y = flatten_node_dataset(teacher_nodes_train, rc_train)
    val_node_x, val_node_y = flatten_node_dataset(teacher_nodes_val, rc_val)
    node_probe_metrics = fit_node_probe(train_node_x, train_node_y, val_node_x, val_node_y)
    pd.DataFrame([node_probe_metrics]).to_csv(output_dir / "node_probe_metrics_unirxn.csv", index=False)

    graph_cka_per_t_frames = []
    graph_cka_late_frames = []
    node_align_per_t_frames = []
    node_align_late_frames = []
    student_meta_rows = []

    for student_name, student_info in manifest["students"].items():
        student_repr = load_tensor(student_info["repr"])
        student_meta_rows.append(
            {
                "student": student_name,
                "num_raw_samples": student_repr["meta"].get("num_raw_samples"),
                "num_valid_samples": student_repr["meta"].get("num_valid_samples"),
            }
        )

        graph_per_t, graph_late = summarize_graph_cka(teacher_graph_val, student_repr, student_name)
        graph_cka_per_t_frames.append(graph_per_t)
        graph_cka_late_frames.append(graph_late)

        node_per_t, node_late = summarize_node_alignment(teacher_nodes_val, rc_val, student_repr, student_name)
        node_align_per_t_frames.append(node_per_t)
        node_align_late_frames.append(node_late)

    graph_cka_per_t_df = pd.concat(graph_cka_per_t_frames, ignore_index=True)
    graph_cka_late_df = pd.concat(graph_cka_late_frames, ignore_index=True)
    node_align_per_t_df = pd.concat(node_align_per_t_frames, ignore_index=True)
    node_align_late_df = pd.concat(node_align_late_frames, ignore_index=True)

    graph_cka_per_t_df.to_csv(output_dir / "graph_cka_per_timestep.csv", index=False)
    graph_cka_late_df.to_csv(output_dir / "graph_cka_late_mean.csv", index=False)
    node_align_per_t_df.to_csv(output_dir / "node_alignment_per_timestep.csv", index=False)
    node_align_late_df.to_csv(output_dir / "node_alignment_late_mean.csv", index=False)
    pd.DataFrame(student_meta_rows).to_csv(output_dir / "student_valid_sample_counts.csv", index=False)

    draw_graph_heatmaps(graph_cka_late_df, output_dir / "figures")

    summary = {
        "graph_probe_csv": str(output_dir / "graph_probe_metrics.csv"),
        "node_probe_csv": str(output_dir / "node_probe_metrics_unirxn.csv"),
        "student_valid_counts_csv": str(output_dir / "student_valid_sample_counts.csv"),
        "graph_cka_per_timestep_csv": str(output_dir / "graph_cka_per_timestep.csv"),
        "graph_cka_late_mean_csv": str(output_dir / "graph_cka_late_mean.csv"),
        "node_alignment_per_timestep_csv": str(output_dir / "node_alignment_per_timestep.csv"),
        "node_alignment_late_mean_csv": str(output_dir / "node_alignment_late_mean.csv"),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
