import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from rdkit import Chem
from tqdm import tqdm


def canonicalize_smiles(smiles):
    """Return canonical SMILES or empty string when invalid."""
    if not smiles or pd.isna(smiles):
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        mol = None
    if mol is None:
        return ""
    return Chem.MolToSmiles(mol, canonical=True)


def smi_tokenizer(smiles):
    """Tokenize a SMILES string following MolecularTransformer conventions."""
    import re

    pattern = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
    tokens = re.findall(pattern, smiles)
    return " ".join(tokens)


def load_translator(mol_trans_dir, model_path, beam_size, batch_size, gpu):
    """Load MolecularTransformer translator with provided configuration."""
    mol_trans_dir = mol_trans_dir.resolve()
    sys.path.insert(0, str(mol_trans_dir))

    # torchtext compatibility shim for newer versions (>=0.9)
    try:
        import torchtext
        needs_legacy = False
        if not hasattr(torchtext, "data"):
            needs_legacy = True
        else:
            dataset_cls = getattr(torchtext.data, "Dataset", None)
            if dataset_cls is None:
                needs_legacy = True
        if needs_legacy:
            from torchtext import legacy  # type: ignore[attr-defined]
            torchtext.data = legacy.data  # type: ignore[attr-defined]
    except ImportError as exc:
        raise ImportError("torchtext is required to run MolecularTransformer.") from exc

    import onmt.opts
    from onmt.translate.translator import build_translator

    parser = argparse.ArgumentParser(add_help=False)
    onmt.opts.add_md_help_argument(parser)
    onmt.opts.translate_opts(parser)

    if model_path is None:
        model_path = mol_trans_dir / "models" / "MIT_mixed_augm_model_average_20.pt"

    translate_cli = [
        "-model",
        str(model_path),
        "-src",
        "input.txt",
        "-output",
        "pred.txt",
        "-replace_unk",
        "-max_length",
        "200",
        "-beam_size",
        str(beam_size),
        "-batch_size",
        str(batch_size),
        "-gpu",
        str(gpu),
        "-fast",
    ]

    translator_opt = parser.parse_args(translate_cli)
    translator = build_translator(translator_opt, report_score=False)
    return translator, translator_opt


def run_forward_model(translator, translator_opt, reactants):
    """Run forward model once per reactant string and return predicted products."""
    unique_reactants = list(dict.fromkeys(reactants))
    mapped = {}

    total = len(unique_reactants)
    progress = tqdm(total=total, desc="Forward validating", unit="rxn")

    valid_pairs = []
    for reactant in unique_reactants:
        if reactant is None:
            mapped[reactant] = ""
            progress.update(1)
            continue
        trimmed = reactant.strip()
        if not trimmed:
            mapped[reactant] = ""
            progress.update(1)
            continue
        valid_pairs.append((reactant, trimmed))

    chunk_size = max(int(getattr(translator_opt, "batch_size", 32)), 1)
    attn_debug = getattr(translator_opt, "attn_debug", False)

    for start in range(0, len(valid_pairs), chunk_size):
        batch_pairs = valid_pairs[start:start + chunk_size]
        tokenized = [smi_tokenizer(trimmed) for _, trimmed in batch_pairs]
        _, batch_predictions = translator.translate(
            src_data_iter=tokenized,
            batch_size=translator_opt.batch_size,
            attn_debug=attn_debug,
        )

        for (reactant, _), pred_list in zip(batch_pairs, batch_predictions):
            if not pred_list:
                mapped[reactant] = ""
            else:
                product = pred_list[0].strip().replace(" ", "")
                mapped[reactant] = product
            progress.update(1)

    progress.close()
    return mapped


def compute_topk_metrics(df, topk):
    """
    Compute Top-k coverage/accuracy per product after:
      1) Deduplicating predictions by canonical SMILES.
      2) Ranking unique predictions by frequency (tie-breaker: earliest sample_idx/rank/index).
    Coverage and accuracy are identical here (product-level hit rate).
    """
    coverage_hits = defaultdict(int)
    total_products = df["product"].nunique()

    grouped = df.groupby("product", sort=False)
    for _, group in grouped:
        if group.empty:
            continue

        freq = group.groupby("pred_canonical").size()
        any_correct = group.groupby("pred_canonical")["is_correct"].any()

        if "sample_idx" in group.columns:
            tie_breaker = group.groupby("pred_canonical")["sample_idx"].min()
        elif "rank" in group.columns:
            tie_breaker = group.groupby("pred_canonical")["rank"].min()
        else:
            tie_breaker = group.groupby("pred_canonical").apply(lambda g: g.index.min())

        order = (
            pd.DataFrame({"freq": freq, "correct": any_correct, "tie": tie_breaker})
            .sort_values(["freq", "tie"], ascending=[False, True], kind="mergesort")
        )
        correctness = order["correct"].tolist()

        for k in topk:
            k_index = min(k, len(correctness))
            if k_index and any(correctness[:k_index]):
                coverage_hits[k] += 1

    coverage = {
        k: (coverage_hits[k] / total_products) * 100 if total_products else 0.0
        for k in topk
    }
    # Product-level accuracy equals coverage in this setup.
    accuracy = dict(coverage)
    return coverage, accuracy


def main():
    parser = argparse.ArgumentParser(
        description="Compute frequency-sorted top-k accuracy with MolecularTransformer verification.",
    )
    parser.add_argument("csv_file", type=Path, help="Path to the RetroBridge samples CSV file.")
    parser.add_argument(
        "--mol_trans_dir",
        type=Path,
        default=Path("./MolecularTransformer-master"),
        help="Directory containing MolecularTransformer source.",
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=None,
        help="Override path to the MolecularTransformer model checkpoint.",
    )
    parser.add_argument(
        "--beam_size",
        type=int,
        default=5,
        help="Beam size for the forward model.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for the forward model.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=-1,
        help="GPU id for inference (-1 for CPU).",
    )
    parser.add_argument(
        "--topk",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
        help="Top-k values to evaluate.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to persist per-row evaluation results.",
    )

    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    if df.empty:
        raise ValueError("Input CSV is empty.")

    required_columns = set(["product", "pred", "true"])
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    tqdm.pandas(desc="Canonicalising")
    df["pred_canonical"] = df["pred"].progress_apply(canonicalize_smiles)
    df["true_canonical"] = df["true"].progress_apply(canonicalize_smiles)
    df["product_canonical"] = df["product"].progress_apply(canonicalize_smiles)

    translator, translator_opt = load_translator(
        args.mol_trans_dir, args.model_path, args.beam_size, args.batch_size, args.gpu
    )

    forward_map = run_forward_model(translator, translator_opt, df["pred"].dropna())
    df["forward_product"] = df["pred"].map(forward_map).fillna("")
    df["forward_product_canonical"] = df["forward_product"].progress_apply(canonicalize_smiles)

    df["exact_match"] = df["pred_canonical"] == df["true_canonical"]
    df["forward_match"] = df["forward_product_canonical"] == df["product_canonical"]
    df["is_correct"] = df["exact_match"] | df["forward_match"]

    topk_values = sorted(set(args.topk))
    coverage, accuracy = compute_topk_metrics(df, topk_values)

    print("\nTop-k coverage (frequency sorted):")
    for k in topk_values:
        print("Top-{:<2}: {:.2f}%".format(k, coverage[k]))

    print("\nTop-k accuracy (frequency sorted):")
    for k in topk_values:
        print("Top-{:<2}: {:.2f}%".format(k, accuracy[k]))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print("Saved per-row evaluation to {}".format(args.output))


if __name__ == "__main__":
    main()
