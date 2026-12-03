import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm


DEFAULT_TOPK = [1, 3, 5, 10]
PRESET_SCORE_COLUMNS: List[Tuple[str, bool]] = [
    ('frequency_prob', False),
    ('fusion_freq_last50mean_arith', False),
    ('combo_freq_laststep_power_05', False),
    ('combo_freq_laststep_priority', False),
    ('combo_freq_tailmax_priority', False),
    ('combo_freq_laststep_entropy_switch', False),
    ('combo_freq_tailmax_superboost', False),
    ('combo_freq_laststep_entropy_penalty', False),
    ('combo_freq_laststep_diff_gate_strict', False),
    ('combo_freq_prodalign_lin_08_02', False),
    ('combo_freq_laststep_gate_08', False),
]
NON_SCORE_COLUMNS = {
    'trajectory_index',
    'sample_idx',
    'product_sample_count',
    'confidence',
    'ranking_score',
    'true_canonical',
    'pred_canonical',
}
ASCENDING_KEYWORDS = ('rank', 'loss', 'error', 'distance')


def canonicalize_smiles(smi: str) -> str:
    """Return canonical SMILES or a sentinel if parsing fails."""
    if not smi or pd.isna(smi):
        return 'INVALID_SMILES'
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return 'INVALID_SMILES'
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return 'INVALID_SMILES'


def ensure_canonical_columns(df: pd.DataFrame) -> None:
    """Ensure canonical SMILES columns exist to avoid repeated progress operations."""
    missing = []
    if 'true_canonical' not in df.columns:
        missing.append('true_canonical')
    if 'pred_canonical' not in df.columns:
        missing.append('pred_canonical')

    if not missing:
        return

    tqdm.pandas(desc='Canonicalising SMILES')
    if 'true_canonical' in missing:
        df['true_canonical'] = df['true'].progress_apply(canonicalize_smiles)
    if 'pred_canonical' in missing:
        df['pred_canonical'] = df['pred'].progress_apply(canonicalize_smiles)


def infer_ascending(column_name: str) -> bool:
    """Infer whether lower values imply better ranking for the given column."""
    lower = column_name.lower()
    return any(keyword in lower for keyword in ASCENDING_KEYWORDS)


def gather_score_columns(df: pd.DataFrame, include_frequency: bool = True) -> List[Tuple[str, bool]]:
    """Collect candidate score columns with their suggested sort order."""
    candidates: List[Tuple[str, bool]] = []
    if include_frequency:
        candidates.append(('frequency', False))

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


def prepare_dataframe(
    df: pd.DataFrame,
    score_column: str,
    ascending: bool,
) -> tuple[pd.DataFrame, int, Dict[str, str]]:
    """Replicate origin_analyze ranking: canonicalise, score and group-sort."""
    ensure_canonical_columns(df)

    total_products = df['product'].nunique()
    ground_truths = (
        df.drop_duplicates(subset=['product'])
        .set_index('product')['true_canonical']
        .to_dict()
    )

    if score_column.lower() == 'frequency':
        counts = df.groupby(['product', 'pred_canonical'])[
            'pred_canonical'].transform('count')
        total_per_product = df.groupby(
            'product')['pred_canonical'].transform('count')
        df['confidence'] = counts / total_per_product.replace(0, pd.NA)
        df_unique = df.drop_duplicates(
            subset=['product', 'pred_canonical']).copy()
        df_unique['ranking_score'] = df_unique['confidence']
        ascending_order = False
    else:
        if score_column not in df.columns:
            available = ', '.join(df.columns)
            raise ValueError(
                f"Column '{score_column}' not found. Available columns include: {available}")
        df_unique = df.drop_duplicates(
            subset=['product', 'pred_canonical']).copy()
        df_unique['ranking_score'] = pd.to_numeric(
            df_unique[score_column], errors='coerce')
        ascending_order = ascending
        if ascending_order:
            df_unique['ranking_score'] = df_unique['ranking_score'].fillna(float('inf'))
        else:
            df_unique['ranking_score'] = df_unique['ranking_score'].fillna(float('-inf'))

    df_sorted = df_unique.sort_values(
        ['product', 'ranking_score'], ascending=[True, ascending_order])
    return df_sorted, total_products, ground_truths


def compute_topk(
    df_sorted: pd.DataFrame,
    topks: List[int],
    total_products: int,
    ground_truth: Dict[str, str],
) -> List[Dict[str, float]]:
    if total_products == 0:
        raise ValueError('No products available for evaluation.')

    results = []
    for k in topks:
        topk_df = df_sorted.groupby('product').head(k)
        merged = topk_df.merge(
            pd.Series(ground_truth, name='ground_truth'),
            left_on='product',
            right_index=True,
        )
        hits = merged[merged['pred_canonical'] ==
                      merged['ground_truth']]['product'].nunique()
        accuracy = (hits / total_products) * 100 if total_products > 0 else 0.0
        results.append({'top_k': k, 'hits': hits,
                       'total': total_products, 'accuracy': accuracy})

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Compute Top-k accuracy for RetroBridge samples (origin_analyze style).')
    parser.add_argument('csv_file', type=str,
                        help='Path to the samples CSV file.')
    parser.add_argument(
        '--score_column',
        type=str,
        default='preset',
        help=("Column used for ranking; use 'frequency' for plain counts, 'preset' (default) for baseline plus curated combos, "
              "or 'all' to evaluate every numeric score column."),
    )
    parser.add_argument(
        '--topk',
        type=int,
        nargs='+',
        default=DEFAULT_TOPK,
        help='Top-k values to evaluate.',
    )
    parser.add_argument(
        '--ascending',
        action='store_true',
        help='Sort scores in ascending order (default: descending or heuristic when using --score_column all).',
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Optional path to save the report CSV.',
    )

    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    if df.empty:
        raise ValueError('Input CSV is empty')

    total_products = df['product'].nunique()
    if total_products == 0:
        raise ValueError('No products found in CSV')

    print(
        f"Loaded {len(df)} rows covering {total_products} products from {args.csv_file}")

    score_choice = args.score_column.lower()
    aggregate_rows: List[Dict[str, object]] = []

    if score_choice == 'preset':
        print(f"Evaluating preset score columns: {len(PRESET_SCORE_COLUMNS)} entries")
        for column, suggested_ascending in PRESET_SCORE_COLUMNS:
            ascending = args.ascending if args.ascending else suggested_ascending
            if column not in df.columns:
                print(f"Skipping preset column '{column}' (not found in CSV)")
                continue
            df_sorted, total_products, ground_truths = prepare_dataframe(
                df, column, ascending)
            report = compute_topk(df_sorted, args.topk, total_products, ground_truths)
            print(f"\n[Score: {column}] ascending={ascending}")
            for row in report:
                print(
                    f"Top-{row['top_k']:<3} : hits={row['hits']:<4} total={row['total']:<4} accuracy={row['accuracy']:.2f}%"
                )
                row_with_meta = dict(row)
                row_with_meta['score_column'] = column
                row_with_meta['ascending'] = ascending
                aggregate_rows.append(row_with_meta)

    elif score_choice == 'all':
        score_columns = gather_score_columns(df)
        print(f"Evaluating {len(score_columns)} score columns...")
        for column, suggested_ascending in score_columns:
            ascending = args.ascending if args.ascending else suggested_ascending
            try:
                df_sorted, total_products, ground_truths = prepare_dataframe(
                    df, column, ascending)
            except ValueError as exc:
                print(f"Skipping column '{column}': {exc}")
                continue

            report = compute_topk(df_sorted, args.topk, total_products, ground_truths)
            print(f"\n[Score: {column}] ascending={ascending}")
            for row in report:
                print(
                    f"Top-{row['top_k']:<3} : hits={row['hits']:<4} total={row['total']:<4} accuracy={row['accuracy']:.2f}%"
                )
                row_with_meta = dict(row)
                row_with_meta['score_column'] = column
                row_with_meta['ascending'] = ascending
                aggregate_rows.append(row_with_meta)
    else:
        df_sorted, total_products, ground_truths = prepare_dataframe(
            df, args.score_column, args.ascending)
        report = compute_topk(df_sorted, args.topk, total_products, ground_truths)

        print('\nTop-k accuracy report:')
        for row in report:
            print(
                f"Top-{row['top_k']:<3} : hits={row['hits']:<4} total={row['total']:<4} accuracy={row['accuracy']:.2f}%"
            )
            row_with_meta = dict(row)
            row_with_meta['score_column'] = args.score_column
            row_with_meta['ascending'] = args.ascending
            aggregate_rows.append(row_with_meta)

    if args.output:
        if aggregate_rows:
            os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
            pd.DataFrame(aggregate_rows).to_csv(args.output, index=False)
            print(f"Saved report to {args.output}")
        else:
            print('No results to save; output file not written.')


if __name__ == '__main__':
    main()
