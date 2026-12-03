import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from evaluate_topk import (
    DEFAULT_TOPK,
    ensure_canonical_columns,
    prepare_dataframe,
    compute_topk,
)


def load_rc_mapping(mapping_path: Path) -> pd.DataFrame:
    """Load is_muilti_rc labels and assign product indices in row order."""
    df = pd.read_csv(mapping_path)
    if 'is_muilti_rc' not in df.columns:
        raise ValueError("The mapping file does not contain an 'is_muilti_rc' column.")

    rc_series = pd.to_numeric(df['is_muilti_rc'], errors='coerce')
    if rc_series.isna().any():
        invalid_count = int(rc_series.isna().sum())
        raise ValueError(f"The 'is_muilti_rc' column contains {invalid_count} non-numeric values.")

    mapping = pd.DataFrame(
        {
            'product_index': range(len(rc_series)),
            'is_muilti_rc': rc_series.astype(int).tolist(),
        }
    )
    return mapping


def evaluate_single_file(
    csv_path: Path,
    rc_mapping: pd.DataFrame,
    topk: Iterable[int],
) -> List[Dict[str, object]]:
    """Compute frequency-ranked Top-K accuracy grouped by RC label."""
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Input file is empty: {csv_path}")

    ensure_canonical_columns(df)
    product_order = (
        df[['product']]
        .drop_duplicates()
        .reset_index(drop=True)
        .assign(product_index=lambda frame: frame.index)
    )

    if len(product_order) != len(rc_mapping):
        min_len = min(len(product_order), len(rc_mapping))
        if len(product_order) > len(rc_mapping):
            print(
                f"Warning: {csv_path.name} contains {len(product_order)} products, but the mapping covers "
                f"only {len(rc_mapping)}. RC metrics will use the first {min_len} products."
            )
            product_order = product_order.iloc[:min_len].copy()
        else:
            print(
                f"Warning: the mapping provides {len(rc_mapping)} RC labels. Only the first {min_len} "
                f"products in {csv_path.name} will be evaluated."
            )
            rc_mapping = rc_mapping.iloc[:min_len].copy()

    valid_products = set(product_order['product'])
    df = df[df['product'].isin(valid_products)].copy()

    df = df.merge(product_order, on='product', how='left')
    df = df.merge(rc_mapping, on='product_index', how='left')

    missing_products = df['is_muilti_rc'].isna().sum()
    if missing_products:
        unique_missing = df.loc[df['is_muilti_rc'].isna(), 'product'].nunique()
        raise ValueError(
            f"{unique_missing} products still lack RC labels after row-order alignment."
        )

    df['is_muilti_rc'] = df['is_muilti_rc'].astype(int)

    results: List[Dict[str, object]] = []
    for rc_value in sorted(df['is_muilti_rc'].unique()):
        df_rc = df.loc[df['is_muilti_rc'] == rc_value].copy()
        if df_rc.empty:
            continue

        df_sorted, total_products, ground_truths = prepare_dataframe(
            df_rc,
            'frequency',
            ascending=False,
        )
        report = compute_topk(df_sorted, list(topk), total_products, ground_truths)
        for entry in report:
            results.append(
                {
                    'csv_file': csv_path.name,
                    'rc_label': rc_value,
                    'top_k': entry['top_k'],
                    'hits': entry['hits'],
                    'total_products': entry['total'],
                    'accuracy': entry['accuracy'],
                }
            )

        print(f"\nFile {csv_path.name} | RC={rc_value} | products: {total_products}")
        for entry in report:
            print(
                f"Top-{entry['top_k']:<3} : hits={entry['hits']:<5} "
                f"total={entry['total']:<5} accuracy={entry['accuracy']:.2f}%"
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute frequency-ranked Top-K accuracy grouped by the 'is_muilti_rc' label."
        )
    )
    # RC mapping file
    parser.add_argument(
        '--mapping',
        type=Path,
        required=True,
        help="RC mapping CSV containing an 'is_muilti_rc' column.",
    )
    # Prediction CSV files to evaluate
    parser.add_argument(
        'csv_files',
        type=Path,
        nargs='+',
        help='One or more prediction CSV files to evaluate.',
    )
    parser.add_argument(
        '--topk',
        type=int,
        nargs='+',
        default=DEFAULT_TOPK,
        help=f'Top-K values to evaluate; default: {DEFAULT_TOPK}.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Optional output CSV for RC-grouped results.',
    )

    args = parser.parse_args()

    rc_mapping = load_rc_mapping(args.mapping)
    if rc_mapping.empty:
        raise ValueError('The RC mapping is empty.')

    print(
        f"Loaded RC labels for {len(rc_mapping)} products; starting evaluation..."
    )

    aggregated: List[Dict[str, object]] = []
    for csv_path in args.csv_files:
        print(f"\n===== Processing {csv_path.name} =====")
        file_results = evaluate_single_file(csv_path, rc_mapping, args.topk)
        aggregated.extend(file_results)

    if args.output and aggregated:
        output_df = pd.DataFrame(aggregated)
        output_df.to_csv(args.output, index=False)
        print(f"\nResults written to {args.output}")


if __name__ == '__main__':
    main()
