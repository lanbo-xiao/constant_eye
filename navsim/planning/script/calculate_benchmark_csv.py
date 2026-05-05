#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-appearance metric averages and append to CSV."
    )
    parser.add_argument(
        "--csv_file",
        type=Path,
        required=True,
        help="Path to the benchmark CSV file (e.g., pdm_score_benchmark output).",
    )
    parser.add_argument(
        "--output_file",
        type=Path,
        default=None,
        help="Optional path to save the augmented CSV. Defaults to overwrite input.",
    )
    return parser.parse_args()


def compute_appearance_averages(df: pd.DataFrame, exclude_cols: List[str]) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=["number"]).columns.difference(exclude_cols)
    if numeric_cols.empty:
        raise ValueError("No numeric columns found for averaging.")

    grouped = df.groupby("appearance", sort=False)[numeric_cols].mean()

    avg_rows = []
    for appearance, row in grouped.iterrows():
        avg_row = {col: None for col in df.columns}
        avg_row["token"] = f"average_{appearance}"
        avg_row["appearance"] = appearance
        for col in numeric_cols:
            avg_row[col] = row[col]
        avg_rows.append(avg_row)

    return pd.DataFrame(avg_rows, columns=df.columns)


def main() -> None:
    args = parse_args()
    csv_path = args.csv_file
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "appearance" not in df.columns or "token" not in df.columns:
        raise ValueError("CSV must contain 'token' and 'appearance' columns.")

    exclude_cols = ["token", "appearance"]
    avg_df = compute_appearance_averages(df, exclude_cols)

    augmented_df = pd.concat([df, avg_df], ignore_index=True)

    output_path = args.output_file if args.output_file is not None else csv_path
    augmented_df.to_csv(output_path, index=False)
    print(f"Saved augmented CSV with per-appearance averages to {output_path}")


if __name__ == "__main__":
    main()
