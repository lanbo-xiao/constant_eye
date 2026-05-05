#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute train/test appearance group averages and append to CSV."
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


Train_Appearance_Names = [
    # "original",
    "carla_toy_like",
    "dawn_sunrise",
    "heavy_snow",
    "light_dust",
    "motion_blur",
]

Test_Appearance_Names = [
    "dappled_light",
    "digital_noise",
    "dusk_sunset",
    "heavy_rain",
    "vintage_photo",
]


def compute_group_average(df: pd.DataFrame, appearance_names: List[str], group_name: str) -> pd.Series:
    """Compute average for a group of appearances."""
    mask = df["appearance"].isin(appearance_names)
    numeric_cols = df.select_dtypes(include=["number"]).columns.difference(["token", "appearance"])
    
    avg_row = {col: None for col in df.columns}
    avg_row["token"] = f"average_{group_name}"
    avg_row["appearance"] = group_name
    for col in numeric_cols:
        avg_row[col] = df.loc[mask, col].mean()
    
    return pd.Series(avg_row)


def main() -> None:
    args = parse_args()
    csv_path = args.csv_file
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "appearance" not in df.columns or "token" not in df.columns:
        raise ValueError("CSV must contain 'token' and 'appearance' columns.")

    # Filter out average rows (keep only original data)
    original_df = df[~df["token"].str.startswith("average_", na=False)]
    
    # Compute train and test averages
    train_avg = compute_group_average(original_df, Train_Appearance_Names, "train_appearance")
    test_avg = compute_group_average(original_df, Test_Appearance_Names, "test_appearance")
    
    # Append to original dataframe
    augmented_df = pd.concat([df, pd.DataFrame([train_avg, test_avg])], ignore_index=True)

    output_path = args.output_file if args.output_file is not None else csv_path
    augmented_df.to_csv(output_path, index=False)
    print(f"Saved augmented CSV with train/test averages to {output_path}")


if __name__ == "__main__":
    main()
