"""
main.py — Entry point for the Water Pump RUL Algorithmic Analysis project.

Usage
-----
# With the real Kaggle CSV (recommended):
    python main.py --data /path/to/pump_rul_data.csv

# Without the real data (uses realistic synthetic dataset):
    python main.py

Dataset
-------
Real dataset: https://www.kaggle.com/datasets/anseldsouza/water-pump-rul-predictive-maintenance
  - Download the CSV, then pass its path with --data
  - Required columns: timestamp, sensor_00..sensor_51, rul
  - sensor_15 is all-NaN in the real data and is automatically dropped

Notes
-----
- No ML libraries used (no sklearn, torch, tensorflow, etc.)
- All algorithms are in algorithms.py
- Run `python algorithms.py` to verify toy-example correctness independently
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

# ── Project modules ──────────────────────────────────────────────────────────
from generate_data  import generate_pump_rul_dataset
from preprocessing  import (load_data, assign_rul_categories,
                             select_sensors, get_sensor_columns,
                             CATEGORY_NAMES)
from algorithms     import _verify_algorithms
from task1_segmentation import run_task1
from task2_clustering   import run_task2
from task3_kadane       import run_task3

OUTPUT_DIR = "/home/claude/pump_project/outputs"
FIGURE_DIR = "/home/claude/pump_project/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="Water Pump RUL — Algorithmic Time-Series Analysis"
    )
    parser.add_argument(
        "--data", default=None,
        help=(
            "Path to the real Kaggle CSV. Download from:\n"
            "  https://www.kaggle.com/datasets/anseldsouza/"
            "water-pump-rul-predictive-maintenance\n"
            "If omitted, a synthetic dataset is generated."
        )
    )
    args = parser.parse_args()

    # ── Step 0: Algorithm verification ───────────────────────────
    _verify_algorithms()

    # ── Step 1: Load data ─────────────────────────────────────────
    if args.data and os.path.exists(args.data):
        print(f"\nLoading real dataset from: {args.data}")
        try:
            df = load_data(args.data, n_rows=10_000)
        except ValueError as e:
            print(f"\nERROR: {e}")
            sys.exit(1)
    else:
        if args.data:
            print(f"\nWarning: '{args.data}' not found. "
                  "Generating synthetic dataset instead.")
        else:
            print("\nNo --data path provided. "
                  "Generating synthetic dataset (mirrors real dataset structure).")
        df = generate_pump_rul_dataset(n_rows=10_000)

    print(f"\nDataset shape   : {df.shape}")
    sensor_cols = get_sensor_columns(df)
    print(f"Sensor columns  : {len(sensor_cols)}  "
          f"({sensor_cols[0]} ... {sensor_cols[-1]})")
    print(f"RUL range       : {df['rul'].min():.1f} – {df['rul'].max():.1f} hours")

    # ── Step 2: RUL categories ────────────────────────────────────
    rul_cats, quantiles = assign_rul_categories(df["rul"])
    print(f"\nRUL quantiles   : Q10={quantiles['Q10']:.1f}  "
          f"Q50={quantiles['Q50']:.1f}  Q90={quantiles['Q90']:.1f}")
    uniq, counts = np.unique(rul_cats, return_counts=True)
    for u, c in zip(uniq, counts):
        print(f"  Cat {u} [{CATEGORY_NAMES[u]}]: "
              f"{c:5d} rows ({100*c/len(rul_cats):.1f}%)")

    # ── Step 3: Select 10 sensors ─────────────────────────────────
    selected_sensors = select_sensors(df, n=10)
    print(f"\nSelected sensors: {selected_sensors}")

    # ── Step 4: Run all three tasks ───────────────────────────────
    t1_results, t1_complexity = run_task1(df, rul_cats, selected_sensors)
    cluster_labels, t2_stats  = run_task2(df, rul_cats)
    t3_results                = run_task3(df, rul_cats)

    # ── Step 5: Save summary CSVs ─────────────────────────────────
    # Task 1
    pd.DataFrame({
        "sensor": selected_sensors,
        "segmentation_complexity": [t1_complexity[s] for s in selected_sensors],
    }).to_csv(f"{OUTPUT_DIR}/task1_complexity_summary.csv", index=False)

    # Task 2
    pd.DataFrame([{
        "cluster": c,
        "size": s["size"],
        "majority_cat": s["majority_cat"],
        "majority_cat_name": CATEGORY_NAMES[s["majority_cat"]],
        "purity": round(s["purity"], 4),
    } for c, s in t2_stats.items()]).to_csv(
        f"{OUTPUT_DIR}/task2_cluster_summary.csv", index=False)

    # Task 3 already saved inside run_task3()

    print("\n" + "=" * 60)
    print("  ALL TASKS COMPLETE")
    print(f"  Figures → {FIGURE_DIR}/")
    print(f"  CSVs    → {OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
