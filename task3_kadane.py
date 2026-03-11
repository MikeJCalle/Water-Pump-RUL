"""
task3_kadane.py
Task 3 — Kadane's Maximum Subarray Analysis across ALL sensor columns.

Steps
-----
1. For each sensor: compute |first-diff| - mean  →  x[i]
2. Run Kadane's algorithm to find the max-deviation interval
3. For each interval: check which RUL categories fall inside it
4. Rank sensors as early-warning indicators (low RUL dominance)
5. Visualise: dominant-category bar chart, sensor heatmap, top-N example plots
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import get_sensor_columns, sensor_array, CATEGORY_NAMES
from algorithms import kadane, preprocess_for_kadane

FIGURE_DIR = "/home/claude/pump_project/figures"
CAT_COLORS = {0: "#d62728", 1: "#ff7f0e", 2: "#2ca02c", 3: "#1f77b4"}


def run_task3(df, rul_categories) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("TASK 3 — Kadane's Maximum Subarray Analysis")
    print("=" * 60)

    sensor_cols = get_sensor_columns(df)
    n_total = len(df)
    records = []

    for sensor in sensor_cols:
        sig = sensor_array(df, sensor)
        x   = preprocess_for_kadane(sig)           # length n-1

        max_sum, si, ei = kadane(x)

        # Map Kadane window back to the original time axis.
        # The diff shifts indices by +1 (diff[i] = sig[i+1]-sig[i]),
        # so the window [si, ei] in x corresponds to [si+1, ei+1] in sig.
        orig_start = si + 1
        orig_end   = ei + 1   # inclusive

        interval_cats = rul_categories[orig_start: orig_end + 1]
        if len(interval_cats) == 0:
            interval_cats = rul_categories[si: ei + 1]

        cat_counts    = np.bincount(interval_cats, minlength=4)
        dominant_cat  = int(np.argmax(cat_counts))
        dominant_pct  = float(cat_counts[dominant_cat]) / len(interval_cats) * 100
        midpoint_frac = (orig_start + orig_end) / 2.0 / n_total

        records.append({
            "sensor":         sensor,
            "max_sum":        max_sum,
            "start_idx":      orig_start,
            "end_idx":        orig_end,
            "interval_len":   orig_end - orig_start + 1,
            "dominant_cat":   dominant_cat,
            "dominant_pct":   dominant_pct,
            "midpoint_frac":  midpoint_frac,
            "cat0_pct":       float(cat_counts[0]) / len(interval_cats) * 100,
            "cat1_pct":       float(cat_counts[1]) / len(interval_cats) * 100,
            "cat2_pct":       float(cat_counts[2]) / len(interval_cats) * 100,
            "cat3_pct":       float(cat_counts[3]) / len(interval_cats) * 100,
        })

    results = pd.DataFrame(records)

    # ── Print summary ─────────────────────────────────────────────
    print(f"\n  {'Sensor':<12} {'MaxSum':>11} {'Start':>7} {'End':>7} "
          f"{'DomCat':>7} {'DomPct':>8} {'MidFrac':>9}")
    print("  " + "-" * 65)
    for _, row in results.iterrows():
        print(f"  {row['sensor']:<12} {row['max_sum']:>11.2f} "
              f"{row['start_idx']:>7} {row['end_idx']:>7} "
              f"{row['dominant_cat']:>7} {row['dominant_pct']:>7.1f}% "
              f"{row['midpoint_frac']:>9.3f}")

    # ── Early-warning sensors: dominant_cat in {0,1} ─────────────
    low_rul = results[results["dominant_cat"].isin([0, 1])].copy()
    low_rul = low_rul.sort_values("dominant_pct", ascending=False)
    print(f"\n  Sensors with max-deviation window in LOW RUL "
          f"(category 0 or 1)  — {len(low_rul)} sensors:")
    for _, row in low_rul.iterrows():
        print(f"    {row['sensor']}: [{CATEGORY_NAMES[row['dominant_cat']]}]  "
              f"{row['dominant_pct']:.1f}%  "
              f"midpoint={row['midpoint_frac']:.3f}")

    # ── Figures ───────────────────────────────────────────────────
    _plot_dominant_cat_bar(results)
    _plot_sensor_heatmap(results, sensor_cols)
    _plot_top_example_sensors(results, df, rul_categories, n=6)

    out_path = "/home/claude/pump_project/outputs/task3_kadane_results.csv"
    results.to_csv(out_path, index=False)
    print(f"  [Task 3] Results saved → {out_path}")

    return results


def _plot_dominant_cat_bar(results):
    counts = results["dominant_cat"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        [CATEGORY_NAMES[c] for c in counts.index],
        counts.values,
        color=[CAT_COLORS[c] for c in counts.index],
        edgecolor="black", linewidth=0.6
    )
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.2, str(v),
                ha="center", va="bottom", fontsize=10)
    ax.set_title(
        "Task 3 — Dominant RUL Category in Max-Deviation Interval\n"
        f"(across all {len(results)} sensor columns)", fontsize=12)
    ax.set_ylabel("Number of Sensors", fontsize=10)
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(f"{FIGURE_DIR}/task3_dominant_cat.png", dpi=100)
    plt.close(fig)
    print("  [Task 3] Dominant-category bar chart saved.")


def _plot_sensor_heatmap(results, sensor_cols):
    """Heatmap: percentage of each RUL category inside each sensor's window."""
    n = len(results)
    mat = results[["cat0_pct", "cat1_pct", "cat2_pct", "cat3_pct"]].to_numpy()

    fig_h = max(8, n * 0.22)
    fig, ax = plt.subplots(figsize=(8, fig_h))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)

    ax.set_xticks(range(4))
    ax.set_xticklabels(
        [f"Cat {c}\n{CATEGORY_NAMES[c][:14]}" for c in range(4)], fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(results["sensor"].tolist(), fontsize=5)
    ax.set_title(
        "Task 3 — RUL Category % in Max-Deviation Window\n"
        "(per sensor; green=high %)", fontsize=11)
    plt.colorbar(im, ax=ax, label="% of interval")
    fig.tight_layout()
    fig.savefig(f"{FIGURE_DIR}/task3_heatmap.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    print("  [Task 3] Heatmap saved.")


def _plot_top_example_sensors(results, df, rul_categories, n=6):
    top = results.nlargest(n, "max_sum")
    fig, axes = plt.subplots(n, 1, figsize=(16, n * 3.6))
    if n == 1:
        axes = [axes]

    for ax, (_, row) in zip(axes, top.iterrows()):
        sensor = row["sensor"]
        sig = sensor_array(df, sensor)
        x   = preprocess_for_kadane(sig)
        si, ei = int(row["start_idx"]) - 1, int(row["end_idx"]) - 1
        si = max(0, si)
        t  = np.arange(len(x))

        ax.plot(t, x, color="steelblue", linewidth=0.55, alpha=0.8, label="x[i]")
        ax.axvspan(si, ei, alpha=0.28, color="red",
                   label=f"Max window [{si}:{ei}]")
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_title(
            f"{sensor}  |  MaxSum={row['max_sum']:.2f}  "
            f"DomCat={int(row['dominant_cat'])} "
            f"[{CATEGORY_NAMES[int(row['dominant_cat'])]}] "
            f"({row['dominant_pct']:.0f}%)",
            fontsize=9
        )
        ax.set_ylabel("x[i]", fontsize=8)
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)

    fig.suptitle(
        "Task 3 — Kadane Max-Deviation Windows (Top 6 Sensors by Max Sum)",
        fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{FIGURE_DIR}/task3_example_sensors.png", dpi=100)
    plt.close(fig)
    print("  [Task 3] Example sensor plots saved.")


if __name__ == "__main__":
    from generate_data import generate_pump_rul_dataset
    from preprocessing import assign_rul_categories
    df = generate_pump_rul_dataset()
    rul_cats, _ = assign_rul_categories(df["rul"])
    run_task3(df, rul_cats)
