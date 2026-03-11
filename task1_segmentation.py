"""
task1_segmentation.py
Task 1 — Divide-and-Conquer Segmentation on 10 selected sensors.

Steps
-----
1. Select 10 sensors (uniform stride across available sensor_XX columns)
2. Compute adaptive threshold per sensor (fraction of that sensor's variance)
3. Run D&C segmentation on each sensor's 10,000-point signal
4. Visualise: per-sensor plot + combined 10-panel grid
5. Compute and visualise Segmentation Complexity Scores
6. Discuss relationship of complexity scores to RUL categories
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from preprocessing import sensor_array, CATEGORY_NAMES
from algorithms import dc_segment, segmentation_complexity_score

FIGURE_DIR = "/home/claude/pump_project/figures"

# Fraction of per-sensor variance used as the split threshold.
# Lowering → more segments (finer resolution).
# 0.30 gives a good complexity spread across sensor types.
THRESHOLD_FRACTION = 0.30

CAT_COLORS = {0: "#d62728", 1: "#ff7f0e", 2: "#2ca02c", 3: "#1f77b4"}


def _adaptive_threshold(signal: np.ndarray, fraction: float = THRESHOLD_FRACTION) -> float:
    return float(np.var(signal) * fraction)


def run_task1(df, rul_categories, selected_sensors) -> tuple:
    print("\n" + "=" * 60)
    print("TASK 1 — Divide-and-Conquer Segmentation")
    print("=" * 60)

    complexity_scores = {}
    all_results = {}

    # ── Combined 10-panel figure ──────────────────────────────────
    fig_grid, axes = plt.subplots(10, 1, figsize=(18, 44))
    fig_grid.suptitle(
        "Task 1 — D&C Segmentation on 10 Selected Sensors\n"
        "(coloured background = RUL category; dashed lines = segment boundaries)",
        fontsize=13, y=0.998
    )

    for idx, sensor in enumerate(selected_sensors):
        sig = sensor_array(df, sensor)
        thresh = _adaptive_threshold(sig)
        segs = dc_segment(sig.copy(), 0, len(sig), thresh)
        score = segmentation_complexity_score(segs)

        complexity_scores[sensor] = score
        all_results[sensor] = {"threshold": thresh, "segments": segs,
                               "n_segments": score}

        # Individual figure
        fig_s, ax_s = plt.subplots(figsize=(16, 3.2))
        _draw_segmentation(ax_s, sig, segs, rul_categories, sensor, score)
        fig_s.tight_layout()
        fig_s.savefig(f"{FIGURE_DIR}/task1_{sensor}.png", dpi=100)
        plt.close(fig_s)

        # Grid panel
        _draw_segmentation(axes[idx], sig, segs, rul_categories, sensor, score)

        print(f"  {sensor}: threshold={thresh:.4f}  segments={score:5d}")

    # Legend on grid figure
    patches = [mpatches.Patch(color=CAT_COLORS[c], label=CATEGORY_NAMES[c])
               for c in range(4)]
    fig_grid.legend(handles=patches, loc="upper right", fontsize=9,
                    title="RUL Category", bbox_to_anchor=(0.995, 0.996))
    fig_grid.tight_layout(rect=[0, 0, 1, 0.997])
    fig_grid.savefig(f"{FIGURE_DIR}/task1_all_sensors.png", dpi=100,
                     bbox_inches="tight")
    plt.close(fig_grid)

    # ── Complexity bar chart ──────────────────────────────────────
    _plot_complexity_bar(complexity_scores)

    print("\n  Complexity Scores (descending):")
    for s, sc in sorted(complexity_scores.items(), key=lambda x: -x[1]):
        bar = "█" * (sc // max(1, max(complexity_scores.values()) // 30))
        print(f"    {s}: {sc:5d}  {bar}")

    return all_results, complexity_scores


def _draw_segmentation(ax, signal, segs, rul_categories, sensor_name, score):
    n = len(signal)
    t = np.arange(n)
    ymin, ymax = float(np.nanmin(signal)), float(np.nanmax(signal))

    # Background shading per RUL category
    for cat in range(4):
        mask = rul_categories == cat
        ax.fill_between(t, ymin, ymax, where=mask,
                        alpha=0.13, color=CAT_COLORS[cat])

    ax.plot(t, signal, color="black", linewidth=0.45, alpha=0.85)

    # Segment boundaries
    for seg in segs:
        ax.axvline(x=seg[0], color="navy", linewidth=0.5,
                   alpha=0.45, linestyle="--")

    ax.set_title(f"{sensor_name}  |  Segments = {score}", fontsize=9, pad=2)
    ax.set_ylabel("Value", fontsize=7)
    ax.set_xlabel("Time index", fontsize=7)
    ax.set_xlim(0, n)
    ax.tick_params(labelsize=6)


def _plot_complexity_bar(complexity_scores):
    sensors = list(complexity_scores.keys())
    scores  = [complexity_scores[s] for s in sensors]
    colors  = plt.cm.viridis(np.linspace(0.15, 0.92, len(sensors)))

    fig, ax = plt.subplots(figsize=(13, 5))
    bars = ax.bar(sensors, scores, color=colors,
                  edgecolor="black", linewidth=0.5)
    ax.set_title(
        "Task 1 — Segmentation Complexity Scores (Number of Segments per Sensor)",
        fontsize=12
    )
    ax.set_xlabel("Sensor", fontsize=10)
    ax.set_ylabel("Number of Segments", fontsize=10)
    ax.tick_params(axis="x", rotation=45)
    for bar, sc in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, str(sc),
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGURE_DIR}/task1_complexity_bar.png", dpi=100)
    plt.close(fig)
    print("  [Task 1] Complexity bar chart saved.")


if __name__ == "__main__":
    from generate_data import generate_pump_rul_dataset
    from preprocessing import assign_rul_categories, select_sensors
    df = generate_pump_rul_dataset()
    rul_cats, _ = assign_rul_categories(df["rul"])
    sensors_10 = select_sensors(df, n=10)
    run_task1(df, rul_cats, sensors_10)
