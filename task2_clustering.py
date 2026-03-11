"""
task2_clustering.py
Task 2 — Divide-and-Conquer Top-Down Clustering.

Steps
-----
1. Build normalised feature matrix from ALL available sensor columns
   (sensor_15 / any all-NaN column is already removed by load_data)
2. Cluster 10,000 time instances into k=4 clusters
3. Evaluate each cluster against true RUL categories (majority class / purity)
4. Visualise: stacked-bar composition + manual PCA scatter
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

from preprocessing import get_sensor_columns, CATEGORY_NAMES
from algorithms import dc_cluster

FIGURE_DIR = "/home/claude/pump_project/figures"
K = 4

CAT_COLORS  = {0: "#d62728", 1: "#ff7f0e", 2: "#2ca02c", 3: "#1f77b4"}
CLUS_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]


def run_task2(df, rul_categories) -> tuple:
    print("\n" + "=" * 60)
    print("TASK 2 — Divide-and-Conquer Clustering")
    print("=" * 60)

    sensor_cols = get_sensor_columns(df)
    X = df[sensor_cols].to_numpy(dtype=np.float64)

    # Z-score normalisation (per feature) — no sklearn
    col_means = X.mean(axis=0)
    col_stds  = X.std(axis=0)
    col_stds[col_stds == 0] = 1.0          # avoid division by zero
    X_norm = (X - col_means) / col_stds

    print(f"  Feature matrix: {X_norm.shape[0]} rows × {X_norm.shape[1]} features")
    print(f"  Clustering into K={K} clusters ...")

    labels = dc_cluster(X_norm, k=K)

    # ── Per-cluster analysis ──────────────────────────────────────
    cluster_stats = {}
    print("\n  Cluster composition (true RUL categories):")

    for c in range(K):
        idx = np.where(labels == c)[0]
        cat_counts = Counter(rul_categories[idx].tolist())
        majority_cat   = max(cat_counts, key=cat_counts.get)
        majority_count = cat_counts[majority_cat]
        purity = majority_count / len(idx) if len(idx) else 0.0

        cluster_stats[c] = {
            "size": len(idx),
            "cat_counts": dict(sorted(cat_counts.items())),
            "majority_cat": majority_cat,
            "majority_count": majority_count,
            "purity": purity,
        }

        print(f"\n  Cluster {c}  (n={len(idx)}):")
        for cat in range(4):
            cnt = cat_counts.get(cat, 0)
            pct = cnt / len(idx) * 100 if len(idx) else 0.0
            bar = "█" * max(1, int(pct // 3))
            print(f"    Cat {cat} [{CATEGORY_NAMES[cat][:22]:22s}]: "
                  f"{cnt:5d} ({pct:5.1f}%) {bar}")
        print(f"    → Majority: Cat {majority_cat} "
              f"[{CATEGORY_NAMES[majority_cat]}]  "
              f"purity={purity:.2%}")

    # ── Summary table ─────────────────────────────────────────────
    print("\n  Summary:")
    print(f"  {'Cluster':>8} | {'Size':>6} | {'Majority Category':30} | {'Purity':>7}")
    print("  " + "-" * 58)
    for c, s in cluster_stats.items():
        print(f"  {c:>8} | {s['size']:>6} | "
              f"{CATEGORY_NAMES[s['majority_cat']]:30} | {s['purity']:>6.2%}")

    # ── Figures ───────────────────────────────────────────────────
    _plot_cluster_composition(cluster_stats)
    _plot_pca_scatter(X_norm, labels, rul_categories)

    return labels, cluster_stats


def _plot_cluster_composition(cluster_stats):
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = np.zeros(K)

    for cat in range(4):
        vals = np.array([
            cluster_stats[c]["cat_counts"].get(cat, 0) /
            cluster_stats[c]["size"] * 100
            for c in range(K)
        ])
        ax.bar(range(K), vals, bottom=bottom,
               color=CAT_COLORS[cat], label=CATEGORY_NAMES[cat],
               edgecolor="white", linewidth=0.6)
        bottom += vals

    ax.set_xticks(range(K))
    ax.set_xticklabels(
        [f"Cluster {c}\n(n={cluster_stats[c]['size']})" for c in range(K)])
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_title("Task 2 — RUL Category Distribution per Cluster", fontsize=13)
    ax.legend(title="RUL Category", bbox_to_anchor=(1.01, 1), loc="upper left",
              fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{FIGURE_DIR}/task2_cluster_composition.png", dpi=100,
                bbox_inches="tight")
    plt.close(fig)
    print("  [Task 2] Cluster composition chart saved.")


def _plot_pca_scatter(X_norm, labels, rul_categories):
    """Manual PCA (2 components via NumPy eigen-decomposition)."""
    cov     = np.cov(X_norm.T)               # (d, d)
    eigvals, eigvecs = np.linalg.eigh(cov)   # ascending order
    order   = np.argsort(eigvals)[::-1]
    pc1     = eigvecs[:, order[0]]
    pc2     = eigvecs[:, order[1]]
    proj1   = X_norm @ pc1
    proj2   = X_norm @ pc2

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: D&C cluster labels
    ax = axes[0]
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(proj1[m], proj2[m], c=CLUS_COLORS[c], s=2,
                   alpha=0.35, label=f"Cluster {c}")
    ax.set_title("Coloured by D&C Cluster Label", fontsize=11)
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.legend(markerscale=5, fontsize=8)

    # Right: true RUL categories
    ax = axes[1]
    for cat in range(4):
        m = rul_categories == cat
        ax.scatter(proj1[m], proj2[m], c=CAT_COLORS[cat], s=2,
                   alpha=0.35, label=CATEGORY_NAMES[cat])
    ax.set_title("Coloured by True RUL Category", fontsize=11)
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.legend(markerscale=5, fontsize=8)

    fig.suptitle(
        "Task 2 — Manual PCA Projection of 10,000 Instances (2 Components)",
        fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{FIGURE_DIR}/task2_scatter.png", dpi=100)
    plt.close(fig)
    print("  [Task 2] PCA scatter plot saved.")


if __name__ == "__main__":
    from generate_data import generate_pump_rul_dataset
    from preprocessing import assign_rul_categories
    df = generate_pump_rul_dataset()
    rul_cats, _ = assign_rul_categories(df["rul"])
    run_task2(df, rul_cats)
