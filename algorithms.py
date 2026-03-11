"""
algorithms.py
Core algorithmic implementations — NO machine-learning libraries used.

Algorithms
----------
1. Divide-and-Conquer Segmentation   dc_segment()
2. Divide-and-Conquer Top-Down Clustering  dc_cluster()
3. Kadane's Maximum Subarray         kadane()  +  preprocess_for_kadane()

All algorithms are implemented from scratch using only NumPy.
"""

import numpy as np


# ============================================================
#  1. DIVIDE-AND-CONQUER SEGMENTATION
# ============================================================

def dc_segment(signal: np.ndarray, start: int, end: int,
               threshold: float, segments: list = None) -> list:
    """
    Recursively segment a 1-D signal by variance threshold.

    Parameters
    ----------
    signal    : 1-D float array (full signal; only [start:end] is examined)
    start     : inclusive left index
    end       : exclusive right index
    threshold : float — variance above this triggers a split
    segments  : accumulator list (None on first call)

    Returns
    -------
    segments : list of (start, end, mean, variance) tuples
               'end' is exclusive, so the segment covers signal[start:end]

    Complexity
    ----------
    Time : O(n log n) average — recurrence T(n)=2T(n/2)+O(n)
    Space: O(log n) call-stack depth
    """
    if segments is None:
        segments = []

    length = end - start
    if length < 2:
        v = 0.0
        m = float(signal[start]) if length == 1 else 0.0
        segments.append((start, end, m, v))
        return segments

    window = signal[start:end]
    # Replace any residual NaN with the window mean before computing variance
    if np.isnan(window).any():
        window = np.where(np.isnan(window), np.nanmean(window), window)

    var = float(np.var(window))
    mean = float(np.mean(window))

    if var <= threshold:
        # Base case: stable segment
        segments.append((start, end, mean, var))
    else:
        mid = (start + end) // 2
        dc_segment(signal, start, mid, threshold, segments)
        dc_segment(signal, mid, end, threshold, segments)

    return segments


def segmentation_complexity_score(segments: list) -> int:
    """Number of resulting segments — used as a complexity proxy."""
    return len(segments)


# ============================================================
#  2. DIVIDE-AND-CONQUER TOP-DOWN CLUSTERING
# ============================================================

def _total_variance(data: np.ndarray, indices: np.ndarray) -> float:
    """Sum of per-feature variances for the rows in `indices`."""
    if len(indices) < 2:
        return 0.0
    return float(np.sum(np.var(data[indices], axis=0)))


def _split_on_max_variance_feature(data: np.ndarray,
                                   indices: np.ndarray) -> tuple:
    """
    Split cluster `indices` along the feature with highest variance.
    Partition at the feature's median value.

    Returns (left_indices, right_indices).
    Guarantees non-empty partitions by falling back to a 50/50 index split.
    """
    if len(indices) < 2:
        return indices, np.array([], dtype=int)

    subset = data[indices]                       # shape (m, d)
    variances = np.var(subset, axis=0)           # shape (d,)
    feat = int(np.argmax(variances))
    median_val = float(np.median(subset[:, feat]))

    mask = subset[:, feat] <= median_val
    left  = indices[mask]
    right = indices[~mask]

    # Safety: ensure both halves are non-empty
    if len(left) == 0 or len(right) == 0:
        half = len(indices) // 2
        left, right = indices[:half], indices[half:]

    return left, right


def dc_cluster(data: np.ndarray, k: int = 4) -> np.ndarray:
    """
    Divide-and-Conquer top-down clustering.

    Repeatedly splits the highest-variance cluster until k clusters exist.
    No ML library used.

    Parameters
    ----------
    data : ndarray shape (n_samples, n_features)  — should be pre-normalised
    k    : desired number of clusters

    Returns
    -------
    labels : ndarray shape (n_samples,), integer cluster ids 0..k-1

    Complexity
    ----------
    Time : O(k * n * d)   — k split rounds, each O(n*d)
    Space: O(n)
    """
    n = data.shape[0]
    clusters = [np.arange(n)]          # start with one cluster = all points

    while len(clusters) < k:
        # Pick the cluster with the highest total feature variance
        variances = [_total_variance(data, c) for c in clusters]
        worst = int(np.argmax(variances))

        if variances[worst] == 0.0 or len(clusters[worst]) < 2:
            break   # Cannot split further

        left, right = _split_on_max_variance_feature(data, clusters[worst])
        clusters.pop(worst)
        clusters.append(left)
        clusters.append(right)

    # Assign integer labels
    labels = np.zeros(n, dtype=int)
    for cid, idx in enumerate(clusters):
        labels[idx] = cid

    return labels


# ============================================================
#  3. KADANE'S MAXIMUM SUBARRAY
# ============================================================

def kadane(x: np.ndarray) -> tuple:
    """
    Kadane's algorithm — O(n) time, O(1) space.

    Finds the contiguous subarray of x with the maximum sum.

    Parameters
    ----------
    x : 1-D float array (may contain negative values)

    Returns
    -------
    max_sum   : float — sum of the maximum subarray
    start_idx : int   — inclusive start index
    end_idx   : int   — inclusive end index
    """
    n = len(x)
    if n == 0:
        return 0.0, 0, 0

    max_sum      = float(x[0])
    current_sum  = float(x[0])
    best_start   = 0
    best_end     = 0
    current_start = 0

    for i in range(1, n):
        v = float(x[i])
        if current_sum + v < v:
            # Starting fresh is better
            current_sum   = v
            current_start = i
        else:
            current_sum += v

        if current_sum > max_sum:
            max_sum    = current_sum
            best_start = current_start
            best_end   = i

    return max_sum, best_start, best_end


def preprocess_for_kadane(signal: np.ndarray) -> np.ndarray:
    """
    Compute the mean-centred absolute first-difference of a sensor signal.

        d[i] = |signal[i] - signal[i-1]|        (absolute first-difference)
        x[i] = d[i] - mean(d)                   (mean-centred)

    The result x has length n-1 and is suitable for Kadane's algorithm:
    positive values mark time steps where variability exceeds the average.

    Parameters
    ----------
    signal : 1-D float array (NaN-free; call sensor_array() first)

    Returns
    -------
    x : 1-D float array of length len(signal)-1
    """
    signal = np.asarray(signal, dtype=float)
    diffs = np.abs(np.diff(signal))      # |signal[i] - signal[i-1]|
    x = diffs - np.mean(diffs)           # centre around zero
    return x


# ============================================================
#  TOY-EXAMPLE VERIFICATION
# ============================================================

def _verify_algorithms():
    print("=" * 58)
    print("  TOY EXAMPLE VERIFICATION")
    print("=" * 58)

    # ── 1. Segmentation ──────────────────────────────────────
    print("\n[1] Divide-and-Conquer Segmentation")
    toy = np.array([1.0, 1.1, 1.05, 5.0, 5.2, 4.8, 1.0, 1.1])
    segs = dc_segment(toy, 0, len(toy), threshold=0.5)
    print(f"  Signal : {toy.tolist()}")
    print(f"  Threshold=0.5 → {len(segs)} segments")
    for s in segs:
        print(f"    [{s[0]}:{s[1]}]  mean={s[2]:.3f}  var={s[3]:.4f}")
    assert len(segs) >= 3, "Expected at least 3 segments for bi-modal signal"
    print("  ✓ Segmentation verified.")

    # ── 2. Clustering ────────────────────────────────────────
    print("\n[2] Divide-and-Conquer Clustering")
    rng = np.random.default_rng(0)
    toy_data = np.vstack([
        rng.normal([0,  0],  0.3, (5, 2)),
        rng.normal([10, 10], 0.3, (5, 2)),
        rng.normal([0,  10], 0.3, (5, 2)),
        rng.normal([10, 0],  0.3, (5, 2)),
    ])
    labels = dc_cluster(toy_data, k=4)
    print(f"  20 points in 4 tight natural clusters → labels: {labels.tolist()}")
    sizes = [int((labels == c).sum()) for c in range(4)]
    print(f"  Cluster sizes: {sizes}")
    assert all(s == 5 for s in sizes), "Expected 5 points per cluster"
    print("  ✓ Clustering verified.")

    # ── 3. Kadane ────────────────────────────────────────────
    print("\n[3] Kadane's Maximum Subarray")
    toy_k = np.array([-2.0, 1.0, -3.0, 4.0, -1.0, 2.0, 1.0, -5.0, 4.0])
    ms, si, ei = kadane(toy_k)
    print(f"  Array  : {toy_k.tolist()}")
    print(f"  MaxSum : {ms}  Start : {si}  End : {ei}")
    print(f"  Subarray: {toy_k[si:ei+1].tolist()}  (expected [4,-1,2,1] sum=6)")
    assert ms == 6.0 and si == 3 and ei == 6, "Kadane result mismatch!"
    print("  ✓ Kadane verified.")

    print("\n" + "=" * 58)
    print("  All toy-example verifications PASSED.")
    print("=" * 58)


if __name__ == "__main__":
    _verify_algorithms()
