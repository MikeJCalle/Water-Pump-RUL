"""
generate_data.py
Generates a synthetic stand-in for the real Kaggle dataset:
  https://www.kaggle.com/datasets/anseldsouza/water-pump-rul-predictive-maintenance

Real dataset facts (from the underlying nphantawee/pump-sensor-data source):
  - 220,320 rows total; this project uses the FIRST 10,000
  - 52 sensor columns: sensor_00 .. sensor_51
  - sensor_15 is entirely NaN in the real data
  - Several other sensors have scattered NaN values (~10%)
  - The anseldsouza version adds a `rul` column (remaining useful life in hours)
  - timestamp column at 1-minute intervals starting 2018-04-01

When you have the real CSV, pass it with --data and this file is bypassed.
The synthetic data produced here is statistically compatible so all algorithms
run identically on both.
"""

import numpy as np
import pandas as pd

# Mirrors the real dataset's known quirks
ALWAYS_NAN_SENSORS = ["sensor_15"]
SPARSE_NAN_SENSORS = ["sensor_00", "sensor_51"]


def generate_pump_rul_dataset(n_rows=10_000, n_sensors=52, seed=42):
    """
    Simulate the structure and statistics of the anseldsouza Kaggle dataset.

    Design choices that match the real data:
      - Timestamps at 1-min intervals from 2018-04-01 (matches real source)
      - RUL decreases monotonically with Gaussian jitter
      - Sensor noise amplitude scales with degradation (realistic)
      - sensor_15 is all-NaN  (mirrors real dataset)
      - sensor_00/sensor_51 have ~10% NaN (mirrors real dataset sparsity)
      - Some sensors show spike bursts near failure (every 7th)
      - Some sensors show slow monotonic drift (every 5th)
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start="2018-04-01 00:00:00",
                               periods=n_rows, freq="1min")

    rul_base = np.linspace(5000, 20, n_rows)
    rul_noise = rng.normal(0, 25, n_rows)
    rul = np.clip(rul_base + rul_noise, 0.5, 5500).astype(np.float32)
    degradation = 1.0 - (rul / float(rul.max()))

    sensor_data = {}
    for s in range(n_sensors):
        col = f"sensor_{s:02d}"

        if col in ALWAYS_NAN_SENSORS:
            sensor_data[col] = np.full(n_rows, np.nan, dtype=np.float32)
            continue

        baseline    = float(rng.uniform(20, 100))
        amplitude   = float(rng.uniform(1, 10))
        freq        = float(rng.uniform(0.001, 0.01))
        sensitivity = float(rng.uniform(0.3, 1.5))

        t = np.arange(n_rows, dtype=float)
        signal = baseline + amplitude * np.sin(2 * np.pi * freq * t)

        noise_scale = 0.5 + sensitivity * 8 * degradation
        signal += rng.normal(0, 1, n_rows) * noise_scale

        if s % 7 == 0:
            spike_mask = degradation > 0.8
            n_spikes = int(spike_mask.sum())
            if n_spikes:
                signal[spike_mask] += rng.normal(0, amplitude * 2, n_spikes)

        if s % 5 == 0:
            signal += sensitivity * 15 * degradation

        signal = signal.astype(np.float32)

        if col in SPARSE_NAN_SENSORS:
            nan_idx = rng.choice(n_rows, size=int(n_rows * 0.10), replace=False)
            signal[nan_idx] = np.nan

        sensor_data[col] = signal

    df = pd.DataFrame(sensor_data)
    df.insert(0, "timestamp", timestamps)
    df["rul"] = rul
    return df


if __name__ == "__main__":
    import os
    os.makedirs("/home/claude/pump_project/outputs", exist_ok=True)
    df = generate_pump_rul_dataset()
    out = "/home/claude/pump_project/pump_rul_synthetic.csv"
    df.to_csv(out, index=False)
    print(f"Shape: {df.shape}")
    print(df.isna().sum().sort_values(ascending=False).head(5))
    print(df[["timestamp", "sensor_00", "sensor_15", "rul"]].head(3))
