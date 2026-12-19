import numpy as np
import pandas as pd

FEATURE_COLS: list[str] = [
    "cpu_pct",
    "mem_usage_pct",
    "disk_read_kbs",
    "disk_write_kbs",
    "net_rx_kbs",
    "net_tx_kbs",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "cpu_lag_1",
    "cpu_lag_2",
    "cpu_lag_3",
    "disk_write_lag_1",
    "disk_write_lag_2",
    "disk_write_lag_3",
    "net_rx_lag_1",
    "net_rx_lag_2",
    "net_rx_lag_3",
    "cpu_roll_mean_3",
    "cpu_roll_std_3",
    "cpu_roll_mean_6",
    "disk_write_roll_mean_3",
    "cpu_delta_1",
    "disk_write_delta_1",
]

RAW_COL_MAP: dict[str, str] = {
    "CPU usage [%]": "cpu_pct",
    "Memory capacity provisioned [KB]": "mem_cap_kb",
    "Memory usage [KB]": "mem_use_kb",
    "Disk read throughput [KB/s]": "disk_read_kbs",
    "Disk write throughput [KB/s]": "disk_write_kbs",
    "Network received throughput [KB/s]": "net_rx_kbs",
    "Network transmitted throughput [KB/s]": "net_tx_kbs",
}


def build_batch_features(
    df: pd.DataFrame,
    horizon_steps: int = 3,
    include_target: bool = True,
) -> pd.DataFrame:
    """Compute per-VM temporal features and optional future target alignment."""
    out = df.rename(columns=RAW_COL_MAP).copy()
    out = out.sort_values(["vm_id", "datetime"]).reset_index(drop=True)

    # 1. Normalized memory ratio
    out["mem_usage_pct"] = np.where(
        out["mem_cap_kb"] > 0,
        (out["mem_use_kb"] / out["mem_cap_kb"]) * 100.0,
        0.0,
    )

    # 2. Cyclical calendar features
    hour = out["datetime"].dt.hour
    out["day_of_week"] = out["datetime"].dt.dayofweek
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    # 3. Per-VM lags, rolling windows, and deltas (isolated by vm_id)
    g = out.groupby("vm_id", sort=False)

    for lag in (1, 2, 3):
        out[f"cpu_lag_{lag}"] = g["cpu_pct"].shift(lag)
        out[f"disk_write_lag_{lag}"] = g["disk_write_kbs"].shift(lag)
        out[f"net_rx_lag_{lag}"] = g["net_rx_kbs"].shift(lag)

    out["cpu_roll_mean_3"] = g["cpu_pct"].transform(lambda s: s.rolling(3).mean())
    out["cpu_roll_std_3"] = g["cpu_pct"].transform(lambda s: s.rolling(3).std(ddof=1))
    out["cpu_roll_mean_6"] = g["cpu_pct"].transform(lambda s: s.rolling(6).mean())
    out["disk_write_roll_mean_3"] = g["disk_write_kbs"].transform(lambda s: s.rolling(3).mean())

    out["cpu_delta_1"] = out["cpu_pct"] - out["cpu_lag_1"]
    out["disk_write_delta_1"] = out["disk_write_kbs"] - out["disk_write_lag_1"]

    # 4. Future horizon alignment
    required_cols = list(FEATURE_COLS)
    if include_target:
        out["future_cpu_15m"] = g["cpu_pct"].shift(-horizon_steps)
        required_cols.append("future_cpu_15m")

    return out.dropna(subset=required_cols).reset_index(drop=True)