import math
from collections import deque
from datetime import datetime

import numpy as np
from pydantic import BaseModel, Field


class TelemetryTick(BaseModel):
    vm_id: str
    datetime: datetime
    cpu_pct: float = Field(ge=0.0)
    mem_cap_kb: float = Field(ge=0.0)
    mem_use_kb: float = Field(ge=0.0)
    disk_read_kbs: float = Field(ge=0.0)
    disk_write_kbs: float = Field(ge=0.0)
    net_rx_kbs: float = Field(ge=0.0)
    net_tx_kbs: float = Field(ge=0.0)


class StreamingFeatureEngine:
    """Stateful O(1) per-VM ring buffer producing online/offline parity features."""

    WINDOW_SIZE = 6  # Required for cpu_roll_mean_6 (30-min window at 5-min ticks)

    def __init__(self) -> None:
        self._buffers: dict[str, deque[TelemetryTick]] = {}

    def push(self, tick: TelemetryTick) -> dict[str, float] | None:
        """Ingest one 5-min tick; return the 24-feature dict once 6 ticks exist."""
        buf = self._buffers.setdefault(tick.vm_id, deque(maxlen=self.WINDOW_SIZE))
        buf.append(tick)

        if len(buf) < self.WINDOW_SIZE:
            return None

        cur = buf[-1]
        lag1, lag2, lag3 = buf[-2], buf[-3], buf[-4]

        mem_usage_pct = (
            (cur.mem_use_kb / cur.mem_cap_kb) * 100.0 if cur.mem_cap_kb > 0 else 0.0
        )

        hour = cur.datetime.hour
        hour_sin = math.sin(2.0 * math.pi * hour / 24.0)
        hour_cos = math.cos(2.0 * math.pi * hour / 24.0)
        day_of_week = float(cur.datetime.weekday())

        cpu_last_3 = np.array([buf[-3].cpu_pct, buf[-2].cpu_pct, cur.cpu_pct], dtype=np.float64)
        cpu_last_6 = np.array([item.cpu_pct for item in buf], dtype=np.float64)
        disk_last_3 = np.array(
            [buf[-3].disk_write_kbs, buf[-2].disk_write_kbs, cur.disk_write_kbs],
            dtype=np.float64,
        )

        return {
            "cpu_pct": cur.cpu_pct,
            "mem_usage_pct": mem_usage_pct,
            "disk_read_kbs": cur.disk_read_kbs,
            "disk_write_kbs": cur.disk_write_kbs,
            "net_rx_kbs": cur.net_rx_kbs,
            "net_tx_kbs": cur.net_tx_kbs,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "day_of_week": day_of_week,
            "cpu_lag_1": lag1.cpu_pct,
            "cpu_lag_2": lag2.cpu_pct,
            "cpu_lag_3": lag3.cpu_pct,
            "disk_write_lag_1": lag1.disk_write_kbs,
            "disk_write_lag_2": lag2.disk_write_kbs,
            "disk_write_lag_3": lag3.disk_write_kbs,
            "net_rx_lag_1": lag1.net_rx_kbs,
            "net_rx_lag_2": lag2.net_rx_kbs,
            "net_rx_lag_3": lag3.net_rx_kbs,
            "cpu_roll_mean_3": float(cpu_last_3.mean()),
            "cpu_roll_std_3": float(cpu_last_3.std(ddof=1)),
            "cpu_roll_mean_6": float(cpu_last_6.mean()),
            "disk_write_roll_mean_3": float(disk_last_3.mean()),
            "cpu_delta_1": cur.cpu_pct - lag1.cpu_pct,
            "disk_write_delta_1": cur.disk_write_kbs - lag1.disk_write_kbs,
        }