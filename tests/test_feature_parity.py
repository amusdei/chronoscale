# This test feeds the same synthetic 5-minute telemetry into both your offline pandas 
# pipeline (features_batch.py) and your stateful $O(1)$ ring buffer (features_stream.py), 
# asserting that every single one of the 24 features matches within 1e-9.



from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from chronoscale.features_batch import FEATURE_COLS, build_batch_features
from chronoscale.features_stream import StreamingFeatureEngine, TelemetryTick


def _make_synthetic_telemetry(n_steps: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    start = datetime(2026, 1, 1, 8, 0, 0)
    rows = []
    for vm_id in ("vm-001", "vm-002"):
        for i in range(n_steps):
            rows.append(
                {
                    "vm_id": vm_id,
                    "datetime": start + timedelta(minutes=5 * i),
                    "cpu_pct": float(rng.uniform(5.0, 95.0)),
                    "mem_cap_kb": 8_000_000.0,
                    "mem_use_kb": float(rng.uniform(1_000_000.0, 7_000_000.0)),
                    "disk_read_kbs": float(rng.uniform(0.0, 500.0)),
                    "disk_write_kbs": float(rng.uniform(0.0, 1200.0)),
                    "net_rx_kbs": float(rng.uniform(0.0, 900.0)),
                    "net_tx_kbs": float(rng.uniform(0.0, 600.0)),
                }
            )
    return pd.DataFrame(rows)


def test_streaming_engine_matches_batch_pipeline() -> None:
    raw_df = _make_synthetic_telemetry(n_steps=12)
    batch_df = build_batch_features(raw_df, include_target=False)

    engine = StreamingFeatureEngine()
    streamed_rows = []
    for record in raw_df.to_dict(orient="records"):
        tick = TelemetryTick(**record)
        feats = engine.push(tick)
        if feats is not None:
            streamed_rows.append({"vm_id": tick.vm_id, "datetime": tick.datetime, **feats})

    stream_df = pd.DataFrame(streamed_rows)
    assert len(stream_df) == len(batch_df)

    for col in FEATURE_COLS:
        assert stream_df[col].to_numpy() == pytest.approx(
            batch_df[col].to_numpy(), rel=1e-9, abs=1e-9
        ), f"Parity mismatch on feature: {col}"