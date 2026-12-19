# ChronoScale

**Predictive 15-minute infrastructure bottleneck forecaster and streaming alert engine.**

ChronoScale predicts enterprise Virtual Machine CPU saturation **15 minutes (3 intervals) in advance** from 5-minute hardware telemetry (GWA-T-12 Bitbrains), giving autoscaling infrastructure lead time before sudden workload bursts cause lag or outages.

## Why It Exists

Reactive scaling alarms fire too late—once CPU saturates, provisioning new instances takes minutes while throughput stalls. ChronoScale frames proactive scaling as an imbalanced binary classification problem over engineered temporal momentum features, paired with a stateful O(1) streaming feature engine to prevent training-serving skew.

## Held-Out Test Results (20 VMs, Strict Chronological Split)

| Model | Accuracy (Trap) | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Majority-Class Dummy | 0.8935 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1065 |
| Logistic Regression (`C=10.0`, `t=0.89`) | 0.9892 | 0.9526 | 0.9459 | 0.9492 | 0.9906 | 0.9454 |
| **HistGradientBoosting (`lr=0.05`, `depth=6`, `t=0.79`)** | **0.9923** | **0.9718** | **0.9557** | **0.9637** | **0.9990** | **0.9927** |

* **Exposes the Accuracy Trap:** Bottlenecks make up `10.65%` of test intervals; a dummy baseline achieves `89.35%` accuracy while missing 100% of bottlenecks.
* **Zero Temporal Leakage:** Every VM is split chronologically (`70% train / 15% val / 15% test`) without shuffling. Both the saturation cutoff ($\mu_{\text{train}} + 1.5\sigma_{\text{train}}$) and `StandardScaler` are fitted strictly on training data.

## Engineering Highlights

* **Config-Driven & Typed:** YAML configurations validated with Pydantic (`configs/bitbrains.yaml`).
* **Online/Offline Feature Parity:** `StreamingFeatureEngine` maintains a bounded `deque(maxlen=6)` per VM and is verified by `pytest` to match the offline pandas pipeline within `1e-9`.
* **CLI Interface:** Built with Typer (`chronoscale train`, `evaluate`, `serve`).

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest -v
ruff check .
chronoscale --help
```

## Roadmap

- [x] Config-driven package skeleton & CLI
- [x] Batch + O(1) streaming feature parity engine + `pytest` verification
- [ ] `ingest.py`, `train.py`, `evaluate.py` + leakage guard tests
- [ ] FastAPI `/v1/telemetry/{vm_id}` inference endpoint + Docker + GitHub Actions CI
- [ ] Shadow-mode telemetry replay & rolling drift monitor