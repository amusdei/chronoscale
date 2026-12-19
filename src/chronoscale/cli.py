from pathlib import Path
from typing import Annotated

import typer

from chronoscale.config import load_config

DEFAULT_CONFIG = Path("configs/bitbrains.yaml")
DEFAULT_BUNDLE = Path("artifacts/chronoscale_gb_v1.joblib")

app = typer.Typer(
    name="chronoscale",
    help="Predictive 15-minute infrastructure bottleneck forecaster and alert engine.",
    no_args_is_help=True,
)


@app.command()
def train(
    config: Annotated[Path, typer.Option(help="Path to YAML config.")] = DEFAULT_CONFIG,
) -> None:
    """Ingest Bitbrains telemetry, train baselines + HistGradientBoosting, and save bundle."""
    cfg = load_config(config)
    horizon_min = cfg.data.horizon_steps * cfg.data.interval_minutes
    typer.echo(
        f"Loaded config: {cfg.data.n_vms} VMs | horizon={horizon_min}m "
        f"| sigma={cfg.data.threshold_sigma}"
    )
    typer.echo("Next step: wire chronoscale.train.run_training(cfg)")


@app.command()
def evaluate(
    bundle: Annotated[Path, typer.Option(help="Model bundle.")] = DEFAULT_BUNDLE,
) -> None:
    """Score held-out test split once and export metrics + permutation importance."""
    typer.echo(f"Ready to evaluate bundle: {bundle}")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8000,
) -> None:
    """Start the FastAPI streaming inference service."""
    typer.echo(f"Ready to serve ChronoScale API on http://{host}:{port}")


if __name__ == "__main__":
    app()