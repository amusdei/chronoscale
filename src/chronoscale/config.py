from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    n_vms: int = Field(default=20, ge=1)
    interval_minutes: int = Field(default=5, ge=1)
    horizon_steps: int = Field(default=3, ge=1)
    threshold_sigma: float = Field(default=1.5, gt=0.0)


class ChronoScaleConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    data: DataConfig = Field(default_factory=DataConfig)


def load_config(path: Path | str = Path("configs/bitbrains.yaml")) -> ChronoScaleConfig:
    """Load and validate a ChronoScale YAML configuration file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ChronoScaleConfig.model_validate(raw)