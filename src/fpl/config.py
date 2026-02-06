"""Configuration loading from config.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def load_config(config_path: Path | None = None) -> dict:
    """Load configuration from YAML file."""
    path = config_path or PROJECT_ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)
