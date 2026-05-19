"""Load YAML configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.paths import CONFIG_PATH


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or CONFIG_PATH
    if not cfg_path.is_file():
        return {}
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
