from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and require a mapping at its root."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"YAML file not found: {source}")
    with source.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"YAML root must be a mapping: {source}")
    return payload


def load_scenarios(directory: str | Path) -> list[dict[str, Any]]:
    """Load all scenario definitions in deterministic filename order."""
    folder = Path(directory)
    files = sorted(folder.glob("*.yaml"))
    if not files:
        raise FileNotFoundError(f"No scenario YAML files found in {folder}")
    scenarios = [load_yaml(path) for path in files]
    slugs = [str(item.get("slug", "")) for item in scenarios]
    if any(not slug for slug in slugs) or len(slugs) != len(set(slugs)):
        raise ValueError("Every scenario requires a unique non-empty slug.")
    return scenarios


def with_fast_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Return a lightweight configuration for tests and CI smoke runs."""
    fast = deepcopy(config)
    fast["data"]["n_borrowers"] = 900
    fast["simulation"]["n_simulations"] = 300
    return fast
