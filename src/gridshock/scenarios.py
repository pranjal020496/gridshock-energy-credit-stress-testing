from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _shock_multiplier(horizon: int, scenario: dict[str, Any]) -> np.ndarray:
    energy = scenario["energy"]
    peak = float(energy["peak_multiplier"])
    start = max(int(energy["shock_start_month"]) - 1, 0)
    duration = max(int(energy["duration_months"]), 1)
    decay = max(int(energy["decay_months"]), 1)
    multiplier = np.ones(horizon, dtype=float)

    plateau_end = min(start + duration, horizon)
    multiplier[start:plateau_end] = peak
    decay_end = min(plateau_end + decay, horizon)
    if decay_end > plateau_end:
        multiplier[plateau_end:decay_end] = np.linspace(peak, 1.0, decay_end - plateau_end, endpoint=False)
    return multiplier


def build_scenario_center(base_forecast: pd.DataFrame, scenario: dict[str, Any]) -> pd.DataFrame:
    """Overlay a management stress scenario on the central forecast."""
    horizon = len(base_forecast)
    ramp = np.linspace(1 / horizon, 1.0, horizon)
    energy_multiplier = _shock_multiplier(horizon, scenario)
    rate_shift_pp = float(scenario["rates"]["shift_basis_points"]) / 100
    industry_change = float(scenario["industry"]["cumulative_change"])

    frame = base_forecast.copy()
    frame["scenario"] = scenario["name"]
    frame["scenario_slug"] = scenario["slug"]
    frame["energy_multiplier"] = energy_multiplier
    frame["scenario_price_eur_mwh"] = frame["forecast_price_eur_mwh"] * energy_multiplier
    frame["scenario_policy_rate_pct"] = frame["policy_rate_pct"] + rate_shift_pp * np.minimum(ramp * 2, 1)
    frame["scenario_industrial_production_index"] = (
        frame["industrial_production_index"] * (1 + industry_change * ramp)
    )
    return frame
