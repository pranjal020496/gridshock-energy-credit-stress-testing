from __future__ import annotations

from pathlib import Path

from gridshock.config import load_scenarios, load_yaml, with_fast_overrides
from gridshock.data import future_exogenous_history, generate_market_history
from gridshock.forecasting import build_central_forecast, evaluate_forecasts
from gridshock.scenarios import build_scenario_center

ROOT = Path(__file__).resolve().parents[1]


def test_prolonged_energy_scenario_raises_central_price() -> None:
    config = with_fast_overrides(load_yaml(ROOT / "config" / "project.yaml"))
    history = generate_market_history(config)
    future = future_exogenous_history(history, config["data"]["forecast_horizon_months"])
    evaluation = evaluate_forecasts(history, config)
    central = build_central_forecast(history, future, config, evaluation["selected_model"])
    scenarios = load_scenarios(ROOT / "config" / "scenarios")
    prolonged = next(item for item in scenarios if item["slug"] == "prolonged_energy_shock")
    center = build_scenario_center(central, prolonged)

    assert len(center) == config["data"]["forecast_horizon_months"]
    assert center["scenario_price_eur_mwh"].mean() > central["forecast_price_eur_mwh"].mean()
    assert center["scenario_policy_rate_pct"].mean() > central["policy_rate_pct"].mean()
