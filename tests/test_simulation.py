from __future__ import annotations

from pathlib import Path

import numpy as np

from gridshock.config import load_scenarios, load_yaml, with_fast_overrides
from gridshock.data import future_exogenous_history, generate_market_history, generate_sme_portfolio
from gridshock.forecasting import build_central_forecast, evaluate_forecasts
from gridshock.scenarios import build_scenario_center
from gridshock.simulation import simulate_risk_factor_paths, stress_portfolio

ROOT = Path(__file__).resolve().parents[1]


def test_stress_engine_returns_loss_distribution() -> None:
    config = with_fast_overrides(load_yaml(ROOT / "config" / "project.yaml"))
    config["simulation"]["n_simulations"] = 80
    config["data"]["n_borrowers"] = 250
    history = generate_market_history(config)
    portfolio = generate_sme_portfolio(config)
    future = future_exogenous_history(history, config["data"]["forecast_horizon_months"])
    evaluation = evaluate_forecasts(history, config)
    central = build_central_forecast(history, future, config, evaluation["selected_model"])
    scenario = next(
        item
        for item in load_scenarios(ROOT / "config" / "scenarios")
        if item["slug"] == "prolonged_energy_shock"
    )
    center = build_scenario_center(central, scenario)
    paths = simulate_risk_factor_paths(
        central,
        center,
        scenario,
        config,
        np.random.default_rng(7),
    )
    result = stress_portfolio(
        portfolio,
        central,
        paths,
        scenario,
        np.random.default_rng(8),
    )

    assert len(result["loss_distribution"]) == 80
    assert result["summary"]["expected_loss_eur"] > 0
    assert result["summary"]["var_99_eur"] >= result["summary"]["expected_loss_eur"]
    assert result["borrowers"]["stressed_pd"].between(0, 1).all()
    assert result["sectors"]["share_of_stressed_loss"].sum() > 0.99
