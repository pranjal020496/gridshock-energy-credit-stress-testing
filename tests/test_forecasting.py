from __future__ import annotations

from pathlib import Path

from gridshock.config import load_yaml, with_fast_overrides
from gridshock.data import generate_market_history
from gridshock.forecasting import evaluate_forecasts

CONFIG = Path(__file__).resolve().parents[1] / "config" / "project.yaml"


def test_two_forecast_models_are_compared() -> None:
    config = with_fast_overrides(load_yaml(CONFIG))
    history = generate_market_history(config)
    result = evaluate_forecasts(history, config)

    assert set(result["comparison"]["model"]) == {"seasonal_naive", "sarimax"}
    assert result["selected_model"] in {"seasonal_naive", "sarimax"}
    assert len(result["holdout"]) == config["data"]["test_months"]
    assert result["comparison"]["rmse"].gt(0).all()
