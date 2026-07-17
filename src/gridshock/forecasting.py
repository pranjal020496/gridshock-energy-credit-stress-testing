from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

TARGET = "electricity_price_eur_mwh"


def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual) + np.abs(predicted)
    return float(200 * np.mean(np.abs(actual - predicted) / np.maximum(denominator, 1e-8)))


def forecast_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    y = actual.to_numpy(dtype=float)
    p = np.asarray(predicted, dtype=float)
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "smape_pct": smape(y, p),
    }


def seasonal_naive(train: pd.Series, horizon: int, season_length: int = 12) -> np.ndarray:
    if len(train) < season_length:
        raise ValueError("Seasonal-naive forecast requires at least one complete season.")
    season = train.iloc[-season_length:].to_numpy(dtype=float)
    return np.resize(season, horizon)


def fit_sarimax(
    endog: pd.Series,
    exog: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
) -> Any:
    model = SARIMAX(
        endog=endog.astype(float),
        exog=exog.astype(float),
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
        trend="c",
    )
    return model.fit(disp=False, maxiter=250)


def evaluate_forecasts(history: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Compare seasonal-naive and SARIMAX forecasts on an out-of-time holdout."""
    test_months = int(config["data"]["test_months"])
    features = list(config["forecast"]["exogenous_features"])
    train = history.iloc[:-test_months].copy()
    test = history.iloc[-test_months:].copy()

    naive_prediction = seasonal_naive(train[TARGET], len(test))
    sarimax = fit_sarimax(
        train[TARGET],
        train[features],
        tuple(config["forecast"]["sarimax_order"]),
        tuple(config["forecast"]["seasonal_order"]),
    )
    sarimax_prediction = np.asarray(
        sarimax.get_forecast(steps=len(test), exog=test[features]).predicted_mean,
        dtype=float,
    )

    comparison = pd.DataFrame(
        [
            {"model": "seasonal_naive", **forecast_metrics(test[TARGET], naive_prediction)},
            {"model": "sarimax", **forecast_metrics(test[TARGET], sarimax_prediction)},
        ]
    ).sort_values("rmse")
    selected = str(comparison.iloc[0]["model"])
    holdout = test[["date", TARGET]].copy()
    holdout["seasonal_naive"] = naive_prediction
    holdout["sarimax"] = sarimax_prediction

    return {
        "comparison": comparison.reset_index(drop=True),
        "holdout": holdout,
        "selected_model": selected,
    }


def build_central_forecast(
    history: pd.DataFrame,
    future_exog: pd.DataFrame,
    config: dict[str, Any],
    selected_model: str,
    model_output: str | Path | None = None,
) -> pd.DataFrame:
    """Refit the selected approach on all history and produce the central forecast."""
    features = list(config["forecast"]["exogenous_features"])
    horizon = len(future_exog)
    if selected_model == "sarimax":
        fitted = fit_sarimax(
            history[TARGET],
            history[features],
            tuple(config["forecast"]["sarimax_order"]),
            tuple(config["forecast"]["seasonal_order"]),
        )
        forecast_object = fitted.get_forecast(steps=horizon, exog=future_exog[features])
        predicted = np.asarray(forecast_object.predicted_mean, dtype=float)
        interval = forecast_object.conf_int(alpha=0.20)
        lower = interval.iloc[:, 0].to_numpy(dtype=float)
        upper = interval.iloc[:, 1].to_numpy(dtype=float)
        if model_output is not None:
            target = Path(model_output)
            target.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(fitted, target)
    else:
        predicted = seasonal_naive(history[TARGET], horizon)
        residual_std = float(history[TARGET].diff(12).dropna().std())
        lower = predicted - 1.282 * residual_std
        upper = predicted + 1.282 * residual_std

    output = future_exog.copy()
    output["forecast_price_eur_mwh"] = np.clip(predicted, 5, None)
    output["forecast_p10_eur_mwh"] = np.clip(lower, 5, None)
    output["forecast_p90_eur_mwh"] = np.clip(upper, 5, None)
    return output
