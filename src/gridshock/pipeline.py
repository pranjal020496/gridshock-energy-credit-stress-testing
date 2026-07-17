from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_scenarios, load_yaml, with_fast_overrides
from .data import future_exogenous_history, generate_market_history, generate_sme_portfolio
from .forecasting import build_central_forecast, evaluate_forecasts
from .reporting import (
    create_figures,
    write_executive_summary,
    write_html_report,
    write_json,
)
from .scenarios import build_scenario_center
from .simulation import path_quantiles, simulate_risk_factor_paths, stress_portfolio


def _directories(root: Path) -> dict[str, Path]:
    paths = {
        "artifacts": root / "artifacts",
        "figures": root / "artifacts" / "figures",
        "metrics": root / "artifacts" / "metrics",
        "models": root / "artifacts" / "models",
        "reports": root / "artifacts" / "reports",
        "tables": root / "artifacts" / "tables",
        "docs_images": root / "docs" / "images",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def run_pipeline(
    config_path: str | Path = "config/project.yaml",
    fast: bool = False,
    output_root: str | Path | None = None,
    scenario_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Run the complete GridShock forecasting and portfolio stress pipeline."""
    config_file = Path(config_path).resolve()
    config = load_yaml(config_file)
    if fast:
        config = with_fast_overrides(config)

    root = Path(output_root).resolve() if output_root else config_file.parents[1]
    scenarios_path = (
        Path(scenario_directory).resolve()
        if scenario_directory
        else config_file.parent / "scenarios"
    )
    paths = _directories(root)

    history = generate_market_history(config)
    portfolio = generate_sme_portfolio(config)
    horizon = int(config["data"]["forecast_horizon_months"])
    future_exog = future_exogenous_history(history, horizon)
    forecast_evaluation = evaluate_forecasts(history, config)
    central_forecast = build_central_forecast(
        history,
        future_exog,
        config,
        forecast_evaluation["selected_model"],
        paths["models"] / "electricity_forecast_model.joblib",
    )

    history.to_csv(paths["tables"] / "market_history.csv", index=False)
    portfolio.to_csv(paths["tables"] / "sme_portfolio.csv", index=False)
    forecast_evaluation["comparison"].to_csv(paths["tables"] / "forecast_accuracy.csv", index=False)
    forecast_evaluation["holdout"].to_csv(paths["tables"] / "forecast_holdout.csv", index=False)
    central_forecast.to_csv(paths["tables"] / "central_forecast.csv", index=False)

    scenario_summaries: list[dict[str, Any]] = []
    sector_tables: list[pd.DataFrame] = []
    quantile_tables: list[pd.DataFrame] = []
    loss_tables: list[pd.DataFrame] = []
    vulnerable_tables: list[pd.DataFrame] = []
    scenario_centers: list[pd.DataFrame] = []

    scenarios = load_scenarios(scenarios_path)
    for index, scenario in enumerate(scenarios):
        seed = int(config["simulation"]["random_seed"]) + index * 1009
        factor_rng = np.random.default_rng(seed)
        credit_rng = np.random.default_rng(seed + 503)
        center = build_scenario_center(central_forecast, scenario)
        factor_paths = simulate_risk_factor_paths(
            central_forecast,
            center,
            scenario,
            config,
            factor_rng,
        )
        stressed = stress_portfolio(
            portfolio,
            central_forecast,
            factor_paths,
            scenario,
            credit_rng,
        )
        scenario_summaries.append(stressed["summary"])
        sector_tables.append(stressed["sectors"])
        quantile_tables.append(path_quantiles(center["date"], factor_paths, scenario["name"]))
        loss_tables.append(stressed["loss_distribution"])
        vulnerable_tables.append(
            stressed["borrowers"]
            .sort_values("incremental_expected_loss_eur", ascending=False)
            .head(50)
        )
        scenario_centers.append(center)

    scenario_summary = pd.DataFrame(scenario_summaries)
    baseline_loss = float(
        scenario_summary.loc[scenario_summary["scenario_slug"] == "baseline", "expected_loss_eur"].iloc[0]
    )
    scenario_summary["expected_loss_change_vs_baseline_eur"] = (
        scenario_summary["expected_loss_eur"] - baseline_loss
    )
    scenario_summary["expected_loss_change_vs_baseline_pct"] = (
        scenario_summary["expected_loss_eur"] / max(baseline_loss, 1) - 1
    )
    scenario_summary = scenario_summary.sort_values("expected_loss_eur", ascending=False)

    sector_results = pd.concat(sector_tables, ignore_index=True)
    path_quantile_results = pd.concat(quantile_tables, ignore_index=True)
    loss_distributions = pd.concat(loss_tables, ignore_index=True)
    vulnerable_borrowers = pd.concat(vulnerable_tables, ignore_index=True)
    centers = pd.concat(scenario_centers, ignore_index=True)

    scenario_summary.to_csv(paths["tables"] / "scenario_summary.csv", index=False)
    sector_results.to_csv(paths["tables"] / "sector_stress_results.csv", index=False)
    path_quantile_results.to_csv(paths["tables"] / "risk_factor_quantiles.csv", index=False)
    loss_distributions.to_csv(paths["tables"] / "loss_distributions.csv", index=False)
    vulnerable_borrowers.to_csv(paths["tables"] / "vulnerable_borrowers.csv", index=False)
    centers.to_csv(paths["tables"] / "scenario_center_paths.csv", index=False)

    figures = create_figures(
        history,
        forecast_evaluation["holdout"],
        central_forecast,
        scenario_summary,
        sector_results,
        path_quantile_results,
        paths["figures"],
        paths["docs_images"],
    )
    executive_summary = write_executive_summary(
        scenario_summary,
        sector_results,
        forecast_evaluation["comparison"],
        paths["reports"] / "executive_summary.md",
    )
    report = write_html_report(
        str(config["project"]["name"]),
        scenario_summary,
        sector_results,
        forecast_evaluation["comparison"],
        figures,
        paths["reports"] / "stress_test_report.html",
    )

    worst = scenario_summary.iloc[0]
    selected = forecast_evaluation["comparison"].sort_values("rmse").iloc[0]
    result = {
        "project": config["project"]["name"],
        "selected_forecast_model": forecast_evaluation["selected_model"],
        "forecast_holdout_rmse": float(selected["rmse"]),
        "borrowers": int(len(portfolio)),
        "simulations_per_scenario": int(config["simulation"]["n_simulations"]),
        "scenarios": int(len(scenarios)),
        "worst_scenario": str(worst["scenario"]),
        "worst_scenario_expected_loss_eur": float(worst["expected_loss_eur"]),
        "worst_scenario_var_99_eur": float(worst["var_99_eur"]),
        "report": str(report.relative_to(root)),
        "executive_summary": str(executive_summary.relative_to(root)),
    }
    write_json(result, paths["metrics"] / "run_summary.json")
    write_json(
        {
            "fast_mode": fast,
            "config": config,
            "scenario_slugs": [item["slug"] for item in scenarios],
            "outputs": result,
        },
        paths["artifacts"] / "run_manifest.json",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GridShock energy-to-credit stress testing.")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    result = run_pipeline(args.config, fast=args.fast)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
