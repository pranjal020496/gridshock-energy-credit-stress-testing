from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jinja2 import Template


def _normalise(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")


def write_json(payload: Any, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=_normalise), encoding="utf-8")
    return target


def _money(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"€{value / 1_000_000:,.2f}m"
    if abs(value) >= 1_000:
        return f"€{value / 1_000:,.1f}k"
    return f"€{value:,.0f}"


def create_figures(
    history: pd.DataFrame,
    holdout: pd.DataFrame,
    central_forecast: pd.DataFrame,
    scenario_summary: pd.DataFrame,
    sector_results: pd.DataFrame,
    path_quantiles: pd.DataFrame,
    output_directory: str | Path,
    docs_directory: str | Path | None = None,
) -> dict[str, Path]:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Path] = {}

    fig, axis = plt.subplots(figsize=(11, 5.6))
    recent = history.tail(60)
    axis.plot(recent["date"], recent["electricity_price_eur_mwh"], label="Historical price")
    axis.plot(central_forecast["date"], central_forecast["forecast_price_eur_mwh"], label="Central forecast")
    axis.fill_between(
        central_forecast["date"],
        central_forecast["forecast_p10_eur_mwh"],
        central_forecast["forecast_p90_eur_mwh"],
        alpha=0.20,
        label="80% interval",
    )
    axis.set_title("Electricity-price history and central forecast")
    axis.set_ylabel("EUR/MWh")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    figures["central_forecast"] = output / "central_forecast.png"
    fig.savefig(figures["central_forecast"], dpi=170)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10.5, 5.6))
    axis.plot(holdout["date"], holdout["electricity_price_eur_mwh"], label="Actual")
    axis.plot(holdout["date"], holdout["seasonal_naive"], label="Seasonal naive")
    axis.plot(holdout["date"], holdout["sarimax"], label="SARIMAX")
    axis.set_title("Out-of-time electricity-price forecast comparison")
    axis.set_ylabel("EUR/MWh")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    figures["forecast_comparison"] = output / "forecast_comparison.png"
    fig.savefig(figures["forecast_comparison"], dpi=170)
    plt.close(fig)

    ordered = scenario_summary.sort_values("expected_loss_eur")
    fig, axis = plt.subplots(figsize=(10.5, 5.8))
    axis.barh(ordered["scenario"], ordered["expected_loss_eur"] / 1_000_000)
    axis.set_title("Expected portfolio loss by scenario")
    axis.set_xlabel("Expected loss (€m)")
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    figures["scenario_losses"] = output / "scenario_losses.png"
    fig.savefig(figures["scenario_losses"], dpi=170)
    plt.close(fig)

    worst_scenario = str(
        scenario_summary.sort_values("expected_loss_eur", ascending=False).iloc[0]["scenario"]
    )
    sector_worst = sector_results.loc[sector_results["scenario"] == worst_scenario].copy()
    sector_worst = sector_worst.sort_values("stressed_expected_loss_eur")
    fig, axis = plt.subplots(figsize=(10.5, 5.8))
    axis.barh(sector_worst["sector"], sector_worst["stressed_expected_loss_eur"] / 1_000_000)
    axis.set_title(f"Sector expected loss — {worst_scenario}")
    axis.set_xlabel("Expected loss (€m)")
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    figures["sector_losses"] = output / "sector_losses.png"
    fig.savefig(figures["sector_losses"], dpi=170)
    plt.close(fig)

    fan = path_quantiles.loc[
        (path_quantiles["scenario"] == worst_scenario) & (path_quantiles["variable"] == "energy")
    ].copy()
    fig, axis = plt.subplots(figsize=(11, 5.6))
    axis.plot(fan["date"], fan["p50"], label="Median simulated price")
    axis.fill_between(fan["date"], fan["p10"], fan["p90"], alpha=0.25, label="P10–P90")
    axis.set_title(f"Electricity-price simulation range — {worst_scenario}")
    axis.set_ylabel("EUR/MWh")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    figures["energy_fan_chart"] = output / "energy_fan_chart.png"
    fig.savefig(figures["energy_fan_chart"], dpi=170)
    plt.close(fig)

    if docs_directory is not None:
        docs = Path(docs_directory)
        docs.mkdir(parents=True, exist_ok=True)
        shutil.copy2(figures["scenario_losses"], docs / "dashboard-scenario-losses.png")
        shutil.copy2(figures["energy_fan_chart"], docs / "dashboard-energy-fan.png")
        shutil.copy2(figures["sector_losses"], docs / "dashboard-sector-losses.png")

    return figures


def write_executive_summary(
    scenario_summary: pd.DataFrame,
    sector_results: pd.DataFrame,
    forecast_comparison: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    baseline = scenario_summary.loc[scenario_summary["scenario_slug"] == "baseline"].iloc[0]
    worst = scenario_summary.sort_values("expected_loss_eur", ascending=False).iloc[0]
    worst_sectors = sector_results.loc[sector_results["scenario"] == worst["scenario"]].sort_values(
        "stressed_expected_loss_eur", ascending=False
    )
    top = worst_sectors.iloc[0]
    selected = forecast_comparison.sort_values("rmse").iloc[0]
    increase = worst["expected_loss_eur"] / max(baseline["expected_loss_eur"], 1) - 1

    text = f"""# GridShock — Executive Summary

## Decision insight

Under **{worst['scenario']}**, expected credit loss rises to **{_money(float(worst['expected_loss_eur']))}**, an increase of **{increase:.0%}** relative to the baseline simulation. The 99th-percentile loss reaches **{_money(float(worst['var_99_eur']))}**.

**{top['sector']}** is the largest contributor to stressed expected loss, accounting for **{float(top['share_of_stressed_loss']):.1%}** of the scenario total. The recommended management response is targeted covenant monitoring and exposure review for energy-intensive borrowers rather than a portfolio-wide lending restriction.

## Analytical result

- Selected electricity-price model: **{selected['model']}**
- Holdout RMSE: **{float(selected['rmse']):.2f} EUR/MWh**
- Worst-scenario mean default rate: **{float(worst['mean_default_rate']):.2%}**
- Worst-scenario covenant-breach rate: **{float(worst['mean_covenant_breach_rate']):.2%}**

## Important limitation

The market history and SME portfolio are synthetic. The project demonstrates an auditable stress-testing workflow and should not be interpreted as a production bank model or a market forecast.
"""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def write_html_report(
    project_name: str,
    scenario_summary: pd.DataFrame,
    sector_results: pd.DataFrame,
    forecast_comparison: pd.DataFrame,
    figures: dict[str, Path],
    output_path: str | Path,
) -> Path:
    worst = scenario_summary.sort_values("expected_loss_eur", ascending=False).iloc[0]
    baseline = scenario_summary.loc[scenario_summary["scenario_slug"] == "baseline"].iloc[0]
    top_sectors = sector_results.loc[sector_results["scenario"] == worst["scenario"]].head(6)
    template = Template(
        """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ project_name }}</title>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; background: #f4f6f8; color: #17202a; }
main { max-width: 1120px; margin: 36px auto; background: white; padding: 42px; box-shadow: 0 4px 18px rgba(0,0,0,.08); }
h1, h2 { margin-bottom: 8px; }
.question { border-left: 6px solid #596b7a; background: #eef2f5; padding: 16px 20px; font-weight: 700; font-size: 1.08rem; }
.metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 24px 0; }
.metric { padding: 16px; background: #f7f8fa; border: 1px solid #e4e8ec; }
.metric span { display: block; font-size: .8rem; color: #607080; }
.metric strong { font-size: 1.2rem; }
table { border-collapse: collapse; width: 100%; margin: 16px 0 28px; }
th, td { border-bottom: 1px solid #dde3e8; padding: 9px; text-align: left; }
th { background: #f4f6f8; }
img { width: 100%; margin: 10px 0 28px; }
.note { font-size: .9rem; color: #5f6b76; }
</style>
</head>
<body><main>
<h1>{{ project_name }}</h1>
<p class="question">How would a prolonged energy-price shock affect SME cash flow and the bank’s credit losses?</p>
<p>GridShock forecasts electricity prices, translates energy, rate and demand shocks into borrower cash flow and probability of default, and simulates the resulting portfolio-loss distribution.</p>

<h2>Executive result</h2>
<div class="metrics">
<div class="metric"><span>Worst scenario</span><strong>{{ worst_scenario }}</strong></div>
<div class="metric"><span>Expected loss</span><strong>{{ expected_loss }}</strong></div>
<div class="metric"><span>99% loss</span><strong>{{ var99 }}</strong></div>
<div class="metric"><span>Increase vs baseline</span><strong>{{ increase }}</strong></div>
</div>

<h2>Forecast model comparison</h2>
{{ forecast_table }}
<img src="../figures/forecast_comparison.png" alt="Forecast comparison">

<h2>Scenario comparison</h2>
{{ scenario_table }}
<img src="../figures/scenario_losses.png" alt="Scenario losses">
<img src="../figures/energy_fan_chart.png" alt="Energy simulation fan chart">

<h2>Sector concentration in the worst scenario</h2>
{{ sector_table }}
<img src="../figures/sector_losses.png" alt="Sector losses">

<p class="note">Synthetic case study. Results are illustrative and must not be used for lending, pricing, market forecasting or regulatory reporting.</p>
</main></body></html>
        """
    )
    html = template.render(
        project_name=project_name,
        worst_scenario=str(worst["scenario"]),
        expected_loss=_money(float(worst["expected_loss_eur"])),
        var99=_money(float(worst["var_99_eur"])),
        increase=f"{float(worst['expected_loss_eur'] / max(baseline['expected_loss_eur'], 1) - 1):.0%}",
        forecast_table=forecast_comparison.round(3).to_html(index=False, border=0),
        scenario_table=scenario_summary[
            [
                "scenario",
                "expected_loss_eur",
                "var_99_eur",
                "mean_default_rate",
                "mean_covenant_breach_rate",
            ]
        ].round(4).to_html(index=False, border=0),
        sector_table=top_sectors[
            [
                "sector",
                "exposure_eur",
                "stressed_pd",
                "stressed_expected_loss_eur",
                "share_of_stressed_loss",
            ]
        ].round(4).to_html(index=False, border=0),
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target
