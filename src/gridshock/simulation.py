from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit


def simulate_risk_factor_paths(
    base_forecast: pd.DataFrame,
    scenario_center: pd.DataFrame,
    scenario: dict[str, Any],
    config: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate correlated monthly electricity, rate and industrial-production paths."""
    n_simulations = int(config["simulation"]["n_simulations"])
    horizon = len(base_forecast)
    correlation = np.asarray(config["simulation"]["correlation_matrix"], dtype=float)
    cholesky = np.linalg.cholesky(correlation)
    raw = rng.normal(size=(n_simulations, horizon, 3))
    innovations = raw @ cholesky.T

    energy_state = np.zeros((n_simulations, horizon))
    rate_state = np.zeros((n_simulations, horizon))
    industry_state = np.zeros((n_simulations, horizon))
    energy_vol = 0.085 * float(scenario["energy"]["volatility_multiplier"])
    rate_vol_pp = float(scenario["rates"]["volatility_basis_points"]) / 100
    industry_vol = float(scenario["industry"]["volatility"])

    for month in range(horizon):
        previous = month - 1
        energy_state[:, month] = (
            (0.62 * energy_state[:, previous] if month else 0)
            + innovations[:, month, 0] * energy_vol
        )
        rate_state[:, month] = (
            (0.72 * rate_state[:, previous] if month else 0)
            + innovations[:, month, 1] * rate_vol_pp
        )
        industry_state[:, month] = (
            (0.65 * industry_state[:, previous] if month else 0)
            + innovations[:, month, 2] * industry_vol
        )

    energy = scenario_center["scenario_price_eur_mwh"].to_numpy()[None, :] * np.exp(energy_state)
    rates = scenario_center["scenario_policy_rate_pct"].to_numpy()[None, :] + rate_state
    industry = (
        scenario_center["scenario_industrial_production_index"].to_numpy()[None, :]
        * np.exp(industry_state)
    )
    return {
        "energy": np.clip(energy, 5, 600),
        "rates": np.clip(rates, 0, 15),
        "industry": np.clip(industry, 55, 150),
    }


def path_quantiles(
    dates: pd.Series,
    paths: dict[str, np.ndarray],
    scenario_name: str,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for variable, values in paths.items():
        table = pd.DataFrame(
            {
                "date": dates.to_numpy(),
                "scenario": scenario_name,
                "variable": variable,
                "p10": np.quantile(values, 0.10, axis=0),
                "p50": np.quantile(values, 0.50, axis=0),
                "p90": np.quantile(values, 0.90, axis=0),
            }
        )
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def stress_portfolio(
    portfolio: pd.DataFrame,
    base_forecast: pd.DataFrame,
    paths: dict[str, np.ndarray],
    scenario: dict[str, Any],
    rng: np.random.Generator,
    chunk_size: int = 200,
) -> dict[str, Any]:
    """Translate simulated risk factors into SME cash flow, PD and credit losses."""
    n_simulations = paths["energy"].shape[0]
    annual_months = min(12, paths["energy"].shape[1])
    baseline_energy = base_forecast["forecast_price_eur_mwh"].iloc[:annual_months].mean()
    baseline_rate = base_forecast["policy_rate_pct"].iloc[:annual_months].mean()
    baseline_industry = base_forecast["industrial_production_index"].iloc[:annual_months].mean()

    energy_factor = paths["energy"][:, :annual_months].mean(axis=1) / baseline_energy
    rate_delta = paths["rates"][:, :annual_months].mean(axis=1) - baseline_rate
    industry_change = paths["industry"][:, :annual_months].mean(axis=1) / baseline_industry - 1

    revenue = portfolio["annual_revenue_eur"].to_numpy(dtype=float)
    margin = portfolio["ebitda_margin"].to_numpy(dtype=float)
    debt = portfolio["total_debt_eur"].to_numpy(dtype=float)
    borrower_rate = portfolio["borrower_rate_pct"].to_numpy(dtype=float)
    cash = portfolio["cash_buffer_eur"].to_numpy(dtype=float)
    principal = portfolio["principal_repayment_eur"].to_numpy(dtype=float)
    energy_share = portfolio["energy_cost_share"].to_numpy(dtype=float)
    pass_through = portfolio["cost_pass_through"].to_numpy(dtype=float)
    industry_beta = portfolio["industry_beta"].to_numpy(dtype=float)
    baseline_pd = portfolio["baseline_pd"].to_numpy(dtype=float)
    ead = portfolio["ead_eur"].to_numpy(dtype=float)
    lgd = portfolio["lgd"].to_numpy(dtype=float)

    baseline_ebitda = revenue * margin
    base_logit = logit(np.clip(baseline_pd, 1e-6, 1 - 1e-6))
    n_borrowers = len(portfolio)
    path_loss = np.empty(n_simulations)
    path_default_rate = np.empty(n_simulations)
    path_breach_rate = np.empty(n_simulations)
    path_mean_pd = np.empty(n_simulations)
    pd_sum = np.zeros(n_borrowers)
    breach_sum = np.zeros(n_borrowers)
    margin_sum = np.zeros(n_borrowers)
    dscr_sum = np.zeros(n_borrowers)

    for start in range(0, n_simulations, chunk_size):
        stop = min(start + chunk_size, n_simulations)
        energy_chunk = energy_factor[start:stop, None]
        rate_chunk = rate_delta[start:stop, None]
        industry_chunk = industry_change[start:stop, None]

        revenue_change = industry_chunk * industry_beta[None, :]
        stressed_revenue = revenue[None, :] * np.clip(1 + revenue_change, 0.55, 1.35)
        energy_cost_delta = (
            revenue[None, :]
            * energy_share[None, :]
            * (energy_chunk - 1)
            * (1 - pass_through[None, :])
        )
        demand_ebitda_effect = revenue[None, :] * revenue_change * 0.58
        stressed_ebitda = baseline_ebitda[None, :] + demand_ebitda_effect - energy_cost_delta
        stressed_margin = stressed_ebitda / np.maximum(stressed_revenue, 1)
        stressed_interest = debt[None, :] * np.clip(borrower_rate[None, :] + rate_chunk, 0, 20) / 100
        stressed_dscr = (stressed_ebitda + 0.15 * cash[None, :]) / np.maximum(
            stressed_interest + principal[None, :],
            1,
        )

        margin_deterioration = np.maximum(margin[None, :] - stressed_margin, -0.10)
        dscr_gap = np.maximum(1.15 - stressed_dscr, 0)
        revenue_decline = np.maximum(-revenue_change, 0)
        energy_burden = np.maximum(energy_cost_delta / np.maximum(revenue[None, :], 1), 0)
        stressed_pd = expit(
            base_logit[None, :]
            + 7.5 * margin_deterioration
            + 0.95 * dscr_gap
            + 2.8 * revenue_decline
            + 4.2 * energy_burden
        )
        stressed_pd = np.clip(stressed_pd, 0.001, 0.85)
        covenant_breach = stressed_dscr < 1.0
        defaults = rng.random(stressed_pd.shape) < stressed_pd
        losses = defaults * ead[None, :] * lgd[None, :]

        path_loss[start:stop] = losses.sum(axis=1)
        path_default_rate[start:stop] = defaults.mean(axis=1)
        path_breach_rate[start:stop] = covenant_breach.mean(axis=1)
        path_mean_pd[start:stop] = stressed_pd.mean(axis=1)
        pd_sum += stressed_pd.sum(axis=0)
        breach_sum += covenant_breach.sum(axis=0)
        margin_sum += stressed_margin.sum(axis=0)
        dscr_sum += stressed_dscr.sum(axis=0)

    mean_pd = pd_sum / n_simulations
    borrower_results = portfolio[
        ["borrower_id", "sector", "annual_revenue_eur", "baseline_pd", "ead_eur", "lgd"]
    ].copy()
    borrower_results["stressed_pd"] = mean_pd
    borrower_results["pd_multiplier"] = mean_pd / np.maximum(baseline_pd, 1e-8)
    borrower_results["covenant_breach_probability"] = breach_sum / n_simulations
    borrower_results["mean_stressed_margin"] = margin_sum / n_simulations
    borrower_results["mean_stressed_dscr"] = dscr_sum / n_simulations
    borrower_results["stressed_expected_loss_eur"] = mean_pd * ead * lgd
    borrower_results["incremental_expected_loss_eur"] = (
        borrower_results["stressed_expected_loss_eur"] - portfolio["baseline_expected_loss_eur"]
    )
    borrower_results["scenario"] = scenario["name"]

    total_ead = float(portfolio["ead_eur"].sum())
    expected_loss = float(path_loss.mean())
    summary = {
        "scenario": scenario["name"],
        "scenario_slug": scenario["slug"],
        "expected_loss_eur": expected_loss,
        "loss_rate": expected_loss / total_ead,
        "var_95_eur": float(np.quantile(path_loss, 0.95)),
        "var_99_eur": float(np.quantile(path_loss, 0.99)),
        "unexpected_loss_99_eur": float(np.quantile(path_loss, 0.99) - expected_loss),
        "mean_default_rate": float(path_default_rate.mean()),
        "mean_stressed_pd": float(path_mean_pd.mean()),
        "mean_covenant_breach_rate": float(path_breach_rate.mean()),
        "mean_energy_price_eur_mwh": float(paths["energy"][:, :annual_months].mean()),
        "p90_energy_price_eur_mwh": float(np.quantile(paths["energy"][:, :annual_months].mean(axis=1), 0.90)),
        "mean_rate_pct": float(paths["rates"][:, :annual_months].mean()),
        "mean_industrial_change": float(paths["industry"][:, :annual_months].mean() / baseline_industry - 1),
        "total_ead_eur": total_ead,
    }

    sector = (
        borrower_results.groupby("sector", as_index=False)
        .agg(
            exposure_eur=("ead_eur", "sum"),
            baseline_pd=("baseline_pd", "mean"),
            stressed_pd=("stressed_pd", "mean"),
            stressed_expected_loss_eur=("stressed_expected_loss_eur", "sum"),
            incremental_expected_loss_eur=("incremental_expected_loss_eur", "sum"),
            covenant_breach_probability=("covenant_breach_probability", "mean"),
        )
        .sort_values("stressed_expected_loss_eur", ascending=False)
    )
    sector["share_of_stressed_loss"] = sector["stressed_expected_loss_eur"] / max(
        sector["stressed_expected_loss_eur"].sum(),
        1,
    )
    sector["scenario"] = scenario["name"]

    loss_distribution = pd.DataFrame(
        {
            "simulation": np.arange(1, n_simulations + 1),
            "scenario": scenario["name"],
            "portfolio_loss_eur": path_loss,
            "default_rate": path_default_rate,
            "covenant_breach_rate": path_breach_rate,
            "mean_pd": path_mean_pd,
        }
    )
    return {
        "summary": summary,
        "borrowers": borrower_results,
        "sectors": sector,
        "loss_distribution": loss_distribution,
    }
