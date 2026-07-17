from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

SECTOR_PROFILES: dict[str, dict[str, float]] = {
    "Cold Storage": {
        "energy_cost_share": 0.145,
        "pass_through": 0.28,
        "industry_beta": 1.10,
        "base_margin": 0.115,
        "lgd": 0.48,
    },
    "Metal Processing": {
        "energy_cost_share": 0.115,
        "pass_through": 0.42,
        "industry_beta": 1.35,
        "base_margin": 0.125,
        "lgd": 0.46,
    },
    "Bakery & Food": {
        "energy_cost_share": 0.072,
        "pass_through": 0.38,
        "industry_beta": 0.65,
        "base_margin": 0.095,
        "lgd": 0.44,
    },
    "Logistics": {
        "energy_cost_share": 0.052,
        "pass_through": 0.36,
        "industry_beta": 1.05,
        "base_margin": 0.105,
        "lgd": 0.45,
    },
    "Retail": {
        "energy_cost_share": 0.030,
        "pass_through": 0.30,
        "industry_beta": 0.80,
        "base_margin": 0.085,
        "lgd": 0.42,
    },
    "IT & Professional Services": {
        "energy_cost_share": 0.010,
        "pass_through": 0.65,
        "industry_beta": 0.55,
        "base_margin": 0.190,
        "lgd": 0.38,
    },
}


def generate_market_history(config: dict[str, Any]) -> pd.DataFrame:
    """Generate a synthetic European electricity-market and macro history."""
    cfg = config["data"]
    rng = np.random.default_rng(int(cfg["random_seed"]))
    dates = pd.date_range(cfg["macro_start"], cfg["macro_end"], freq="ME")
    n = len(dates)
    t = np.arange(n)
    month = dates.month.to_numpy()

    heating_degree_days = np.clip(
        10 + 13 * np.cos(2 * np.pi * (month - 1) / 12) + rng.normal(0, 1.8, n),
        0,
        None,
    )
    electricity_load_index = (
        100
        + 7 * np.cos(2 * np.pi * (month - 1) / 12)
        + 1.5 * np.sin(2 * np.pi * t / 48)
        + rng.normal(0, 1.3, n)
    )
    renewable_share = np.clip(
        27 + 0.16 * t + 5.5 * np.sin(2 * np.pi * (month - 4) / 12) + rng.normal(0, 1.5, n),
        18,
        58,
    )

    gas_spike = 115 * np.exp(-((t - 68) / 7.0) ** 2)
    gas_price_index = np.clip(
        58 + 7 * np.sin(t / 5.0) + 0.14 * t + gas_spike + rng.normal(0, 4.5, n),
        25,
        None,
    )

    policy_rate = np.interp(t, [0, 50, 66, 82, n - 1], [0.1, 0.0, 1.5, 4.1, 2.8])
    policy_rate = np.clip(policy_rate + rng.normal(0, 0.05, n), 0, None)

    industrial_cycle = 2.0 * np.sin(t / 8.5) - 7.0 * np.exp(-((t - 75) / 9.0) ** 2)
    industrial_production_index = 101 + 0.035 * t + industrial_cycle + rng.normal(0, 0.7, n)

    innovations = rng.normal(0, 5.0, n)
    ar_noise = np.zeros(n)
    for index in range(1, n):
        ar_noise[index] = 0.55 * ar_noise[index - 1] + innovations[index]

    scarcity_spike = 58 * np.exp(-((t - 70) / 5.0) ** 2)
    electricity_price = (
        21
        + 0.62 * gas_price_index
        + 0.75 * (electricity_load_index - 100)
        - 0.78 * (renewable_share - 30)
        + 0.62 * heating_degree_days
        + scarcity_spike
        + ar_noise
    )
    electricity_price = np.clip(electricity_price, 18, 290)

    frame = pd.DataFrame(
        {
            "date": dates,
            "electricity_price_eur_mwh": electricity_price,
            "gas_price_index": gas_price_index,
            "electricity_load_index": electricity_load_index,
            "renewable_share": renewable_share,
            "heating_degree_days": heating_degree_days,
            "policy_rate_pct": policy_rate,
            "industrial_production_index": industrial_production_index,
        }
    )
    return frame


def future_exogenous_history(history: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Create a transparent central projection for exogenous variables."""
    last_date = pd.Timestamp(history["date"].iloc[-1])
    future_dates = pd.date_range(last_date + pd.offsets.MonthEnd(1), periods=horizon, freq="ME")
    rows: list[dict[str, float | pd.Timestamp]] = []
    recent = history.tail(24).copy()

    for step, date in enumerate(future_dates, start=1):
        month_match = recent.loc[recent["date"].dt.month == date.month]
        reference = month_match.iloc[-1] if not month_match.empty else recent.iloc[-1]
        rows.append(
            {
                "date": date,
                "gas_price_index": max(30.0, float(reference["gas_price_index"]) * (0.995**step)),
                "electricity_load_index": float(reference["electricity_load_index"]) * 1.001,
                "renewable_share": min(62.0, float(reference["renewable_share"]) + 0.24 * step),
                "heating_degree_days": float(reference["heating_degree_days"]),
                "policy_rate_pct": max(1.4, float(history["policy_rate_pct"].iloc[-1]) - 0.045 * step),
                "industrial_production_index": float(history["industrial_production_index"].iloc[-1])
                * (1.0012**step),
            }
        )
    return pd.DataFrame(rows)


def generate_sme_portfolio(config: dict[str, Any]) -> pd.DataFrame:
    """Generate a heterogeneous SME credit portfolio with energy-sensitive sectors."""
    cfg = config["data"]
    rng = np.random.default_rng(int(cfg["random_seed"]) + 11)
    n = int(cfg["n_borrowers"])
    sectors = list(SECTOR_PROFILES)
    probabilities = np.array([0.12, 0.19, 0.17, 0.18, 0.19, 0.15])
    sector = rng.choice(sectors, size=n, p=probabilities)

    profile = pd.DataFrame([SECTOR_PROFILES[item] for item in sector])
    scale = pd.Series(sector).map(
        {
            "Cold Storage": 1.15,
            "Metal Processing": 1.60,
            "Bakery & Food": 0.62,
            "Logistics": 1.20,
            "Retail": 0.75,
            "IT & Professional Services": 0.92,
        }
    ).to_numpy()

    annual_revenue = np.exp(rng.normal(14.35 + np.log(scale), 0.78, n))
    ebitda_margin = np.clip(
        profile["base_margin"].to_numpy() + rng.normal(0, 0.035, n),
        0.015,
        0.32,
    )
    debt_to_revenue = np.clip(rng.lognormal(-1.2, 0.48, n), 0.06, 1.15)
    total_debt = annual_revenue * debt_to_revenue
    borrower_rate = np.clip(rng.normal(5.2, 1.1, n), 2.1, 10.5)
    cash_buffer = annual_revenue * np.clip(rng.lognormal(-3.2, 0.60, n), 0.01, 0.24)
    principal_repayment = total_debt * rng.uniform(0.055, 0.11, n)
    interest_cost = total_debt * borrower_rate / 100
    ebitda = annual_revenue * ebitda_margin
    dscr = np.clip((ebitda + 0.15 * cash_buffer) / (interest_cost + principal_repayment), 0.25, 5.5)

    energy_cost_share = np.clip(
        profile["energy_cost_share"].to_numpy() * rng.lognormal(0, 0.16, n),
        0.004,
        0.22,
    )
    pass_through = np.clip(profile["pass_through"].to_numpy() + rng.normal(0, 0.08, n), 0.05, 0.90)
    industry_beta = np.clip(profile["industry_beta"].to_numpy() + rng.normal(0, 0.12, n), 0.25, 1.70)

    baseline_logit = (
        -3.65
        + 1.25 * np.maximum(debt_to_revenue - 0.35, 0)
        + 0.90 * np.maximum(1.25 - dscr, 0)
        + 2.8 * np.maximum(0.10 - ebitda_margin, 0)
        + 0.45 * (sector == "Cold Storage")
        + 0.30 * (sector == "Metal Processing")
        + rng.normal(0, 0.18, n)
    )
    baseline_pd = np.clip(expit(baseline_logit), 0.003, 0.32)
    ead = total_debt * rng.uniform(0.82, 1.05, n)
    lgd = np.clip(profile["lgd"].to_numpy() + rng.normal(0, 0.055, n), 0.20, 0.70)

    portfolio = pd.DataFrame(
        {
            "borrower_id": [f"SME-{index:06d}" for index in range(1, n + 1)],
            "sector": sector,
            "region": rng.choice(["North", "South", "East", "West", "Central"], n),
            "annual_revenue_eur": annual_revenue,
            "ebitda_margin": ebitda_margin,
            "total_debt_eur": total_debt,
            "borrower_rate_pct": borrower_rate,
            "cash_buffer_eur": cash_buffer,
            "principal_repayment_eur": principal_repayment,
            "baseline_dscr": dscr,
            "energy_cost_share": energy_cost_share,
            "cost_pass_through": pass_through,
            "industry_beta": industry_beta,
            "baseline_pd": baseline_pd,
            "ead_eur": ead,
            "lgd": lgd,
        }
    )
    portfolio["baseline_expected_loss_eur"] = portfolio["baseline_pd"] * portfolio["ead_eur"] * portfolio["lgd"]
    return portfolio
