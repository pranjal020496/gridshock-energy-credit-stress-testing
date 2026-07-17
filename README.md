# GridShock — Energy-to-Credit Stress Testing

[![CI](https://github.com/pranjal020496/gridshock-energy-credit-stress-testing/actions/workflows/ci.yml/badge.svg)](https://github.com/pranjal020496/gridshock-energy-credit-stress-testing/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Status](https://img.shields.io/badge/Status-Portfolio%20Case-green)
![Licence](https://img.shields.io/badge/License-MIT-lightgrey)

## Business Question

> [!IMPORTANT]
> **How would a prolonged energy-price shock affect SME cash flow and the bank’s credit losses?**

GridShock forecasts electricity prices, translates energy, rate and demand shocks into borrower cash flow and probability of default, and simulates the resulting portfolio-loss distribution under configurable scenarios.

## Project at a glance

This Python-only case study connects **energy-market time series** to **banking credit risk**. It is designed as a compact consulting engagement: forecast the market driver, translate it into borrower economics, quantify portfolio losses and recommend a targeted management response.

Unlike a conventional loan-default project, GridShock does not train another borrower classifier. It focuses on **forward-looking scenario analysis**, **cash-flow transmission** and **Monte Carlo tail risk**.

```mermaid
flowchart LR
    A[Electricity and macro history] --> B[Seasonal naive vs SARIMAX]
    B --> C[24-month central forecast]
    C --> D[Configurable YAML scenarios]
    D --> E[Correlated Monte Carlo paths]
    F[SME portfolio] --> G[Revenue, energy cost and debt service]
    E --> G
    G --> H[Stressed PD and covenant breaches]
    H --> I[Expected loss, VaR and sector concentration]
```

## Dashboard previews

![Scenario loss comparison](docs/images/dashboard-scenario-losses.png)

<table>
<tr>
<td width="50%"><img src="docs/images/dashboard-energy-fan.png" alt="Energy-price simulation fan chart"></td>
<td width="50%"><img src="docs/images/dashboard-sector-losses.png" alt="Sector loss concentration"></td>
</tr>
</table>

## What the repository demonstrates

- Out-of-time comparison of a **seasonal-naive baseline** and a **SARIMAX** electricity-price model
- A 24-month central electricity-price forecast with exogenous market drivers
- Sector-specific SME economics: energy intensity, cost pass-through, demand sensitivity and debt service
- YAML-defined management scenarios that can be changed without editing Python code
- Correlated Monte Carlo paths for electricity prices, interest rates and industrial production
- Transparent conversion of scenario paths into EBITDA, DSCR, stressed PD and covenant breaches
- Expected loss, 95% and 99% portfolio loss, unexpected loss and sector contribution analysis
- Automated HTML report, executive summary, charts, dashboard, tests and CI

## Headline result

On the reproducible synthetic case, **SARIMAX** is selected over the seasonal-naive benchmark with a holdout RMSE of **7.49 EUR/MWh** versus **50.01 EUR/MWh**. Under the **Prolonged energy shock**, expected portfolio loss rises from **€53.34m** to **€103.83m** (**+95%**) and the 99th-percentile loss reaches **€189.52m**.

**Metal Processing** and **Cold Storage** contribute approximately **65%** of stressed expected loss. The management recommendation is therefore targeted covenant monitoring and exposure review for energy-intensive borrowers rather than tightening lending across the entire SME portfolio.

## Quick start with Conda

Create the environment directly from the included file:

```bash
conda env create -f environment.yml
conda activate gridshock
```

Or create it manually:

```bash
conda create -n gridshock python=3.11 pip -y
conda activate gridshock
python -m pip install --upgrade pip
python -m pip install -e ".[dashboard,dev]"
```

Run the tests and code-quality checks:

```bash
pytest
ruff check .
```

Run a fast smoke version:

```bash
python scripts/run_pipeline.py --config config/project.yaml --fast
```

Run the complete project:

```bash
python scripts/run_pipeline.py --config config/project.yaml
```

Launch the dashboard:

```bash
python -m streamlit run app/dashboard.py
```

Open the generated report on macOS:

```bash
open artifacts/reports/stress_test_report.html
```

## Forecast models compared

| Model | Role | Why it is included |
|---|---|---|
| Seasonal naive | Transparent benchmark | Tests whether complexity adds value beyond annual seasonality |
| SARIMAX | Candidate model | Captures autocorrelation, seasonality and exogenous energy-market drivers |

The model with the lower holdout RMSE becomes the centre forecast for the stress engine. Forecast selection and portfolio stress testing remain separate analytical stages.

## Scenario configuration

Scenarios live in `config/scenarios/`. A scenario can be changed without modifying the simulation code:

```yaml
name: Prolonged energy shock
energy:
  peak_multiplier: 1.55
  duration_months: 18
rates:
  shift_basis_points: 150
industry:
  cumulative_change: -0.06
```

## Main outputs

```text
artifacts/
├── figures/
│   ├── central_forecast.png
│   ├── energy_fan_chart.png
│   ├── forecast_comparison.png
│   ├── scenario_losses.png
│   └── sector_losses.png
├── metrics/
│   └── run_summary.json
├── models/
│   └── electricity_forecast_model.joblib
├── reports/
│   ├── executive_summary.md
│   └── stress_test_report.html
└── tables/
    ├── forecast_accuracy.csv
    ├── scenario_summary.csv
    ├── sector_stress_results.csv
    ├── risk_factor_quantiles.csv
    └── vulnerable_borrowers.csv
```

## Repository structure

```text
gridshock-energy-credit-stress-testing/
├── app/                    # Streamlit management dashboard
├── config/                 # Project and scenario YAML files
├── data/                   # Data notes
├── docs/images/            # README dashboard previews
├── reports/                # Methodology documentation
├── scripts/                # Command-line entry point
├── src/gridshock/          # Forecasting and stress-testing package
├── tests/                  # Automated tests
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## Limitations and decisions not automated

- The market history and SME portfolio are synthetic and created for demonstration.
- The PD stress function is transparent and scenario-oriented; it is not a regulatory IRB model.
- Scenario probabilities are not assigned. Management must decide which scenarios are relevant.
- The code does not automatically recommend borrower rejection or credit withdrawal.
- Results require expert review before any real business interpretation.

## Suggested CV description

> **GridShock — Energy-to-Credit Stress Testing:** Built a Python forecasting and Monte Carlo framework that translates electricity-price, interest-rate and industrial-demand shocks into SME cash-flow deterioration, stressed probability of default and portfolio tail loss.
