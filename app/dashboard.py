from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TABLES = ROOT / "artifacts" / "tables"
METRICS = ROOT / "artifacts" / "metrics"

st.set_page_config(page_title="GridShock", page_icon="⚡", layout="wide")


def euro(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"€{value / 1_000_000:,.2f}m"
    if abs(value) >= 1_000:
        return f"€{value / 1_000:,.1f}k"
    return f"€{value:,.0f}"


@st.cache_data
def load_outputs() -> dict[str, object]:
    required = [
        TABLES / "scenario_summary.csv",
        TABLES / "sector_stress_results.csv",
        TABLES / "risk_factor_quantiles.csv",
        TABLES / "forecast_accuracy.csv",
        TABLES / "forecast_holdout.csv",
        TABLES / "vulnerable_borrowers.csv",
        METRICS / "run_summary.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Pipeline outputs are missing. Run `python scripts/run_pipeline.py --config config/project.yaml`."
        )
    with (METRICS / "run_summary.json").open("r", encoding="utf-8") as handle:
        run_summary = json.load(handle)
    return {
        "scenario": pd.read_csv(TABLES / "scenario_summary.csv"),
        "sector": pd.read_csv(TABLES / "sector_stress_results.csv"),
        "quantiles": pd.read_csv(TABLES / "risk_factor_quantiles.csv", parse_dates=["date"]),
        "forecast_accuracy": pd.read_csv(TABLES / "forecast_accuracy.csv"),
        "forecast_holdout": pd.read_csv(TABLES / "forecast_holdout.csv", parse_dates=["date"]),
        "borrowers": pd.read_csv(TABLES / "vulnerable_borrowers.csv"),
        "run": run_summary,
    }


try:
    outputs = load_outputs()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

scenario_summary = outputs["scenario"]
sector_results = outputs["sector"]
quantiles = outputs["quantiles"]
forecast_accuracy = outputs["forecast_accuracy"]
forecast_holdout = outputs["forecast_holdout"]
borrowers = outputs["borrowers"]
run_summary = outputs["run"]

st.title("⚡ GridShock — Energy-to-Credit Stress Testing")
st.caption(
    "Electricity-price forecasting, SME cash-flow transmission and Monte Carlo portfolio-loss simulation."
)

scenario_names = scenario_summary["scenario"].tolist()
selected_scenario = st.sidebar.selectbox("Scenario", scenario_names)
selected = scenario_summary.loc[scenario_summary["scenario"] == selected_scenario].iloc[0]
baseline = scenario_summary.loc[scenario_summary["scenario_slug"] == "baseline"].iloc[0]
loss_change = selected["expected_loss_eur"] / max(baseline["expected_loss_eur"], 1) - 1

columns = st.columns(5)
columns[0].metric("Expected loss", euro(float(selected["expected_loss_eur"])), f"{loss_change:+.1%} vs baseline")
columns[1].metric("99% loss", euro(float(selected["var_99_eur"])))
columns[2].metric("Mean default rate", f"{float(selected['mean_default_rate']):.2%}")
columns[3].metric("Covenant breaches", f"{float(selected['mean_covenant_breach_rate']):.2%}")
columns[4].metric("Mean electricity price", f"€{float(selected['mean_energy_price_eur_mwh']):.1f}/MWh")

with st.expander("Business question", expanded=True):
    st.markdown(
        "**How would a prolonged energy-price shock affect SME cash flow and the bank’s credit losses?**"
    )
    st.write(
        "GridShock forecasts electricity prices, translates energy, rate and demand shocks into borrower cash flow and probability of default, and simulates the resulting portfolio-loss distribution."
    )

overview_tab, forecast_tab, paths_tab, sectors_tab, borrowers_tab = st.tabs(
    ["Scenario overview", "Forecast models", "Risk-factor paths", "Sector concentration", "Borrower drill-down"]
)

with overview_tab:
    chart = px.bar(
        scenario_summary.sort_values("expected_loss_eur"),
        x="expected_loss_eur",
        y="scenario",
        orientation="h",
        labels={"expected_loss_eur": "Expected loss (EUR)", "scenario": ""},
        title="Expected portfolio loss by scenario",
    )
    st.plotly_chart(chart, use_container_width=True)
    display = scenario_summary[
        [
            "scenario",
            "expected_loss_eur",
            "var_95_eur",
            "var_99_eur",
            "mean_default_rate",
            "mean_covenant_breach_rate",
            "mean_energy_price_eur_mwh",
        ]
    ].copy()
    st.dataframe(display, use_container_width=True, hide_index=True)

with forecast_tab:
    st.subheader("Out-of-time model comparison")
    st.dataframe(forecast_accuracy, use_container_width=True, hide_index=True)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=forecast_holdout["date"],
            y=forecast_holdout["electricity_price_eur_mwh"],
            name="Actual",
        )
    )
    figure.add_trace(
        go.Scatter(x=forecast_holdout["date"], y=forecast_holdout["seasonal_naive"], name="Seasonal naive")
    )
    figure.add_trace(
        go.Scatter(x=forecast_holdout["date"], y=forecast_holdout["sarimax"], name="SARIMAX")
    )
    figure.update_layout(title="Holdout electricity-price forecasts", yaxis_title="EUR/MWh")
    st.plotly_chart(figure, use_container_width=True)

with paths_tab:
    variable = st.selectbox("Risk factor", ["energy", "rates", "industry"])
    fan = quantiles.loc[
        (quantiles["scenario"] == selected_scenario) & (quantiles["variable"] == variable)
    ].copy()
    fan_figure = go.Figure()
    fan_figure.add_trace(
        go.Scatter(x=fan["date"], y=fan["p90"], line={"width": 0}, showlegend=False)
    )
    fan_figure.add_trace(
        go.Scatter(
            x=fan["date"],
            y=fan["p10"],
            fill="tonexty",
            line={"width": 0},
            name="P10–P90",
        )
    )
    fan_figure.add_trace(go.Scatter(x=fan["date"], y=fan["p50"], name="Median"))
    fan_figure.update_layout(title=f"{variable.title()} simulation range — {selected_scenario}")
    st.plotly_chart(fan_figure, use_container_width=True)

with sectors_tab:
    sector = sector_results.loc[sector_results["scenario"] == selected_scenario].copy()
    sector_chart = px.bar(
        sector.sort_values("stressed_expected_loss_eur"),
        x="stressed_expected_loss_eur",
        y="sector",
        orientation="h",
        labels={"stressed_expected_loss_eur": "Stressed expected loss (EUR)", "sector": ""},
        title="Sector contribution to stressed expected loss",
    )
    st.plotly_chart(sector_chart, use_container_width=True)
    st.dataframe(sector, use_container_width=True, hide_index=True)

with borrowers_tab:
    selected_borrowers = borrowers.loc[borrowers["scenario"] == selected_scenario].copy()
    st.write("Borrowers with the largest incremental expected loss under the selected scenario.")
    st.dataframe(
        selected_borrowers[
            [
                "borrower_id",
                "sector",
                "annual_revenue_eur",
                "baseline_pd",
                "stressed_pd",
                "pd_multiplier",
                "mean_stressed_dscr",
                "covenant_breach_probability",
                "incremental_expected_loss_eur",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

st.caption(
    f"Selected forecast model: {run_summary['selected_forecast_model']} · "
    f"{run_summary['borrowers']:,} synthetic borrowers · "
    f"{run_summary['simulations_per_scenario']:,} simulations per scenario"
)
