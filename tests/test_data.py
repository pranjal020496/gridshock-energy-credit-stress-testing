from __future__ import annotations

from pathlib import Path

from gridshock.config import load_yaml, with_fast_overrides
from gridshock.data import generate_market_history, generate_sme_portfolio

CONFIG = Path(__file__).resolve().parents[1] / "config" / "project.yaml"


def test_generated_data_is_reproducible_and_valid() -> None:
    config = with_fast_overrides(load_yaml(CONFIG))
    history_a = generate_market_history(config)
    history_b = generate_market_history(config)
    portfolio = generate_sme_portfolio(config)

    assert history_a.equals(history_b)
    assert len(history_a) >= 96
    assert history_a["electricity_price_eur_mwh"].min() > 0
    assert len(portfolio) == config["data"]["n_borrowers"]
    assert portfolio["borrower_id"].is_unique
    assert portfolio["baseline_pd"].between(0, 1).all()
    assert portfolio["ead_eur"].gt(0).all()
    assert portfolio["sector"].nunique() == 6
