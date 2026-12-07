import numpy as np
import pandas as pd
import pytest
from backtest.risk_xray import compute_risk_xray


def test_risk_xray_returns_do_not_bridge_missing_prices():
    closes = pd.DataFrame(
        {
            "a": [100.0, 110.0, np.nan, 120.0, 132.0, 125.0],
            "b": [100.0, 105.0, 107.0, 109.0, 112.0, 115.0],
        },
        index=pd.date_range("2025-01-01", periods=6),
    )
    observed = closes.pct_change(fill_method=None).dropna()
    portfolio = observed.mean(axis=1)
    actual = compute_risk_xray(closes, {"a": 0.5, "b": 0.5}, min_history=2)
    assert actual["inputs"]["return_observations"] == len(observed)
    assert actual["volatility"]["daily_vol"] == pytest.approx(portfolio.std(ddof=1))


def test_risk_xray_refuses_prices_with_no_adjacent_shared_returns():
    closes = pd.DataFrame(
        {"a": [100.0, np.nan, 110.0, np.nan, 120.0]},
        index=pd.date_range("2025-01-01", periods=5),
    )
    with pytest.raises(ValueError, match="no overlapping return"):
        compute_risk_xray(closes, {"a": 1.0}, min_history=2)


def test_risk_xray_skips_dates_a_symbol_has_no_bar_for():
    dates = pd.date_range("2025-01-03", periods=6)  # Fri, Sat, Sun, Mon, Tue, Wed
    closes = pd.DataFrame(
        {
            "coin": [100.0, 101.0, 99.0, 104.0, 103.0, 108.0],
            "stock": [50.0, np.nan, np.nan, 45.0, 46.0, 47.0],
        },
        index=dates,
    )
    observed = closes.notna()
    shared = closes.loc[observed.all(axis=1)]
    expected = shared.pct_change(fill_method=None).dropna().mean(axis=1)
    actual = compute_risk_xray(
        closes, {"coin": 0.5, "stock": 0.5}, min_history=2, observed=observed
    )
    assert actual["inputs"]["return_observations"] == len(expected) == 3
    assert actual["volatility"]["daily_vol"] == pytest.approx(expected.std(ddof=1))
