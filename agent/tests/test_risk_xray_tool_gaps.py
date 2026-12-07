"""Tool ingestion must preserve gaps before the risk engine sees prices."""

import json
import numpy as np
import pandas as pd
import pytest
from backtest.risk_xray import compute_risk_xray
from src.tools.portfolio_risk_tool import PortfolioRiskXrayTool


@pytest.mark.parametrize("bad_close", [None, "invalid", "missing"])
def test_risk_tool_preserves_invalid_price_dates(bad_close):
    dates = pd.bdate_range("2026-01-01", periods=40)
    values = [100.0 + i + (i % 3) for i in range(40)]
    records = [{"date": str(date.date()), "close": value} for date, value in zip(dates, values)]
    if bad_close == "missing":
        del records[20]["close"]
    else:
        records[20]["close"] = bad_close
    expected_values = values.copy()
    expected_values[20] = float("nan")
    expected = compute_risk_xray(pd.DataFrame({"AAA": expected_values}, index=dates), {"AAA": 1.0})
    tool = PortfolioRiskXrayTool(data_fetcher=lambda **kwargs: {"AAA": records})
    actual = json.loads(tool.execute(symbols=["AAA"], start_date="2026-01-01", end_date="2026-04-01"))
    assert actual["status"] == "ok", actual
    assert actual["data"]["inputs"]["return_observations"] == 37
    assert actual["data"]["volatility"] == pytest.approx(expected["volatility"])


@pytest.mark.parametrize(
    "watch_has_prices", [True, False], ids=["alternate-bars", "unavailable"]
)
@pytest.mark.parametrize(
    "held_weights", [{"A": 1.0}, {"A": 1.5, "B": -0.5}], ids=["long", "hedged"]
)
def test_unheld_symbol_does_not_change_risk_sample(held_weights, watch_has_prices):
    dates = pd.bdate_range("2026-01-01", periods=64).strftime("%Y-%m-%d")
    quotes = {
        "A": [{"date": date, "close": 100 + i + i % 3} for i, date in enumerate(dates)],
        "B": [{"date": date, "close": 150 - i + i % 5} for i, date in enumerate(dates)],
    }
    if watch_has_prices:
        quotes["WATCH"] = [
            {"date": date, "close": 80 + i} for i, date in enumerate(dates[::2])
        ]
    fetched = []

    def fetch(*, codes, **kwargs):
        fetched.append(list(codes))
        return {
            **{symbol: quotes[symbol] for symbol in codes if symbol in quotes},
            "_unresolved": [symbol for symbol in codes if symbol not in quotes],
        }

    tool = PortfolioRiskXrayTool(data_fetcher=fetch)
    symbols = list(held_weights)
    window = {"start_date": dates[0], "end_date": dates[-1]}
    baseline = json.loads(tool.execute(symbols=symbols, weights=held_weights, **window))
    actual = json.loads(
        tool.execute(
            symbols=[*symbols, "WATCH"],
            weights={**held_weights, "WATCH": -0.0},
            **window,
        )
    )
    assert baseline["status"] == "ok", baseline
    assert baseline["data"]["inputs"]["return_observations"] == 63
    assert baseline["meta"]["excluded_zero_weight_symbols"] == []
    assert actual["data"] == baseline["data"]
    assert actual["meta"] == {
        **baseline["meta"],
        "excluded_zero_weight_symbols": ["WATCH"],
    }
    assert fetched == [symbols, symbols]


def test_zero_weight_exclusion_is_reported_even_when_symbol_is_unavailable():
    dates = pd.bdate_range("2026-01-01", periods=40).strftime("%Y-%m-%d")
    fetched = []

    def fetch(*, codes, **kwargs):
        fetched.append(list(codes))
        return {
            "A": [{"date": date, "close": 100 + i} for i, date in enumerate(dates)],
            "_unresolved": [symbol for symbol in codes if symbol != "A"],
        }

    tool = PortfolioRiskXrayTool(data_fetcher=fetch)
    actual = json.loads(
        tool.execute(
            symbols=["A", "TYPO"],
            weights={"A": 1.0, "TYPO": 0.0},
            start_date=dates[0],
            end_date=dates[-1],
        )
    )

    assert actual["status"] == "ok", actual
    assert actual["data"]["inputs"]["symbols"] == ["A"]
    assert actual["data"]["skipped"] == []
    assert actual["meta"]["unresolved_symbols"] == []
    assert actual["meta"]["excluded_zero_weight_symbols"] == ["TYPO"]
    assert fetched == [["A"]]


def test_risk_tool_rejects_an_all_zero_basket_before_fetch():
    tool = PortfolioRiskXrayTool(
        data_fetcher=lambda **kwargs: pytest.fail("there are no positions to fetch")
    )
    actual = json.loads(tool.execute(symbols=["A", "B"], weights={"A": 0.0, "B": -0.0}))
    assert actual["status"] == "error"
    assert "nonzero position" in actual["error"]


def _mixed_calendar_quotes():
    """Seven-day crypto closes beside a Monday-to-Friday equity."""
    every_day = pd.date_range("2026-01-01", periods=120, freq="D")
    weekdays = every_day[every_day.dayofweek < 5]
    coin = [
        100.0 * (1.02 if i % 2 else 0.99) ** (i % 7) + i
        for i in range(len(every_day))
    ]
    # The equity falls over every weekend and recovers a little each weekday,
    # so dropping the Friday-to-Monday returns hides its whole decline.
    stock, level = [], 100.0
    for date in weekdays:
        level *= 0.96 if date.dayofweek == 0 else 1.005
        stock.append(level)
    quotes = {
        "COIN": [{"date": str(d.date()), "close": v} for d, v in zip(every_day, coin)],
        "STOCK": [{"date": str(d.date()), "close": v} for d, v in zip(weekdays, stock)],
    }
    shared = pd.DataFrame(
        {
            "COIN": pd.Series(coin, index=every_day).reindex(weekdays),
            "STOCK": pd.Series(stock, index=weekdays),
        }
    )
    return quotes, shared


def test_risk_tool_measures_mixed_calendars_between_shared_dates():
    quotes, shared = _mixed_calendar_quotes()
    weights = {"COIN": 0.5, "STOCK": 0.5}
    tool = PortfolioRiskXrayTool(data_fetcher=lambda **kwargs: dict(quotes))
    actual = json.loads(
        tool.execute(
            symbols=["COIN", "STOCK"],
            weights=weights,
            start_date="2026-01-01",
            end_date="2026-04-30",
        )
    )
    assert actual["status"] == "ok", actual

    # A position held over the weekend earns the Friday-to-Monday move; the
    # weekend dates the equity never traded are a calendar gap, not a price gap.
    expected = compute_risk_xray(shared, weights)
    returns = shared.pct_change(fill_method=None).dropna()
    data = actual["data"]
    assert data["inputs"]["return_observations"] == len(returns) == len(shared) - 1
    assert data["volatility"] == pytest.approx(expected["volatility"])
    assert data["drawdown"]["max_drawdown"] == pytest.approx(
        expected["drawdown"]["max_drawdown"]
    )


def test_risk_tool_mixed_calendars_still_break_on_a_missing_price():
    quotes, shared = _mixed_calendar_quotes()
    # A weekday bar the equity did report, without a usable close.
    quotes["STOCK"][30] = {"date": quotes["STOCK"][30]["date"], "close": None}
    shared.iloc[30, shared.columns.get_loc("STOCK")] = np.nan
    weights = {"COIN": 0.5, "STOCK": 0.5}
    tool = PortfolioRiskXrayTool(data_fetcher=lambda **kwargs: dict(quotes))
    actual = json.loads(
        tool.execute(
            symbols=["COIN", "STOCK"],
            weights=weights,
            start_date="2026-01-01",
            end_date="2026-04-30",
        )
    )
    assert actual["status"] == "ok", actual
    observed = shared.pct_change(fill_method=None).dropna()
    assert actual["data"]["inputs"]["return_observations"] == len(observed)
    assert len(observed) == len(shared) - 3
    assert actual["data"]["volatility"] == pytest.approx(
        compute_risk_xray(shared, weights)["volatility"]
    )
