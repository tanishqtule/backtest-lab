import numpy as np
import pandas as pd
import pytest

from backtest_lab.data import DataError, load_csv, synthetic_prices, validate
from backtest_lab.metrics import cagr, longest_drawdown_days, max_drawdown, sharpe, sortino
from backtest_lab.research import grid, sweep
from backtest_lab.strategies import SmaCross, make, rsi


def series(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


# --- metrics ----------------------------------------------------------------


def test_cagr_one_year_doubling():
    eq = series(np.linspace(100, 200, 253))  # 252 steps = 1 year
    assert cagr(eq) == pytest.approx(1.0)


def test_max_drawdown_and_duration():
    eq = series([100, 120, 90, 100, 130, 125])
    assert max_drawdown(eq) == pytest.approx(90 / 120 - 1)
    assert longest_drawdown_days(eq) == 2


def test_sharpe_of_constant_returns_is_zero_not_inf():
    assert sharpe(series([0.01] * 10)) == 0.0


def test_sharpe_sign_and_scale():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 10_000))
    assert sharpe(r) == pytest.approx(0.001 / 0.01 * np.sqrt(252), rel=0.1)
    assert sharpe(-r) < 0


def test_sortino_ignores_upside_volatility():
    calm_down = pd.Series([0.02, -0.01, 0.02, -0.01])
    wild_up = pd.Series([0.08, -0.01, 0.08, -0.01])
    assert sortino(wild_up) > sortino(calm_down)


# --- indicators -------------------------------------------------------------


def test_rsi_extremes():
    assert rsi(np.arange(1, 30, dtype=float), 14) == 100.0
    assert rsi(np.arange(30, 1, -1, dtype=float), 14) == pytest.approx(0.0)


def test_rsi_known_value():
    # Alternating +1 / -1 moves: average gain == average loss -> RSI 50.
    close = np.cumsum([100] + [1, -1] * 20).astype(float)
    assert rsi(close, 14) == pytest.approx(50, abs=3)


def test_sma_validation():
    with pytest.raises(ValueError):
        SmaCross(fast=50, slow=20)


def test_make_unknown_strategy():
    with pytest.raises(ValueError, match="unknown strategy"):
        make("magic")


# --- data -------------------------------------------------------------------


def test_synthetic_is_reproducible_and_valid():
    a, b = synthetic_prices(seed=4), synthetic_prices(seed=4)
    pd.testing.assert_frame_equal(a, b)
    validate(a)


def test_validate_rejects_duplicates_and_bad_bars():
    df = synthetic_prices(n_days=10)
    with pytest.raises(DataError, match="duplicate"):
        validate(pd.concat([df, df.iloc[[3]]]))
    broken = df.copy()
    broken.iloc[2, broken.columns.get_loc("high")] = broken.iloc[2]["low"] * 0.5
    with pytest.raises(DataError, match="high/low"):
        validate(broken)


def test_validate_sorts_unsorted_dates():
    df = synthetic_prices(n_days=10)
    assert validate(df.iloc[::-1]).index.is_monotonic_increasing


def test_load_csv_yahoo_style(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text(
        "Date,Open,High,Low,Close,Adj Close,Volume\n"
        "2024-01-02,100,105,99,104,50,1000\n"
        "2024-01-03,104,106,101,102,49,1200\n"
    )
    df = load_csv(p)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df["close"].iloc[-1] == 102  # Adj Close is ignored


def test_load_csv_missing_prices(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("Date,Open,High,Low,Close\n2024-01-02,100,105,99,\n2024-01-03,104,106,101,102\n")
    with pytest.raises(DataError, match="missing prices"):
        load_csv(p)


# --- research ---------------------------------------------------------------


def test_grid_is_cartesian_product():
    assert len(grid({"a": [1, 2], "b": [3, 4, 5]})) == 6


def test_sweep_skips_invalid_combos_and_reports_oos():
    prices = synthetic_prices(n_days=800, seed=2)
    rep = sweep(prices, "sma", {"fast": [5, 50], "slow": [20, 100]}, split=0.6)
    assert len(rep.table) == 3  # (50, 20) is invalid
    assert rep.split_date == str(prices.index[int(800 * 0.6)].date())
    assert "out-of-sample" in rep.summary()


def test_oos_period_starts_exactly_at_split():
    prices = synthetic_prices(n_days=600, seed=9)
    rep = sweep(prices, "sma", {"fast": [10], "slow": [50]}, split=0.5)
    assert rep.out_of_sample["start"] == rep.split_date
