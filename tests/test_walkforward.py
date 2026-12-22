import numpy as np
import pandas as pd
import pytest

from backtest_lab.cli import main
from backtest_lab.data import synthetic_prices
from backtest_lab.engine import run
from backtest_lab.metrics import sharpe_ci
from backtest_lab.research import walk_forward
from backtest_lab.strategies import BuyAndHold

GRID = {"fast": [5, 20], "slow": [50, 100]}


def returns_with_sharpe(true_sharpe: float, years: int, seed: int) -> pd.Series:
    """Independent daily returns whose true annualised Sharpe is known exactly."""
    rng = np.random.default_rng(seed)
    daily_sd = 0.01
    mean = true_sharpe * daily_sd / np.sqrt(252)
    return pd.Series(rng.normal(mean, daily_sd, years * 252))


# --- bootstrap confidence interval ---------------------------------------------


def test_ci_contains_true_sharpe_most_of_the_time():
    # A 95% interval should contain the true value in roughly 95% of samples.
    hits = 0
    for seed in range(40):
        lo, hi = sharpe_ci(returns_with_sharpe(1.0, years=8, seed=seed), n_boot=500, seed=seed)
        hits += lo <= 1.0 <= hi
    assert hits >= 34  # 85%+; exact coverage of block bootstrap on 40 draws is noisy


def test_ci_width_shrinks_with_more_data():
    short = sharpe_ci(returns_with_sharpe(1.0, years=3, seed=1))
    long = sharpe_ci(returns_with_sharpe(1.0, years=30, seed=1))
    assert (long[1] - long[0]) < 0.5 * (short[1] - short[0])  # ~1/sqrt(years)


def test_ci_width_matches_textbook_standard_error():
    # Lo (2002): SE of annual Sharpe is about sqrt((1 + SR^2/2) / years).
    lo, hi = sharpe_ci(returns_with_sharpe(1.0, years=10, seed=3))
    expected_width = 2 * 1.96 * np.sqrt((1 + 0.5) / 10)
    assert (hi - lo) == pytest.approx(expected_width, rel=0.25)


def test_ci_is_reproducible_and_handles_short_series():
    r = returns_with_sharpe(0.5, years=2, seed=0)
    assert sharpe_ci(r, seed=7) == sharpe_ci(r, seed=7)
    assert all(np.isnan(sharpe_ci(r.iloc[:10])))


def test_risk_free_lowers_sharpe():
    prices = synthetic_prices()
    zero = run(prices, BuyAndHold()).metrics["sharpe"]
    india = run(prices, BuyAndHold(), risk_free=0.065).metrics["sharpe"]
    assert india < zero


# --- walk-forward --------------------------------------------------------------


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(n_days=1200, seed=4)


@pytest.fixture(scope="module")
def report(prices):
    return walk_forward(prices, "sma", GRID, train_bars=400, test_bars=200)


def test_windows_tile_the_out_of_sample_period(report, prices):
    w = report.windows
    assert len(w) == 4  # (1200 - 400) / 200
    assert w["test_start"].iloc[0] == str(prices.index[400].date())
    assert w["test_end"].iloc[-1] == str(prices.index[-1].date())
    # Each test period starts the trading day after the previous one ends.
    for prev_end, nxt in zip(w["test_end"].iloc[:-1], w["test_start"].iloc[1:], strict=True):
        i = prices.index.get_loc(pd.Timestamp(prev_end))
        assert prices.index[i + 1] == pd.Timestamp(nxt)


def test_training_always_ends_before_trading_starts(report):
    assert (pd.to_datetime(report.windows["train_start"]) < pd.to_datetime(report.windows["test_start"])).all()


def test_joined_returns_cover_every_test_day_once(report, prices):
    r = report.returns
    assert r.index.is_unique and r.index.is_monotonic_increasing
    assert len(r) == len(prices) - 400
    assert report.out_of_sample["start"] == str(prices.index[400].date())


def test_window_returns_match_joined_curve(report):
    total_from_windows = float(np.prod(1 + report.windows["out_of_sample_return"]) - 1)
    assert report.out_of_sample["total_return"] == pytest.approx(total_from_windows, rel=1e-9)


def test_future_data_does_not_change_earlier_windows(prices):
    """The whole point of walk-forward: window k may only use data before its test end."""
    tampered = prices.copy()
    tampered.iloc[1000:, :4] *= 2.0  # change only the last 200 bars (the final window)
    a = walk_forward(prices, "sma", GRID, train_bars=400, test_bars=200).windows
    b = walk_forward(tampered, "sma", GRID, train_bars=400, test_bars=200).windows
    pd.testing.assert_frame_equal(a.iloc[:-1], b.iloc[:-1])


def test_short_final_stub_is_dropped():
    p = synthetic_prices(n_days=400 + 200 + 50, seed=1)
    rep = walk_forward(p, "sma", GRID, train_bars=400, test_bars=200)
    assert len(rep.windows) == 1  # 50 bars < half a test window


@pytest.mark.parametrize("kwargs", [{"train_bars": 10}, {"test_bars": 5}, {"train_bars": 5000}])
def test_bad_window_sizes(prices, kwargs):
    with pytest.raises(ValueError):
        walk_forward(prices, "sma", GRID, **kwargs)


def test_cli_walkforward(capsys):
    code = main(
        [
            "walkforward",
            "--synthetic",
            "--strategy",
            "sma",
            "-g",
            "fast=10,20",
            "-g",
            "slow=50,100",
            "--train",
            "400",
            "--test",
            "250",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "walk-forward windows" in out and "95% CI" in out


def test_cli_run_shows_ci_and_accepts_risk_free(capsys):
    assert main(["run", "--synthetic", "--strategy", "hold", "--risk-free", "0.065"]) == 0
    assert "sharpe 95% CI" in capsys.readouterr().out


# --- CLI paths and charts ----------------------------------------------------------


def test_cli_compare_and_chart(tmp_path, capsys):
    chart = tmp_path / "c.png"
    assert main(["compare", "--synthetic", "--chart", str(chart)]) == 0
    out = capsys.readouterr().out
    assert "BuyAndHold()" in out and "DonchianBreakout" in out
    assert chart.stat().st_size > 10_000  # a real PNG, not an empty file


def test_cli_sweep_and_run_json(capsys):
    assert main(["sweep", "--synthetic", "--strategy", "sma", "-g", "fast=10,20", "-g", "slow=50,100"]) == 0
    assert "out-of-sample" in capsys.readouterr().out
    assert main(["run", "--synthetic", "--strategy", "rsi", "--json"]) == 0
    import json

    data = json.loads(capsys.readouterr().out)
    assert len(data["sharpe_ci95"]) == 2


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--synthetic", "--strategy", "sma", "-p", "fast"],
        ["run", "--csv", "missing.csv", "--strategy", "hold"],
        ["sweep", "--synthetic", "--strategy", "sma", "-g", "fast"],
    ],
)
def test_cli_bad_input_exits_2(args):
    assert main(args) == 2
