import numpy as np
import pandas as pd
import pytest

from backtest_lab.data import synthetic_prices
from backtest_lab.engine import Costs, run
from backtest_lab.strategies import BuyAndHold, DonchianBreakout, RsiReversion, SmaCross, Strategy

NO_COSTS = Costs(commission_bps=0, slippage_bps=0)


def flat_bars(prices):
    """Bars where open == high == low == close, handy for hand-checked numbers."""
    idx = pd.bdate_range("2024-01-01", periods=len(prices))
    p = np.asarray(prices, dtype=float)
    return pd.DataFrame({"open": p, "high": p, "low": p, "close": p}, index=idx)


class Recorder(Strategy):
    """Wraps a strategy and records what it saw and what it decided."""

    def __init__(self, inner):
        self.inner = inner
        self.seen_last_dates, self.decisions = [], []

    def reset(self):
        self.inner.reset()
        self.seen_last_dates, self.decisions = [], []

    def target(self, history):
        self.seen_last_dates.append(history.index[-1])
        d = self.inner.target(history)
        self.decisions.append(d)
        return d


# --- the important ones: no look-ahead -------------------------------------


@pytest.mark.parametrize("make", [lambda: SmaCross(10, 30), lambda: RsiReversion(), lambda: DonchianBreakout(20, 10)])
def test_changing_the_future_does_not_change_past_decisions(make):
    """If a strategy's decision at day t changes when we edit day t+1..end, it is peeking."""
    prices = synthetic_prices(n_days=400, seed=3)
    cut = 250
    tampered = prices.copy()
    tampered.iloc[cut:, :4] *= 1.5  # wildly different future

    a, b = Recorder(make()), Recorder(make())
    run(prices, a, costs=NO_COSTS)
    run(tampered, b, costs=NO_COSTS)
    assert a.decisions[:cut] == b.decisions[:cut]


def test_strategy_only_ever_sees_bars_up_to_today():
    prices = synthetic_prices(n_days=50, seed=1)
    rec = Recorder(BuyAndHold())
    run(prices, rec)
    # Called once per bar except the last (no tomorrow to trade on), each time ending at that bar.
    assert rec.seen_last_dates == list(prices.index[:-1])


def test_signal_fills_at_next_open_not_same_close():
    # Close jumps on day 2; a strategy deciding at that close must pay day 3's open.
    bars = flat_bars([100, 100, 120, 130, 130])
    bars.loc[bars.index[3], "open"] = 125
    bars.loc[bars.index[3], "high"] = 130

    class BuyOnDay2(Strategy):
        def target(self, history):
            return 1.0 if len(history) >= 3 else 0.0

    r = run(bars, BuyOnDay2(), initial_cash=1250, costs=NO_COSTS)
    assert r.fills.index[0] == bars.index[3]
    assert r.fills["price"].iloc[0] == 125
    assert r.fills["units"].iloc[0] == 10


# --- accounting -------------------------------------------------------------


def test_buy_and_hold_tracks_price_without_costs():
    bars = flat_bars([100, 100, 110, 121])
    r = run(bars, BuyAndHold(), initial_cash=10_000, costs=NO_COSTS)
    # Buys 100 shares at day-1 open (100), so equity follows the price from then on.
    assert list(r.equity.round(6)) == [10_000, 10_000, 11_000, 12_100]


def test_costs_reduce_equity_by_exact_amount():
    bars = flat_bars([100, 100, 100])
    r = run(bars, BuyAndHold(), initial_cash=10_000, costs=Costs(commission_bps=10, slippage_bps=0))
    units = r.fills["units"].iloc[0]
    assert units == 99  # 100 shares + 0.1% cost would exceed cash
    assert r.equity.iloc[-1] == pytest.approx(10_000 - units * 100 * 0.001)


def test_slippage_makes_buys_more_expensive():
    bars = flat_bars([100] * 4)
    r = run(bars, BuyAndHold(), initial_cash=100_000, costs=Costs(commission_bps=0, slippage_bps=50))
    assert r.fills["price"].iloc[0] == pytest.approx(100.5)


def test_cash_never_goes_negative_long_only():
    prices = synthetic_prices(n_days=600, seed=5)
    r = run(prices, SmaCross(5, 20))
    cash = r.equity - r.position * prices["close"]
    assert (cash >= -1e-6).all()


def test_long_only_clips_short_signals():
    class AlwaysShort(Strategy):
        def target(self, history):
            return -1.0

    r = run(synthetic_prices(n_days=30), AlwaysShort())
    assert len(r.fills) == 0 and (r.position == 0).all()


def test_shorting_profits_when_price_falls():
    class AlwaysShort(Strategy):
        def target(self, history):
            return -1.0

    bars = flat_bars([100, 100, 90, 80])
    r = run(bars, AlwaysShort(), initial_cash=10_000, costs=NO_COSTS, allow_short=True)
    assert r.equity.iloc[-1] == pytest.approx(12_000)


def test_round_trip_pnl_matches_equity_change():
    bars = flat_bars([100, 100, 110, 110, 105, 105])

    class InThenOut(Strategy):
        def target(self, history):
            return 1.0 if len(history) < 3 else 0.0

    r = run(bars, InThenOut(), initial_cash=1000, costs=NO_COSTS)
    assert len(r.round_trips) == 1
    trip = r.round_trips.iloc[0]
    assert trip["pnl"] == pytest.approx(r.equity.iloc[-1] - 1000)


def test_running_twice_gives_same_result():
    prices = synthetic_prices(n_days=500)
    s = RsiReversion()
    assert run(prices, s).metrics == run(prices, s).metrics  # reset() clears state


def test_needs_two_bars():
    with pytest.raises(ValueError):
        run(flat_bars([100]), BuyAndHold())
