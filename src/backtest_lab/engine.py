"""The backtest loop.

Timeline for every bar t:

    open[t]   fill the order decided at close[t-1]   (with slippage + costs)
    close[t]  mark the portfolio to market
              ask the strategy for a new target, using bars 0..t only

Because the order is filled one bar later, the strategy can never trade at a
price it used to make the decision. That single rule is what prevents the most
common backtesting bug (look-ahead bias).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .metrics import summarize
from .strategies import Strategy


@dataclass
class Costs:
    """Per-side costs in basis points (1 bp = 0.01%).

    Defaults are a rough approximation of Indian equity delivery trades with a
    discount broker: brokerage is small, but STT, exchange fees, stamp duty and
    GST add up to roughly 10-12 bp per side. Slippage of 5 bp is a guess for
    liquid large caps; illiquid stocks are much worse.
    """

    commission_bps: float = 11.0
    slippage_bps: float = 5.0


@dataclass
class Result:
    strategy: str
    equity: pd.Series
    position: pd.Series  # shares held at each close
    exposure: pd.Series  # position value / equity at each close
    fills: pd.DataFrame
    round_trips: pd.DataFrame
    metrics: dict = field(default_factory=dict)


def _round_trips(fills: pd.DataFrame) -> pd.DataFrame:
    """Pair fills into round trips (flat -> in position -> flat) and compute their P&L."""
    rows, open_trip, units = [], None, 0.0
    for when, f in fills.iterrows():
        before = units
        units += f["units"]
        if before == 0 and units != 0:
            open_trip = {"entry": when, "entry_price": f["price"], "cash_flow": 0.0, "costs": 0.0}
        if open_trip is not None:
            open_trip["cash_flow"] -= f["units"] * f["price"]
            open_trip["costs"] += f["cost"]
        if open_trip is not None and units == 0:
            pnl = open_trip["cash_flow"] - open_trip["costs"]
            rows.append({**open_trip, "exit": when, "exit_price": f["price"], "pnl": pnl})
            open_trip = None
    cols = ["entry", "exit", "entry_price", "exit_price", "pnl", "costs"]
    return pd.DataFrame(rows, columns=[*cols, "cash_flow"])[cols] if rows else pd.DataFrame(columns=cols)


def run(
    prices: pd.DataFrame,
    strategy: Strategy,
    initial_cash: float = 1_000_000.0,
    costs: Costs | None = None,
    allow_short: bool = False,
    whole_shares: bool = True,
    risk_free: float = 0.0,
) -> Result:
    costs = costs or Costs()
    strategy.reset()
    n = len(prices)
    if n < 2:
        raise ValueError("need at least 2 bars")

    opens = prices["open"].to_numpy()
    closes = prices["close"].to_numpy()
    dates = prices.index

    cash, units = float(initial_cash), 0.0
    pending_target: float | None = None
    equity = np.empty(n)
    held = np.empty(n)
    fills = []

    for t in range(n):
        # 1. Execute yesterday's decision at today's open.
        if pending_target is not None:
            equity_at_open = cash + units * opens[t]
            wanted_value = pending_target * equity_at_open
            # Buy at a slightly worse price than the open, sell slightly lower.
            direction = np.sign(wanted_value - units * opens[t])
            fill_price = opens[t] * (1 + direction * costs.slippage_bps / 1e4)
            wanted_units = wanted_value / fill_price
            if whole_shares:
                wanted_units = math.floor(wanted_units) if wanted_units >= 0 else math.ceil(wanted_units)
            trade = wanted_units - units
            if trade != 0:
                cost = abs(trade) * fill_price * costs.commission_bps / 1e4
                # Never let costs push cash below zero on a full buy.
                if trade > 0 and trade * fill_price + cost > cash + 1e-9:
                    affordable = cash / (fill_price * (1 + costs.commission_bps / 1e4))
                    trade = math.floor(affordable) if whole_shares else affordable
                    cost = abs(trade) * fill_price * costs.commission_bps / 1e4
                if trade != 0:
                    cash -= trade * fill_price + cost
                    units += trade
                    fills.append({"date": dates[t], "units": trade, "price": fill_price, "cost": cost})
            pending_target = None

        # 2. Mark to market at the close.
        equity[t] = cash + units * closes[t]
        held[t] = units

        # 3. Decide for tomorrow using only bars 0..t.
        if t < n - 1:
            target = float(strategy.target(prices.iloc[: t + 1]))
            if not allow_short:
                target = max(target, 0.0)
            target = min(max(target, -1.0), 1.0)
            current = units * closes[t] / equity[t] if equity[t] else 0.0
            # Skip tiny rebalances that would only generate costs.
            if abs(target - current) > 0.02 or (target == 0 and units != 0):
                pending_target = target

    equity_s = pd.Series(equity, index=dates, name="equity")
    held_s = pd.Series(held, index=dates, name="shares")
    exposure = held_s * prices["close"] / equity_s
    fills_df = pd.DataFrame(fills).set_index("date") if fills else pd.DataFrame(columns=["units", "price", "cost"])
    trips = _round_trips(fills_df)
    result = Result(repr(strategy), equity_s, held_s, exposure.rename("exposure"), fills_df, trips)
    result.metrics = summarize(equity_s, exposure, fills_df, trips, initial_cash, risk_free=risk_free)
    return result
