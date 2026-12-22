"""Parameter tuning with honest out-of-sample checks.

Trying many parameter combinations and reporting the best one is how most
"amazing" backtests are made. Two defences, from simple to stronger:

sweep()         tune on the first part of the data, report the chosen
                parameters on the rest. One split, one out-of-sample period.

walk_forward()  repeat that on a rolling window: tune on years 1-3, trade
                year 4; tune on years 2-4, trade year 5; and so on. The
                out-of-sample pieces are joined into one equity curve. Every
                day in it was traded with parameters chosen *before* that day,
                which is how the strategy would really have been run.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import pandas as pd

from .engine import Costs, run
from .metrics import sharpe_ci, summarize
from .strategies import BuyAndHold, make


def grid(spec: dict[str, list]) -> list[dict]:
    keys = list(spec)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*(spec[k] for k in keys))]


def tune(
    train: pd.DataFrame,
    strategy_name: str,
    param_grid: dict[str, list],
    metric: str = "sharpe",
    costs: Costs | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Run every valid combination on `train`; return (best params, table sorted best-first)."""
    rows = []
    for params in grid(param_grid):
        try:
            strat = make(strategy_name, **params)
        except ValueError:
            continue  # e.g. fast >= slow; skip invalid combos
        m = run(train, strat, costs=costs).metrics
        rows.append({**params, **{k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "round_trips")}})
    if not rows:
        raise ValueError("no valid parameter combinations")
    table = pd.DataFrame(rows).sort_values(metric, ascending=False, kind="stable").reset_index(drop=True)
    best = {k: table.iloc[0][k] for k in param_grid}
    best = {k: (int(v) if float(v).is_integer() else float(v)) for k, v in best.items()}
    return best, table


def trade_segment(prices: pd.DataFrame, start: int, end: int, strategy_name: str, params: dict, costs: Costs | None):
    """Trade bars [start, end) with fixed params. Earlier bars are fed in as warm-up
    so indicators are ready on the first day, but only [start, end) is counted.
    Returns (daily returns, exposure, fills, round_trips) for the segment."""
    strat = make(strategy_name, **params)
    warm = max(strat.warmup, 1)
    window = prices.iloc[max(start - warm, 0) : end]
    res = run(window, strat, costs=costs)
    first_day = prices.index[start]
    # Returns from the last warm-up close onwards, so day one's return counts too.
    returns = res.equity.pct_change().loc[first_day:]
    fills = res.fills.loc[first_day:] if len(res.fills) else res.fills
    trips = res.round_trips[res.round_trips["entry"] >= first_day] if len(res.round_trips) else res.round_trips
    return returns, res.exposure.loc[first_day:], fills, trips


def _metrics_from_returns(returns: pd.Series, exposure, fills, trips, risk_free: float, prev_date) -> dict:
    """Metrics for a stitched-together return series. `prev_date` is the trading day
    before the first return; the curve starts there so day one's return counts."""
    start_value = 1_000_000.0
    equity = start_value * (1 + returns).cumprod()
    equity = pd.concat([pd.Series([start_value], index=[prev_date]), equity])
    exposure = pd.concat([pd.Series([0.0], index=[prev_date]), exposure])
    m = summarize(equity, exposure, fills, trips, start_value, risk_free=risk_free)
    m["start"] = str(returns.index[0].date())  # report the first traded day, not the anchor
    return m


@dataclass
class SweepReport:
    table: pd.DataFrame  # one row per parameter combo, in-sample stats
    best_params: dict
    in_sample: dict
    out_of_sample: dict
    benchmark_out_of_sample: dict
    split_date: str

    def summary(self) -> str:
        n = len(self.table)
        is_s, oos_s = self.in_sample["sharpe"], self.out_of_sample["sharpe"]
        bh = self.benchmark_out_of_sample["sharpe"]
        lo, hi = self.out_of_sample.get("sharpe_ci95", (float("nan"), float("nan")))
        lines = [
            f"Tried {n} parameter combinations on data before {self.split_date}.",
            f"Best in-sample: {self.best_params}  Sharpe {is_s:.2f}",
            f"Same parameters out-of-sample:  Sharpe {oos_s:.2f} (95% CI {lo:.2f} to {hi:.2f})  "
            f"(CAGR {self.out_of_sample['cagr']:.2%}, max DD {self.out_of_sample['max_drawdown']:.2%})",
            f"Buy & hold out-of-sample:       Sharpe {bh:.2f}  (CAGR {self.benchmark_out_of_sample['cagr']:.2%})",
        ]
        if oos_s < is_s * 0.5:
            lines.append(
                "Out-of-sample Sharpe is less than half of in-sample: the in-sample result was probably luck/overfitting."
            )
        if oos_s < bh:
            lines.append("The tuned strategy did worse than simply holding. That's the usual outcome; not a bug.")
        return "\n".join(lines)


def sweep(
    prices: pd.DataFrame,
    strategy_name: str,
    param_grid: dict[str, list],
    split: float = 0.7,
    metric: str = "sharpe",
    costs: Costs | None = None,
    risk_free: float = 0.0,
) -> SweepReport:
    if not 0.2 <= split <= 0.9:
        raise ValueError("split should be between 0.2 and 0.9")
    cut = int(len(prices) * split)
    best, table = tune(prices.iloc[:cut], strategy_name, param_grid, metric, costs)
    rets, expo, fills, trips = trade_segment(prices, cut, len(prices), strategy_name, best, costs)
    oos = _metrics_from_returns(rets, expo, fills, trips, risk_free, prices.index[cut - 1])
    oos["sharpe_ci95"] = sharpe_ci(rets, risk_free=risk_free)
    bench = run(prices.iloc[cut - 1 :], BuyAndHold(), costs=costs, risk_free=risk_free).metrics
    return SweepReport(
        table=table,
        best_params=best,
        in_sample={k: table.iloc[0][k] for k in ("sharpe", "cagr", "max_drawdown")},
        out_of_sample=oos,
        benchmark_out_of_sample=bench,
        split_date=str(prices.index[cut].date()),
    )


@dataclass
class WalkForwardReport:
    windows: pd.DataFrame  # one row per window: dates, chosen params, in/out-of-sample Sharpe
    out_of_sample: dict  # metrics of the joined out-of-sample equity curve
    benchmark: dict  # buy & hold over exactly the same days
    returns: pd.Series  # joined out-of-sample daily returns

    def summary(self) -> str:
        m, b = self.out_of_sample, self.benchmark
        lo, hi = m["sharpe_ci95"]
        changed = int((self.windows["params"] != self.windows["params"].shift()).sum()) - 1
        is_mean = self.windows["in_sample_sharpe"].mean()
        lines = [
            f"{len(self.windows)} walk-forward windows, out-of-sample {m['start']} to {m['end']}.",
            f"Parameters changed {changed} time(s) between windows.",
            f"Average in-sample Sharpe of the chosen parameters: {is_mean:.2f}",
            f"Joined out-of-sample:  Sharpe {m['sharpe']:.2f} (95% CI {lo:.2f} to {hi:.2f}), "
            f"CAGR {m['cagr']:.2%}, max DD {m['max_drawdown']:.2%}",
            f"Buy & hold, same days: Sharpe {b['sharpe']:.2f} (95% CI {b['sharpe_ci95'][0]:.2f} to {b['sharpe_ci95'][1]:.2f}), "
            f"CAGR {b['cagr']:.2%}, max DD {b['max_drawdown']:.2%}",
        ]
        if lo <= 0 <= hi:
            lines.append(
                "The confidence interval includes 0: this data can't tell the strategy apart from no edge at all."
            )
        if m["sharpe"] < is_mean * 0.5:
            lines.append(
                "Out-of-sample Sharpe is well below in-sample: most of the in-sample performance was fitting noise."
            )
        return "\n".join(lines)


def walk_forward(
    prices: pd.DataFrame,
    strategy_name: str,
    param_grid: dict[str, list],
    train_bars: int = 504,
    test_bars: int = 126,
    metric: str = "sharpe",
    costs: Costs | None = None,
    risk_free: float = 0.0,
) -> WalkForwardReport:
    """Rolling tune-then-trade. Defaults: tune on 2 years (504 bars), trade the next 6 months (126 bars)."""
    if train_bars < 60 or test_bars < 20:
        raise ValueError("use at least 60 training bars and 20 test bars")
    if len(prices) < train_bars + test_bars:
        raise ValueError(f"need at least {train_bars + test_bars} bars, have {len(prices)}")

    rows, all_rets, all_expo, all_fills, all_trips = [], [], [], [], []
    start = train_bars
    while start < len(prices):
        end = min(start + test_bars, len(prices))
        if end - start < test_bars // 2:  # don't judge a strategy on a tiny last stub
            break
        train = prices.iloc[start - train_bars : start]
        best, table = tune(train, strategy_name, param_grid, metric, costs)
        rets, expo, fills, trips = trade_segment(prices, start, end, strategy_name, best, costs)
        rows.append(
            {
                "train_start": str(train.index[0].date()),
                "test_start": str(prices.index[start].date()),
                "test_end": str(prices.index[end - 1].date()),
                "params": ", ".join(f"{k}={v}" for k, v in best.items()),
                "in_sample_sharpe": float(table.iloc[0]["sharpe"]),
                "out_of_sample_return": float((1 + rets).prod() - 1),
            }
        )
        all_rets.append(rets)
        all_expo.append(expo)
        if len(fills):
            all_fills.append(fills)
        if len(trips):
            all_trips.append(trips)
        start = end

    returns = pd.concat(all_rets)
    fills = pd.concat(all_fills) if all_fills else pd.DataFrame(columns=["units", "price", "cost"])
    trips = pd.concat(all_trips, ignore_index=True) if all_trips else pd.DataFrame(columns=["pnl"])
    first = prices.index.get_loc(returns.index[0])
    oos = _metrics_from_returns(returns, pd.concat(all_expo), fills, trips, risk_free, prices.index[first - 1])
    oos["sharpe_ci95"] = sharpe_ci(returns, risk_free=risk_free)

    bh = run(prices.iloc[first - 1 :], BuyAndHold(), costs=costs, risk_free=risk_free)
    bench = dict(bh.metrics)
    bench["sharpe_ci95"] = sharpe_ci(bh.equity.pct_change().dropna(), risk_free=risk_free)
    return WalkForwardReport(pd.DataFrame(rows), oos, bench, returns)
