"""Performance statistics. All annualisation assumes 252 trading days."""

from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = 252


def daily_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def cagr(equity: pd.Series) -> float:
    years = (len(equity) - 1) / DAYS
    if years <= 0 or equity.iloc[0] <= 0:
        return 0.0
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1


def sharpe(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio. risk_free is an annual rate, e.g. 0.065 for 6.5%."""
    excess = returns - risk_free / DAYS
    sd = excess.std(ddof=1)
    # Rounding noise can make the std of identical numbers 1e-18 instead of 0.
    return float(excess.mean() / sd * np.sqrt(DAYS)) if sd > 1e-12 else 0.0


def sortino(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Like Sharpe, but only downside volatility counts as risk."""
    excess = returns - risk_free / DAYS
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return float(excess.mean() / downside * np.sqrt(DAYS)) if downside > 1e-12 else 0.0


def sharpe_ci(
    returns: pd.Series,
    risk_free: float = 0.0,
    n_boot: int = 2000,
    block: int = 20,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Confidence interval for the annualised Sharpe ratio, by circular block bootstrap.

    Idea: pretend the history we have is one draw from many possible histories.
    Make 2,000 fake histories by cutting the real daily returns into 20-day
    blocks and gluing randomly chosen blocks back together (blocks, not single
    days, so streaks and calm/volatile spells survive). Compute the Sharpe of
    each fake history; the middle 95% of those values is the interval.

    If the interval includes 0, the data can't distinguish the strategy from
    one with no edge. That's the honest answer most of the time.
    """
    r = np.asarray(returns.dropna(), dtype=float) - risk_free / DAYS
    n = len(r)
    if n < 2 * block:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)  # ceiling division
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    # Each row: n_blocks runs of `block` consecutive indices, wrapping round the end.
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n] % n
    samples = r[idx]
    sd = samples.std(axis=1, ddof=1)
    sharpes = np.where(sd > 1e-12, samples.mean(axis=1) / np.where(sd > 1e-12, sd, 1) * np.sqrt(DAYS), 0.0)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(sharpes, [tail, 100 - tail])
    return (float(lo), float(hi))


def drawdown(equity: pd.Series) -> pd.Series:
    """Fall from the running peak at each point, as a negative fraction."""
    return equity / equity.cummax() - 1


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown(equity).min())


def longest_drawdown_days(equity: pd.Series) -> int:
    """Longest stretch, in bars, spent below a previous peak."""
    under = (drawdown(equity) < 0).to_numpy()
    longest = run = 0
    for flag in under:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return longest


def summarize(equity, exposure, fills, round_trips, initial_cash, risk_free: float = 0.0) -> dict:
    rets = daily_returns(equity)
    traded_value = float((fills["units"].abs() * fills["price"]).sum()) if len(fills) else 0.0
    years = max((len(equity) - 1) / DAYS, 1e-9)
    wins = round_trips["pnl"] > 0 if len(round_trips) else pd.Series(dtype=bool)
    return {
        "start": str(equity.index[0].date()),
        "end": str(equity.index[-1].date()),
        "final_equity": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / initial_cash - 1),
        "cagr": float(cagr(equity)),
        "volatility": float(rets.std(ddof=1) * np.sqrt(DAYS)) if len(rets) > 1 else 0.0,
        "sharpe": sharpe(rets, risk_free),
        "sortino": sortino(rets, risk_free),
        "max_drawdown": max_drawdown(equity),
        "longest_drawdown_days": longest_drawdown_days(equity),
        "time_in_market": float((exposure.abs() > 1e-9).mean()),
        "round_trips": len(round_trips),
        "win_rate": float(wins.mean()) if len(wins) else float("nan"),
        "total_costs": float(fills["cost"].sum()) if len(fills) else 0.0,
        "annual_turnover": traded_value / float(equity.mean()) / years,
    }


PERCENT_KEYS = {"total_return", "cagr", "volatility", "max_drawdown", "time_in_market", "win_rate"}


def format_metrics(m: dict) -> str:
    lines = []
    for k, v in m.items():
        if k in PERCENT_KEYS and isinstance(v, float):
            text = "n/a" if np.isnan(v) else f"{v:7.2%}"
        elif isinstance(v, float):
            text = f"{v:,.2f}"
        else:
            text = str(v)
        lines.append(f"  {k.replace('_', ' '):<22} {text}")
    return "\n".join(lines)
