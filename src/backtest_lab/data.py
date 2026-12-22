"""Price data: loading, validation, and a synthetic generator for tests and demos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["open", "high", "low", "close"]


class DataError(ValueError):
    pass


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check that a price table is safe to backtest on. Returns a cleaned copy.

    Problems that silently ruin a backtest (unsorted dates, duplicates,
    high < low, zero prices) are raised as errors instead of being guessed at.
    """
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataError(f"missing columns: {', '.join(missing)}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataError("index must be dates")
    if df.index.has_duplicates:
        dupes = df.index[df.index.duplicated()].unique()[:3]
        raise DataError(f"duplicate dates, e.g. {', '.join(str(d.date()) for d in dupes)}")
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()

    df = df[REQUIRED + [c for c in ("volume",) if c in df.columns]].astype(float)
    if df[REQUIRED].isna().any().any():
        n = int(df[REQUIRED].isna().any(axis=1).sum())
        raise DataError(f"{n} row(s) have missing prices; fill or drop them before backtesting")
    if (df[REQUIRED] <= 0).any().any():
        raise DataError("prices must be positive")
    bad = (df["high"] < df[["open", "close", "low"]].max(axis=1)) | (
        df["low"] > df[["open", "close", "high"]].min(axis=1)
    )
    if bad.any():
        raise DataError(
            f"{int(bad.sum())} row(s) where high/low do not contain open/close, first on {df.index[bad][0].date()}"
        )
    return df


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with a Date column and Open/High/Low/Close[/Volume] columns.

    Works with files exported from NSE, Yahoo Finance and most brokers, as long
    as the header names match (case-insensitive). 'Adj Close' is ignored on purpose:
    mixing adjusted closes with unadjusted opens creates fake returns.
    """
    raw = pd.read_csv(path)
    date_col = next((c for c in raw.columns if c.strip().lower() in {"date", "datetime", "timestamp"}), None)
    if date_col is None:
        raise DataError(f"{path}: no Date column")
    raw[date_col] = pd.to_datetime(raw[date_col], dayfirst=False)
    raw = raw.set_index(date_col)
    raw.index.name = "date"
    return validate(raw)


def synthetic_prices(
    n_days: int = 1500,
    start_price: float = 1000.0,
    annual_drift: float = 0.10,
    annual_vol: float = 0.22,
    seed: int = 11,
    start: str = "2020-01-01",
) -> pd.DataFrame:
    """Geometric Brownian motion with realistic-looking OHLC bars.

    This is NOT real market data. It exists so the tests and examples run
    offline and give the same numbers on every machine.
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    log_ret = (annual_drift - 0.5 * annual_vol**2) * dt + annual_vol * np.sqrt(dt) * rng.standard_normal(n_days)
    close = start_price * np.exp(np.cumsum(log_ret))
    prev_close = np.concatenate([[start_price], close[:-1]])
    # Overnight gap, then intraday range around open/close.
    open_ = prev_close * np.exp(0.25 * annual_vol * np.sqrt(dt) * rng.standard_normal(n_days))
    span = np.abs(rng.standard_normal(n_days)) * annual_vol * np.sqrt(dt) * 0.5
    high = np.maximum(open_, close) * (1 + span)
    low = np.minimum(open_, close) * (1 - span)
    volume = rng.integers(50_000, 500_000, n_days).astype(float)
    idx = pd.bdate_range(start, periods=n_days, name="date")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
