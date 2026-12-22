"""Trading strategies.

A strategy is called once per bar with the history *up to and including* that
bar and returns a target exposure: 1.0 = fully long, 0.0 = flat, -1.0 = fully
short. The engine guarantees the strategy never sees later bars, and fills the
resulting order at the NEXT bar's open, the earliest moment a real trader
could act on a signal computed from today's close.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Strategy(ABC):
    name = "base"
    #: number of bars needed before the first signal is meaningful
    warmup = 0

    @abstractmethod
    def target(self, history: pd.DataFrame) -> float:
        """Return target exposure in [-1, 1] given bars up to now."""

    def reset(self) -> None:
        """Clear any state from a previous run. Stateless strategies don't need to override this."""
        if hasattr(self, "_in_position"):
            self._in_position = False

    def params(self) -> dict:
        return {k: v for k, v in vars(self).items() if not k.startswith("_") and k != "warmup"}

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.params().items())
        return f"{type(self).__name__}({args})"


class BuyAndHold(Strategy):
    name = "hold"

    def target(self, history):
        return 1.0


class SmaCross(Strategy):
    """Long when the fast moving average is above the slow one, else flat."""

    name = "sma"

    def __init__(self, fast: int = 20, slow: int = 50):
        if not 0 < fast < slow:
            raise ValueError("need 0 < fast < slow")
        self.fast, self.slow = fast, slow
        self.warmup = slow

    def target(self, history):
        close = history["close"].to_numpy()
        if len(close) < self.slow:
            return 0.0
        return 1.0 if close[-self.fast :].mean() > close[-self.slow :].mean() else 0.0


def rsi(close: np.ndarray, period: int) -> float:
    """Wilder's Relative Strength Index of the last bar, 0-100."""
    delta = np.diff(close)
    gains, losses = np.clip(delta, 0, None), np.clip(-delta, 0, None)
    avg_gain, avg_loss = gains[:period].mean(), losses[:period].mean()
    for gain, loss in zip(gains[period:], losses[period:], strict=True):  # Wilder smoothing
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
    if avg_loss == 0:
        return 100.0
    return 100 - 100 / (1 + avg_gain / avg_loss)


class RsiReversion(Strategy):
    """Buy when RSI is oversold, sell when it recovers above the exit level."""

    name = "rsi"

    def __init__(self, period: int = 14, buy_below: float = 30, exit_above: float = 55, lookback: int = 100):
        if not 0 < buy_below < exit_above < 100:
            raise ValueError("need 0 < buy_below < exit_above < 100")
        self.period, self.buy_below, self.exit_above, self.lookback = period, buy_below, exit_above, lookback
        self.warmup = period + 1
        self._in_position = False

    def target(self, history):
        close = history["close"].to_numpy()[-self.lookback :]
        if len(close) <= self.period:
            return 0.0
        value = rsi(close, self.period)
        if not self._in_position and value < self.buy_below:
            self._in_position = True
        elif self._in_position and value > self.exit_above:
            self._in_position = False
        return 1.0 if self._in_position else 0.0


class DonchianBreakout(Strategy):
    """Trend following: go long on a new N-day high, exit on a new M-day low."""

    name = "donchian"

    def __init__(self, entry: int = 55, exit: int = 20):
        self.entry, self.exit = entry, exit
        self.warmup = max(entry, exit) + 1
        self._in_position = False

    def target(self, history):
        if len(history) <= self.warmup:
            return 0.0
        close = history["close"].iloc[-1]
        # Channels use bars BEFORE today, otherwise today's close can never exceed them.
        prior = history.iloc[:-1]
        if not self._in_position and close > prior["high"].iloc[-self.entry :].max():
            self._in_position = True
        elif self._in_position and close < prior["low"].iloc[-self.exit :].min():
            self._in_position = False
        return 1.0 if self._in_position else 0.0


REGISTRY = {cls.name: cls for cls in (BuyAndHold, SmaCross, RsiReversion, DonchianBreakout)}


def make(name: str, **params) -> Strategy:
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; choose from {', '.join(REGISTRY)}") from None
    return cls(**params)
