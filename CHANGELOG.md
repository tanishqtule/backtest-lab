# Changelog

## 0.2.0 (2026-11-03)
- `walkforward`: rolling tune-then-trade with a joined out-of-sample equity curve.
- 95% confidence interval for every Sharpe ratio (circular block bootstrap), checked against Lo (2002).
- `--risk-free` for Sharpe/Sortino (e.g. 0.065 for Indian T-bills).
- `sweep` now counts the first out-of-sample day's return and reports a Sharpe CI.
- Lint (ruff), type checks (mypy) and a 90% coverage floor in CI.

## 0.1.0 (2026-11-02)
- First version: event-driven engine with next-open fills, 4 strategies, metrics, single-split sweep, charts.
