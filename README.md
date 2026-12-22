# backtest-lab

**An event-driven backtesting engine designed to make common backtest errors visible.**

`backtest-lab` focuses on research integrity: strategies only see data available at the decision point, orders execute on the next bar's open, trading costs are modelled explicitly, and parameter selection is evaluated on unseen data.

![Synthetic strategy comparison](docs/compare_synthetic.png)

## Why this project exists

A strategy can look profitable because of look-ahead bias, omitted transaction costs, parameter overfitting, or a lucky sample. This project makes those failure modes part of the workflow rather than an afterthought.

## Engineering highlights

- **Event-driven execution:** a transparent bar loop separates signal generation, order execution and end-of-bar valuation.
- **No look-ahead:** strategy code receives history only through the current bar; orders are filled at the next bar's open.
- **Trading frictions:** configurable commission and slippage are included in portfolio results.
- **Out-of-sample research:** parameter sweeps and rolling walk-forward evaluation keep tuning periods separate from scoring periods.
- **Uncertainty reporting:** Sharpe ratios include 95% circular block-bootstrap confidence intervals.
- **Input validation:** malformed OHLCV data is rejected instead of silently repaired.
- **Reproducible examples:** synthetic data is generated with a fixed seed; it is a sanity-check dataset, not evidence of a real trading edge.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/tanishqtule/backtest-lab.git
cd backtest-lab
python -m pip install -e ".[plot]"
backtest-lab compare --synthetic --chart compare.png
```

Run a strategy against a CSV with `Date, Open, High, Low, Close` columns:

```bash
backtest-lab run --csv data/RELIANCE.NS.csv --strategy sma \
  -p fast=20 -p slow=100 --chart reliance.png
```

Run a rolling walk-forward evaluation:

```bash
backtest-lab walkforward --synthetic --strategy sma \
  -g fast=5,10,20,50 -g slow=50,100,200
```

## Included strategies

| Strategy | Description |
|---|---|
| `hold` | Buy and hold benchmark |
| `sma` | Fast/slow moving-average crossover |
| `rsi` | RSI mean-reversion rule |
| `donchian` | Channel breakout and exit |

Strategies implement a small `Strategy` interface, making it possible to add new rules without changing the execution engine.

## Reported metrics

CAGR, annualised volatility, Sharpe and Sortino ratios, maximum and longest drawdown, time in market, round trips, win rate, total costs and annual turnover. Metrics use 252 trading days per year; the risk-free rate is configurable.

## Architecture

| Module | Responsibility |
|---|---|
| `data.py` | CSV loading, validation and synthetic data |
| `strategies.py` | Strategy interface and included strategies |
| `engine.py` | Event loop, fills and portfolio valuation |
| `metrics.py` | Return, risk and drawdown statistics |
| `research.py` | Parameter sweep and walk-forward evaluation |
| `plot.py` | Equity and drawdown charts |
| `cli.py` | Command-line interface |

## Tests and development

```bash
python -m pip install -e ".[dev]"
pytest
```

Tests cover the execution engine, data validation, metrics and walk-forward behaviour. The CI workflow also runs the configured lint, typing and coverage checks.

## Limitations and responsible use

This is a research and educational tool, not investment advice or an automated trading system. Backtests are sensitive to data quality, market regime, execution assumptions and survivorship bias. Synthetic results are illustrative only. No strategy or metric guarantees future performance. Historical exchange data is not bundled; confirm the data vendor's terms before using or redistributing it.

## Learning notes

See [`docs/LEARNING.md`](docs/LEARNING.md) for a guided route through the engine and its statistical assumptions.

## License

MIT. See [`LICENSE`](LICENSE).
