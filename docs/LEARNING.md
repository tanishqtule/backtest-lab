# Learning notes: backtest-lab

Tick a box only when you can explain it out loud without looking.

## Read in this order

1. `data.py`: what OHLC means, why validation raises instead of fixing, what GBM is.
2. `strategies.py`: start with `BuyAndHold`, then `SmaCross`. For `rsi()`, work one example by hand on paper.
3. `engine.py`: the most important file. Trace the loop for 3 bars on paper with `flat_bars([100, 110, 120])`.
4. `metrics.py`: derive Sharpe and max drawdown yourself on a 5-number example.
5. `research.py`: `tune()`, `trade_segment()` (why warm-up bars?), then `walk_forward()`.
6. `metrics.py` → `sharpe_ci()`: the block bootstrap, line by line.
7. `tests/test_engine.py` and `tests/test_walkforward.py`: the look-ahead tests.

## Concepts to be able to explain

- [ ] Look-ahead bias, and why "fill at next open" fixes the most common form of it
- [ ] Survivorship bias (not handled here: why does testing only today's Nifty 50 stocks inflate results?)
- [ ] Basis points; why 16 bp per side matters for a strategy that trades 20 times a year
- [ ] CAGR vs total return
- [ ] Sharpe ratio: formula, the √252, what a Sharpe of 0.5 vs 2 means in practice
- [ ] Max drawdown and why investors care about it more than volatility
- [ ] Overfitting / data snooping; in-sample vs out-of-sample
- [ ] Walk-forward analysis: why it's more honest than one split
- [ ] Bootstrap: resampling to estimate uncertainty; why *block* bootstrap for time series
- [ ] Confidence interval: what "95% CI from −0.99 to 1.09" does and doesn't mean
- [ ] Standard error of the Sharpe ratio, ≈ √((1 + SR²/2)/years), and why short backtests prove little
- [ ] Risk-free rate and excess returns
- [ ] Why no strategy can beat a random walk in expectation
- [ ] Simple moving average, RSI (Wilder smoothing), Donchian channel

## Questions an interviewer could ask

- "Your backtest shows Sharpe 3. What do you check first?"
- "How many years of data would you need to be confident a Sharpe of 0.5 is real?" (use the SE formula)
- "Why is the engine a loop and not vectorised pandas?"
- "How would you add a second stock / a portfolio?"
- "What does `test_changing_the_future_does_not_change_past_decisions` actually prove, and what does it NOT prove?"

## Try this

- [ ] Download 5 years of a Nifty stock as CSV and run `compare` on it
- [ ] Re-run the sweep with `--split 0.5` and see how the conclusion changes
- [ ] Write one strategy of your own

## My notes

_(write here as you go)_
