"""backtest-lab command line.

Examples:
    backtest-lab run --synthetic --strategy sma -p fast=20 -p slow=100
    backtest-lab compare --csv data/RELIANCE.csv --chart out.png
    backtest-lab sweep --synthetic --strategy sma -g fast=5,10,20,50 -g slow=50,100,200
    backtest-lab walkforward --synthetic --strategy sma -g fast=5,10,20,50 -g slow=50,100,200
"""

from __future__ import annotations

import argparse
import json
import sys

from .data import DataError, load_csv, synthetic_prices
from .engine import Costs, run
from .metrics import daily_returns, format_metrics, sharpe_ci
from .research import sweep, walk_forward
from .strategies import REGISTRY, make


def _num(text: str):
    return int(text) if text.lstrip("-").isdigit() else float(text)


def _kv(items: list[str]) -> dict:
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"expected key=value, got {item!r}")
        out[key] = _num(value)
    return out


def _grid(items: list[str]) -> dict:
    out = {}
    for item in items or []:
        key, sep, values = item.partition("=")
        if not sep:
            raise ValueError(f"expected key=v1,v2,..., got {item!r}")
        out[key] = [_num(v) for v in values.split(",")]
    return out


def _load(args):
    if args.csv:
        return load_csv(args.csv)
    return synthetic_prices(seed=args.seed)


def build_parser():
    p = argparse.ArgumentParser(
        prog="backtest-lab", description="Backtest trading strategies without fooling yourself."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        src = sp.add_mutually_exclusive_group(required=True)
        src.add_argument("--csv", help="OHLC CSV file with a Date column")
        src.add_argument("--synthetic", action="store_true", help="use generated (fake) prices")
        sp.add_argument("--seed", type=int, default=11, help="seed for --synthetic")
        sp.add_argument("--commission-bps", type=float, default=Costs.commission_bps)
        sp.add_argument("--slippage-bps", type=float, default=Costs.slippage_bps)
        sp.add_argument(
            "--risk-free",
            type=float,
            default=0.0,
            help="annual risk-free rate for Sharpe/Sortino, e.g. 0.065 for Indian T-bills (default 0)",
        )

    r = sub.add_parser("run", help="backtest one strategy")
    common(r)
    r.add_argument("--strategy", choices=REGISTRY, required=True)
    r.add_argument("-p", "--param", action="append", help="strategy parameter, e.g. -p fast=20")
    r.add_argument("--chart", help="save equity/drawdown PNG here")
    r.add_argument("--json", action="store_true", help="print metrics as JSON")

    c = sub.add_parser("compare", help="run every strategy with default parameters")
    common(c)
    c.add_argument("--chart", help="save equity/drawdown PNG here")

    s = sub.add_parser("sweep", help="tune parameters in-sample, test out-of-sample")
    common(s)
    s.add_argument("--strategy", choices=REGISTRY, required=True)
    s.add_argument("-g", "--grid", action="append", required=True, help="e.g. -g fast=5,10,20")
    s.add_argument("--split", type=float, default=0.7, help="fraction of data used for tuning (default 0.7)")

    w = sub.add_parser("walkforward", help="rolling tune-then-trade; the most honest test here")
    common(w)
    w.add_argument("--strategy", choices=REGISTRY, required=True)
    w.add_argument("-g", "--grid", action="append", required=True, help="e.g. -g fast=5,10,20")
    w.add_argument("--train", type=int, default=504, help="bars to tune on in each window (default 504 = 2 years)")
    w.add_argument("--test", type=int, default=126, help="bars to trade after each tuning (default 126 = 6 months)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        prices = _load(args)
        costs = Costs(args.commission_bps, args.slippage_bps)

        if args.cmd == "run":
            result = run(prices, make(args.strategy, **_kv(args.param)), costs=costs, risk_free=args.risk_free)
            lo, hi = sharpe_ci(daily_returns(result.equity), risk_free=args.risk_free)
            if args.json:
                print(json.dumps({**result.metrics, "sharpe_ci95": [lo, hi]}, indent=2))
            else:
                print(result.strategy)
                print(format_metrics(result.metrics))
                print(f"  {'sharpe 95% CI':<22} {lo:.2f} to {hi:.2f}")
            if args.chart:
                from .plot import save_report_chart

                save_report_chart([result], args.chart)
                print(f"chart saved to {args.chart}")

        elif args.cmd == "compare":
            results = [run(prices, make(name), costs=costs, risk_free=args.risk_free) for name in REGISTRY]
            header = f"{'strategy':<52}{'CAGR':>8}{'Sharpe':>8}{'MaxDD':>9}{'trades':>8}{'in mkt':>8}"
            print(header)
            print("-" * len(header))
            for r in results:
                m = r.metrics
                print(
                    f"{r.strategy:<52.52}{m['cagr']:>8.2%}{m['sharpe']:>8.2f}{m['max_drawdown']:>9.2%}"
                    f"{m['round_trips']:>8}{m['time_in_market']:>8.0%}"
                )
            if args.chart:
                from .plot import save_report_chart

                save_report_chart(results, args.chart)
                print(f"\nchart saved to {args.chart}")

        elif args.cmd == "sweep":
            report = sweep(
                prices, args.strategy, _grid(args.grid), split=args.split, costs=costs, risk_free=args.risk_free
            )
            print(report.table.head(10).to_string(index=False))
            print()
            print(report.summary())
        else:
            wf = walk_forward(
                prices,
                args.strategy,
                _grid(args.grid),
                train_bars=args.train,
                test_bars=args.test,
                costs=costs,
                risk_free=args.risk_free,
            )
            table = wf.windows.copy()
            table["in_sample_sharpe"] = table["in_sample_sharpe"].map(lambda v: f"{v:.2f}")
            table["out_of_sample_return"] = table["out_of_sample_return"].map(lambda v: f"{v:+.1%}")
            print(table.to_string(index=False))
            print()
            print(wf.summary())

    except (DataError, ValueError, FileNotFoundError) as exc:
        print(f"backtest-lab: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
