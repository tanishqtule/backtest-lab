"""Equity curve + drawdown chart. matplotlib is imported lazily so the rest of
the package works without it."""

from __future__ import annotations

from .engine import Result
from .metrics import drawdown


def save_report_chart(results: list[Result], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for r in results:
        growth = r.equity / r.equity.iloc[0]
        ax1.plot(growth.index, growth, label=f"{r.strategy}  (Sharpe {r.metrics['sharpe']:.2f})", linewidth=1.4)
        ax2.plot(r.equity.index, drawdown(r.equity) * 100, linewidth=1)
    ax1.set_ylabel("Growth of 1")
    ax1.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator

    ax1.yaxis.set_major_locator(LogLocator(base=10, subs=(0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)))
    ax1.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(alpha=0.25)
    ax2.set_ylabel("Drawdown %")
    ax2.grid(alpha=0.25)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
