"""Run the full backtest: load -> clean -> signals -> simulate -> metrics -> report."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import pandas as pd

from data_loader import DataError, load_prices
from metrics import build_report, combine_equity, summary_table
from strategy import TRADE_COLUMNS, buy_and_hold, compute_signals, simulate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SMA crossover backtest on daily prices.")
    parser.add_argument("--input", default="prices.csv", help="raw prices CSV")
    parser.add_argument("--output", default="output", help="output folder")
    parser.add_argument("--fast", type=int, default=20, help="fast SMA period (days)")
    parser.add_argument("--slow", type=int, default=50, help="slow SMA period (days)")
    parser.add_argument("--capital", type=float, default=100_000, help="starting cash per stock")
    parser.add_argument("--fee", type=float, default=0.001, help="fee per buy/sell, 0.001 = 0.1%%")
    return parser


def validate_params(input_path: str, fast: int, slow: int, capital: float, fee: float) -> None:
    """Raise ValueError with a plain-English message if any setting is invalid."""
    if not Path(input_path).is_file():
        raise ValueError(f"input file not found: {input_path}")
    if fast <= 0 or slow <= 0:
        raise ValueError("--fast and --slow must be positive whole numbers")
    if fast >= slow:
        raise ValueError(f"--fast ({fast}) must be smaller than --slow ({slow})")
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError("--capital must be greater than 0")
    if not math.isfinite(fee) or not 0 <= fee < 1:
        raise ValueError("--fee must be at least 0 and less than 1 (0.001 means 0.1%)")


def plot_equity(strategy: dict, benchmark: dict, path: Path) -> None:
    """One panel per stock plus the combined portfolio: strategy vs buy and hold."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, name in zip(axes.flat, list(strategy) + ["PORTFOLIO"]):
        ax.plot(strategy[name].index, strategy[name].values, label="SMA strategy")
        ax.plot(benchmark[name].index, benchmark[name].values, label="Buy and hold", alpha=0.7)
        ax.set_title(name)
        ax.set_ylabel("Equity (USD)")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(input_path: str, output_dir: str, fast: int, slow: int, capital: float, fee: float) -> dict:
    """Full pipeline. Returns the report dict."""
    validate_params(input_path, fast, slow, capital, fee)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    prices, _ = load_prices(input_path, out / "data_quality_report.json")
    signals = compute_signals(prices, fast, slow)
    trades, equity = simulate(signals, capital, fee)

    strategy_curves, benchmark_curves = {}, {}
    for symbol, group in signals.groupby("symbol", sort=True):
        strategy_curves[symbol] = equity[equity["symbol"] == symbol].set_index("date")["equity"]
        benchmark_curves[symbol] = buy_and_hold(group, capital, fee)

    report = build_report(strategy_curves, benchmark_curves, trades, capital)
    report = {
        "parameters": {"fast": fast, "slow": slow, "capital_per_stock": capital, "fee": fee},
        "results": report,
    }

    # trades.csv: exactly the spec columns (open positions are labelled in exit_date)
    trades[TRADE_COLUMNS].to_csv(out / "trades.csv", index=False, float_format="%.4f")

    # equity_curve.csv: one row per symbol per day, plus the PORTFOLIO rows
    bench_long = pd.concat(
        [s.rename("buy_hold_equity").rename_axis("date").reset_index().assign(symbol=k)
         for k, s in benchmark_curves.items()]
    )
    curve = equity.merge(bench_long, on=["symbol", "date"], how="left")
    portfolio = pd.DataFrame({
        "equity": combine_equity(strategy_curves, capital),
        "buy_hold_equity": combine_equity(benchmark_curves, capital),
    }).rename_axis("date").reset_index().assign(symbol="PORTFOLIO")
    curve = pd.concat([curve, portfolio], ignore_index=True)
    curve[["date", "symbol", "cash", "shares", "close", "equity", "buy_hold_equity"]].to_csv(
        out / "equity_curve.csv", index=False, float_format="%.4f")

    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    plot_equity(
        {**strategy_curves, "PORTFOLIO": combine_equity(strategy_curves, capital)},
        {**benchmark_curves, "PORTFOLIO": combine_equity(benchmark_curves, capital)},
        out / "equity_curve.png",
    )
    print(f"\nSMA {fast}/{slow} | capital {capital:,.0f} per stock | fee {fee:.2%} per side\n")
    print(summary_table(report["results"]))
    print(f"\nFiles written to: {out}/")
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args.input, args.output, args.fast, args.slow, args.capital, args.fee)
    except ValueError as exc:  # includes DataError
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
