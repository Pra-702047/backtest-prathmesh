"""Performance metrics from equity curves and trade logs."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

RISK_FREE_RATE = 0.04
TRADING_DAYS = 252
DAYS_PER_YEAR = 365.25


def _clean(value: Any, digits: int = 4) -> Any:
    """Make a value JSON-safe: numpy -> python, NaN/inf -> None, round floats."""
    if isinstance(value, (np.floating, float)):
        return None if (math.isnan(value) or math.isinf(value)) else round(float(value), digits)
    if isinstance(value, np.integer):
        return int(value)
    return value


def equity_metrics(equity: pd.Series, capital: float) -> dict[str, Any]:
    """Return, CAGR, Sharpe and max drawdown for one equity curve (index = dates)."""
    final = float(equity.iloc[-1])
    result: dict[str, Any] = {"total_return_pct": (final / capital - 1) * 100}

    days = (equity.index[-1] - equity.index[0]).days
    years = days / DAYS_PER_YEAR
    result["cagr_pct"] = ((final / capital) ** (1 / years) - 1) * 100 if years > 0 and final > 0 else None

    daily_excess = equity.pct_change().dropna() - RISK_FREE_RATE / TRADING_DAYS
    std = daily_excess.std(ddof=1) if len(daily_excess) > 1 else float("nan")
    if math.isnan(std) or std == 0:
        result["sharpe"] = None
    else:
        result["sharpe"] = daily_excess.mean() / std * math.sqrt(TRADING_DAYS)

    drawdown = equity / equity.cummax() - 1
    trough_date = drawdown.idxmin()
    peak_date = equity.loc[:trough_date].idxmax()
    result["max_drawdown_pct"] = drawdown.min() * 100
    if drawdown.min() < 0:
        result["drawdown_peak_date"] = pd.Timestamp(peak_date).strftime("%Y-%m-%d")
        result["drawdown_trough_date"] = pd.Timestamp(trough_date).strftime("%Y-%m-%d")
    else:
        result["drawdown_peak_date"] = result["drawdown_trough_date"] = None
    return result


def trade_metrics(trades: pd.DataFrame) -> dict[str, Any]:
    """Trade statistics on COMPLETED trades only (open positions are excluded)."""
    closed = trades[~trades["is_open"]] if len(trades) else trades
    wins = closed[closed["pnl"] > 0]
    losses = closed[closed["pnl"] < 0]
    gross_loss = abs(losses["pnl"].sum())
    count = len(closed)
    return {
        "completed_trades": count,
        "open_position_at_end": bool(len(trades) and trades["is_open"].any()),
        "win_rate_pct": len(wins) / count * 100 if count else None,
        "avg_win_pct": wins["return_pct"].mean() if len(wins) else None,
        "avg_loss_pct": losses["return_pct"].mean() if len(losses) else None,
        "profit_factor": wins["pnl"].sum() / gross_loss if gross_loss > 0 else None,
    }


def combine_equity(curves: dict[str, pd.Series], capital_each: float) -> pd.Series:
    """Equal-weight portfolio: sum of the stocks' equity curves.

    On a date where one stock has no row (it was cleaned out) its last
    value is carried forward; before its first row it counts as cash.
    """
    table = pd.DataFrame(curves).sort_index()
    table = table.ffill().fillna(capital_each)
    return table.sum(axis=1)


def build_report(
    strategy_equity: dict[str, pd.Series],
    benchmark_equity: dict[str, pd.Series],
    trades: pd.DataFrame,
    capital: float,
) -> dict[str, Any]:
    """Metrics per stock plus the combined equal-weight portfolio."""
    n = len(strategy_equity)
    strategy_equity = {**strategy_equity, "PORTFOLIO": combine_equity(strategy_equity, capital)}
    benchmark_equity = {**benchmark_equity, "PORTFOLIO": combine_equity(benchmark_equity, capital)}

    report: dict[str, Any] = {}
    for name, curve in strategy_equity.items():
        base = capital * n if name == "PORTFOLIO" else capital
        subset = trades if name == "PORTFOLIO" else trades[trades["symbol"] == name]
        report[name] = {
            "strategy": {**equity_metrics(curve, base), **trade_metrics(subset)},
            "buy_and_hold": equity_metrics(benchmark_equity[name], base),
        }
    return {k: _walk(v) for k, v in report.items()}


def _walk(node: Any) -> Any:
    """Apply _clean to every leaf of a nested dict."""
    if isinstance(node, dict):
        return {k: _walk(v) for k, v in node.items()}
    return _clean(node)


def _fmt(value: Any, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def summary_table(report: dict[str, Any]) -> str:
    """Compact fixed-width table for the terminal."""
    header = (f"{'':<10}{'Ret%':>9}{'CAGR%':>8}{'Sharpe':>8}{'MaxDD%':>9}"
              f"{'Trades':>8}{'Win%':>7}{'PF':>7}{'B&H Ret%':>10}")
    lines = [header, "-" * len(header)]
    for name, res in report.items():
        s, b = res["strategy"], res["buy_and_hold"]
        lines.append(
            f"{name:<10}{_fmt(s['total_return_pct']):>9}{_fmt(s['cagr_pct']):>8}"
            f"{_fmt(s['sharpe']):>8}{_fmt(s['max_drawdown_pct']):>9}"
            f"{s['completed_trades']:>8}{_fmt(s['win_rate_pct'], 1):>7}"
            f"{_fmt(s['profit_factor']):>7}{_fmt(b['total_return_pct']):>10}"
        )
    return "\n".join(lines)
