"""SMA crossover signals and a day-by-day execution simulator.

Signals (what the rule says) are kept separate from simulation (what
the account does), so each can be tested on its own.
"""
from __future__ import annotations

import math

import pandas as pd

TRADE_COLUMNS = [
    "symbol", "entry_date", "entry_price", "exit_date",
    "exit_price", "shares", "pnl", "return_pct",
]
DATE_TEXT = "%Y-%m-%d"


def compute_signals(df: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    """Add sma_fast, sma_slow and signal (+1 buy, -1 sell, 0 none) per symbol.

    A buy is a true cross up: fast was <= slow yesterday and is > slow today.
    A sell is a true cross down. While either SMA is NaN (warm-up) the
    comparison is False, so no signal can fire; if fast is already above
    slow when data first becomes valid, nothing fires until a real cross.
    """
    out = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    by_symbol = out.groupby("symbol")["close"]
    out["sma_fast"] = by_symbol.transform(lambda s: s.rolling(fast).mean())
    out["sma_slow"] = by_symbol.transform(lambda s: s.rolling(slow).mean())

    prev_fast = out.groupby("symbol")["sma_fast"].shift(1)
    prev_slow = out.groupby("symbol")["sma_slow"].shift(1)
    cross_up = (prev_fast <= prev_slow) & (out["sma_fast"] > out["sma_slow"])
    cross_down = (prev_fast >= prev_slow) & (out["sma_fast"] < out["sma_slow"])

    out["signal"] = 0
    out.loc[cross_up, "signal"] = 1
    out.loc[cross_down, "signal"] = -1
    return out


def _simulate_symbol(
    group: pd.DataFrame, capital: float, fee: float
) -> tuple[list[dict], list[dict]]:
    """Run one stock as its own portfolio. Returns (trades, equity rows)."""
    cash = capital
    shares = 0
    entry_date = ""
    entry_price = 0.0
    entry_cost = 0.0  # cash paid for the shares, including the buy fee
    pending = 0       # signal from the previous day's close
    trades: list[dict] = []
    equity_rows: list[dict] = []
    symbol = group["symbol"].iloc[0]

    for row in group.itertuples(index=False):
        # 1) Execute yesterday's signal at TODAY's open (no look-ahead).
        if pending == 1 and shares == 0:
            n = math.floor(cash / (row.open * (1 + fee)))
            if n > 0:
                notional = n * row.open
                entry_cost = notional + notional * fee
                cash -= entry_cost
                shares = n
                entry_date = row.date.strftime(DATE_TEXT)
                entry_price = row.open
        elif pending == -1 and shares > 0:
            notional = shares * row.open
            proceeds = notional - notional * fee
            cash += proceeds
            pnl = proceeds - entry_cost
            trades.append({
                "symbol": symbol, "entry_date": entry_date, "entry_price": entry_price,
                "exit_date": row.date.strftime(DATE_TEXT), "exit_price": row.open,
                "shares": shares, "pnl": pnl, "return_pct": pnl / entry_cost * 100,
                "is_open": False,
            })
            shares = 0

        # 2) Remember today's signal; it executes on the next row.
        pending = int(row.signal)

        # 3) Mark the account to today's close.
        equity_rows.append({
            "symbol": symbol, "date": row.date, "cash": cash, "shares": shares,
            "close": row.close, "equity": cash + shares * row.close,
        })

    # A position still open on the last day is marked to market, not sold.
    if shares > 0:
        last = group.iloc[-1]
        pnl = shares * last["close"] - entry_cost
        trades.append({
            "symbol": symbol, "entry_date": entry_date, "entry_price": entry_price,
            "exit_date": f"OPEN (marked {last['date'].strftime(DATE_TEXT)})",
            "exit_price": last["close"], "shares": shares,
            "pnl": pnl, "return_pct": pnl / entry_cost * 100, "is_open": True,
        })
    return trades, equity_rows


def simulate(
    df_signals: pd.DataFrame, capital: float, fee: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate every symbol independently. Returns (trades, equity)."""
    all_trades: list[dict] = []
    all_equity: list[dict] = []
    for _, group in df_signals.groupby("symbol", sort=True):
        trades, equity_rows = _simulate_symbol(group, capital, fee)
        all_trades += trades
        all_equity += equity_rows
    trades_df = pd.DataFrame(all_trades, columns=TRADE_COLUMNS + ["is_open"])
    equity_df = pd.DataFrame(
        all_equity, columns=["symbol", "date", "cash", "shares", "close", "equity"]
    )
    return trades_df, equity_df


def buy_and_hold(group: pd.DataFrame, capital: float, fee: float) -> pd.Series:
    """Benchmark equity: buy at the first open (same all-in/whole-share/fee rule), never sell."""
    first_open = group["open"].iloc[0]
    shares = math.floor(capital / (first_open * (1 + fee)))
    cash = capital - shares * first_open * (1 + fee)
    return pd.Series(cash + shares * group["close"].to_numpy(), index=group["date"].to_numpy())
