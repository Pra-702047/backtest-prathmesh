"""Tests. The hand-built series below is small enough to verify on paper."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_loader import DataError, load_prices  # noqa: E402
from main import main, validate_params  # noqa: E402
from metrics import trade_metrics, build_report  # noqa: E402
from strategy import buy_and_hold, compute_signals, simulate  # noqa: E402

CAPITAL, FEE = 10_000.0, 0.001


def make_prices(closes, opens=None, symbol="TEST"):
    """Business-day price table. Open defaults to close unless overridden."""
    dates = pd.bdate_range("2024-01-01", periods=len(closes))
    opens = list(opens) if opens is not None else list(closes)
    return pd.DataFrame({
        "symbol": symbol, "date": dates, "open": opens,
        "high": [max(o, c) + 1 for o, c in zip(opens, closes)],
        "low": [min(o, c) - 1 for o, c in zip(opens, closes)],
        "close": closes, "volume": 1000,
    })


# Hand-worked example with fast=2, slow=3 (see numbers below).
# closes: idx 0..9 = 10,10,10,9,9,12,13,13,8,8
#   sma2 idx5 = 10.5 > sma3 idx5 = 10, and idx4 sma2 9 <= sma3 9.333 -> BUY signal on idx 5
#   sma2 idx8 = 10.5 < sma3 idx8 = 11.333, idx7 13 >= 12.667        -> SELL signal on idx 8
# Executions: buy at idx6 open 12.4, sell at idx9 open 9.0.
CLOSES = [10, 10, 10, 9, 9, 12, 13, 13, 8, 8]
OPENS = [10, 10, 10, 9, 9, 12, 12.4, 13, 8, 9.0]


@pytest.fixture
def worked():
    df = make_prices(CLOSES, OPENS)
    sig = compute_signals(df, 2, 3)
    trades, equity = simulate(sig, CAPITAL, FEE)
    return sig, trades, equity


def test_signals_on_expected_days(worked):
    sig, _, _ = worked
    assert list(sig.index[sig.signal == 1]) == [5]
    # idx3 is also a SELL (fast drops below slow from an exact tie at idx2) but we are flat, so it is ignored
    assert list(sig.index[sig.signal == -1]) == [3, 8]


def test_hand_computed_trade(worked):
    _, trades, equity = worked
    t = trades.iloc[0]
    # shares = floor(10000 / (12.4 * 1.001)) = floor(805.66) = 805
    assert t.shares == 805
    # buy cost = 805*12.4 = 9982, fee 9.982 -> total 9991.982
    # sell proceeds = 805*9 = 7245, fee 7.245 -> 7237.755
    assert t.pnl == pytest.approx(7237.755 - 9991.982)  # -2754.227
    assert t.return_pct == pytest.approx(-2754.227 / 9991.982 * 100)
    # cash after both trades = 10000 - 9991.982 + 7237.755
    assert equity.iloc[-1].cash == pytest.approx(7245.773)


def test_no_lookahead_executes_next_open(worked):
    _, trades, _ = worked
    t = trades.iloc[0]
    assert t.entry_price == 12.4   # next day's open, not signal-day close (12)
    assert t.entry_date == "2024-01-09"  # idx 6, day AFTER the idx-5 signal
    assert t.exit_price == 9.0     # idx 9 open, not idx 8 close (8)


def test_invariants(worked):
    _, trades, equity = worked
    assert (equity.equity - (equity.cash + equity.shares * equity.close)).abs().max() < 1e-9
    closed = trades[~trades.is_open]
    assert equity.iloc[-1].shares == 0
    assert closed.pnl.sum() == pytest.approx(equity.iloc[-1].equity - CAPITAL)


def test_fast_already_above_slow_at_start_does_not_buy():
    df = make_prices(list(range(1, 21)))  # steadily rising: fast above slow from the start
    sig = compute_signals(df, 2, 3)
    assert (sig.signal == 0).all()
    trades, equity = simulate(sig, CAPITAL, FEE)
    assert trades.empty and (equity.equity == CAPITAL).all()


def test_signal_on_last_day_is_ignored():
    df = make_prices(CLOSES[:6], OPENS[:6])  # BUY signal lands on the final row
    sig = compute_signals(df, 2, 3)
    assert sig.signal.iloc[-1] == 1
    trades, equity = simulate(sig, CAPITAL, FEE)
    assert trades.empty and equity.iloc[-1].shares == 0


def test_no_trades_flat_prices():
    sig = compute_signals(make_prices([5.0] * 12), 2, 3)
    trades, equity = simulate(sig, CAPITAL, FEE)
    assert trades.empty
    stats = trade_metrics(trades)
    assert stats["completed_trades"] == 0 and stats["win_rate_pct"] is None


def test_open_position_labelled_and_excluded_from_stats():
    df = make_prices(CLOSES[:9], OPENS[:9])  # buy on idx6, sell signal idx8 not yet executed
    trades, equity = simulate(compute_signals(df, 2, 3), CAPITAL, FEE)
    assert len(trades) == 1 and bool(trades.iloc[0].is_open)
    assert trades.iloc[0].exit_date.startswith("OPEN")
    assert equity.iloc[-1].shares == 805  # still held, marked to market
    stats = trade_metrics(trades)
    assert stats["completed_trades"] == 0 and stats["open_position_at_end"] is True
    assert stats["profit_factor"] is None


def test_zero_loss_profit_factor_is_none_and_json_safe():
    trades = pd.DataFrame({"symbol": ["A", "A"], "pnl": [100.0, 50.0],
                           "return_pct": [1.0, 0.5], "is_open": [False, False]})
    assert trade_metrics(trades)["profit_factor"] is None
    json.dumps(trade_metrics(trades), allow_nan=False)


def test_buy_and_hold_uses_same_entry_rule():
    df = make_prices([10, 11, 12], [10, 11, 12])
    curve = buy_and_hold(df, 1000.0, 0.001)
    shares = 99  # floor(1000 / (10 * 1.001)) = 99
    assert curve.iloc[-1] == pytest.approx(1000 - shares * 10 * 1.001 + shares * 12)


def test_report_has_no_nan_for_flat_prices():
    df = make_prices([5.0] * 12)
    trades, equity = simulate(compute_signals(df, 2, 3), CAPITAL, FEE)
    curve = equity.set_index("date")["equity"]
    report = build_report({"TEST": curve}, {"TEST": buy_and_hold(df, CAPITAL, FEE)}, trades, CAPITAL)
    json.dumps(report, allow_nan=False)
    assert report["TEST"]["strategy"]["sharpe"] is None  # zero volatility -> undefined


# ---------- data loader ----------
def write_csv(tmp_path, rows):
    path = tmp_path / "p.csv"
    path.write_text("symbol,date,open,high,low,close,volume\n" + "\n".join(rows) + "\n")
    return path


def test_loader_cleaning_rules(tmp_path):
    rows = [
        " aapl ,2023-01-03,10,11,9,10.5,1000",
        "AAPL,2023-01-03,10,11,9,10.5,1000",          # exact duplicate
        "AAPL,01/04/2023,10,11,9,10.5,\"1,200\"",     # US date, comma volume
        "AAPL,05-01-2023,10,11,9,10.5,",              # day-first date, blank volume (kept)
        "AAPL,2023-01-06,10,11,9,,1000",              # missing close
        "AAPL,2023-01-09,10,11,9,-100,1000",          # negative price
        "AAPL,2023-01-10,10,11,9,50,1000",            # close outside high-low
        "AAPL,2023-01-11,10,9,11,10,1000",            # high < low
        "AAPL,2023-01-12,10,11,9,10,-5",              # negative volume
    ]
    df, report = load_prices(write_csv(tmp_path, rows), tmp_path / "dq.json")
    assert list(df.date.dt.strftime("%Y-%m-%d")) == ["2023-01-03", "2023-01-04", "2023-01-05"]
    assert set(df.symbol) == {"AAPL"}
    assert df.volume.iloc[1] == 1200
    r = report["removed_by_rule"]
    assert r["duplicate_symbol_date"] == 1 and r["missing_price"] == 1
    assert r["non_positive_price"] == 1 and r["high_below_low"] == 1
    assert r["open_or_close_outside_high_low"] == 1 and r["negative_volume"] == 1
    assert report["rows_in"] == 9 and report["rows_out"] == 3
    assert (tmp_path / "dq.json").exists()


def test_loader_missing_columns_and_file(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("symbol,date,open\nA,2023-01-01,1\n")
    with pytest.raises(DataError, match="Missing required columns"):
        load_prices(bad)
    with pytest.raises(DataError, match="not found"):
        load_prices(tmp_path / "nope.csv")


# ---------- CLI ----------
@pytest.mark.parametrize("fast,slow,capital,fee", [
    (50, 20, 1000, 0.001), (20, 20, 1000, 0.001), (0, 50, 1000, 0.001),
    (20, 50, 0, 0.001), (20, 50, 1000, -0.1), (20, 50, 1000, 1.0),
])
def test_invalid_params_rejected(tmp_path, fast, slow, capital, fee):
    csv = write_csv(tmp_path, ["A,2023-01-03,1,2,1,1,1"])
    with pytest.raises(ValueError):
        validate_params(str(csv), fast, slow, capital, fee)


def test_cli_friendly_error_no_traceback(tmp_path, capsys):
    code = main(["--input", str(tmp_path / "missing.csv"), "--output", str(tmp_path / "o")])
    assert code == 2
    assert capsys.readouterr().err.startswith("Error:")


def test_end_to_end_is_deterministic(tmp_path):
    prices = ROOT / "prices.csv"
    if not prices.exists():
        pytest.skip("prices.csv not present")
    for name in ("a", "b"):
        assert main(["--input", str(prices), "--output", str(tmp_path / name)]) == 0
    for fname in ("trades.csv", "equity_curve.csv", "report.json", "data_quality_report.json"):
        assert (tmp_path / "a" / fname).read_bytes() == (tmp_path / "b" / fname).read_bytes()
    trades = pd.read_csv(tmp_path / "a" / "trades.csv")
    assert list(trades.columns) == ["symbol", "entry_date", "entry_price", "exit_date",
                                    "exit_price", "shares", "pnl", "return_pct"]
