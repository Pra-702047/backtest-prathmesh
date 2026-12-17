"""Load and clean the raw prices CSV.

Every cleaning rule is applied in a fixed order, every removal is counted,
and the counts are written to a data-quality report.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]

# The file mixes three date styles (checked against the data):
#   2023-10-10  -> ISO
#   12/13/2023  -> slash = month first (first field never exceeds 12)
#   26-06-2023  -> dash  = day first   (second field never exceeds 12)
DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y")

# A close-to-close move bigger than this is reported (not dropped).
LARGE_MOVE_THRESHOLD = 0.20


class DataError(ValueError):
    """Raised when the input file cannot be used."""


def parse_date(text: str) -> pd.Timestamp:
    """Parse one date string using the known formats; NaT if none match."""
    cleaned = str(text).strip()
    for fmt in DATE_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(cleaned, fmt))
        except ValueError:
            continue
    return pd.NaT


def _to_number(series: pd.Series) -> pd.Series:
    """Convert text to numbers. Removes thousands commas; blanks become NaN."""
    text = series.str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="coerce")


def _symbol_summary(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Per-symbol row count, date range and largest gap between rows."""
    summary: dict[str, dict[str, Any]] = {}
    for symbol, group in df.groupby("symbol"):
        first, last = group["date"].min(), group["date"].max()
        gaps = group["date"].diff().dt.days.dropna()
        summary[str(symbol)] = {
            "rows": int(len(group)),
            "first_date": first.strftime("%Y-%m-%d"),
            "last_date": last.strftime("%Y-%m-%d"),
            "max_gap_calendar_days": int(gaps.max()) if len(gaps) else 0,
            "weekdays_without_a_row": int(len(pd.bdate_range(first, last)) - len(group)),
        }
    return summary


def load_prices(
    path: str | Path, report_path: str | Path | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read the raw CSV and return (clean DataFrame, data-quality report)."""
    path = Path(path)
    if not path.is_file():
        raise DataError(f"Input file not found: {path}")
    try:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DataError(f"Could not read {path}: {exc}") from exc

    raw.columns = [str(c).strip().lower() for c in raw.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise DataError(f"Missing required columns: {missing}. Found: {list(raw.columns)}")

    df = raw[REQUIRED_COLUMNS].copy()
    rows_in = len(df)

    # --- Normalise types (no rows removed here) ---
    df["symbol"] = df["symbol"].str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"].map(parse_date))
    for column in PRICE_COLUMNS + ["volume"]:
        df[column] = _to_number(df[column])

    # --- Row-removal rules, applied in this order; each row is counted once ---
    rules = [
        ("blank_symbol", lambda d: d["symbol"] == ""),
        ("unparseable_date", lambda d: d["date"].isna()),
        ("missing_price", lambda d: d[PRICE_COLUMNS].isna().any(axis=1)),
        ("non_positive_price", lambda d: (d[PRICE_COLUMNS] <= 0).any(axis=1)),
        ("high_below_low", lambda d: d["high"] < d["low"]),
        (
            "open_or_close_outside_high_low",
            lambda d: (d["open"] > d["high"]) | (d["open"] < d["low"])
            | (d["close"] > d["high"]) | (d["close"] < d["low"]),
        ),
        ("negative_volume", lambda d: d["volume"] < 0),
    ]
    removed: dict[str, int] = {}
    for name, rule in rules:
        bad = rule(df)
        removed[name] = int(bad.sum())
        df = df[~bad]

    # --- Duplicates on (symbol, date): keep the most complete row; ties -> first in file ---
    key = ["symbol", "date"]
    in_dup_group = df[df.duplicated(key, keep=False)]
    value_columns = PRICE_COLUMNS + ["volume"]
    conflicting_keys = 0
    if len(in_dup_group):
        distinct = in_dup_group.groupby(key)[value_columns].nunique(dropna=False)
        conflicting_keys = int((distinct.max(axis=1) > 1).sum())
    df = df.assign(_missing=df[value_columns].isna().sum(axis=1))
    df = df.sort_values("_missing", kind="stable").drop(columns="_missing")
    is_dup = df.duplicated(key, keep="first")
    removed["duplicate_symbol_date"] = int(is_dup.sum())
    df = df[~is_dup]

    df = df.sort_values(key).reset_index(drop=True)

    # --- Flag (do not drop) anything still looking like a spike ---
    move = df.groupby("symbol")["close"].pct_change().abs()
    flagged = df.loc[move > LARGE_MOVE_THRESHOLD, key]
    large_moves = [
        {"symbol": r.symbol, "date": r.date.strftime("%Y-%m-%d")} for r in flagged.itertuples()
    ]

    report: dict[str, Any] = {
        "rows_in": rows_in,
        "rows_out": int(len(df)),
        "removed_by_rule": removed,
        "duplicate_keys_with_conflicting_values": conflicting_keys,
        "rows_kept_with_missing_volume": int(df["volume"].isna().sum()),
        "large_daily_moves_flagged_not_dropped": large_moves,
        "per_symbol": _symbol_summary(df),
    }
    for name, count in removed.items():
        print(f"[clean] {name}: removed {count}")
    print(f"[clean] rows in: {rows_in}, rows out: {len(df)}")

    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2))
    return df, report
