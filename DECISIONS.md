# Decisions (interview cheat sheet)

**Data**
- Dates: ISO as-is; `/` = month-first, `-` with year last = day-first. Checked: slash first field never > 12, dash second field never > 12.
- Volume has thousands commas ("1,798,228"): strip commas, then convert.
- Rows with blank, zero or negative prices are dropped. Never filled, never forward-filled.
- Closes ~5x too high show up as close outside [low, high], so the range rule removes them. No remaining day-over-day move > 20% (check is in the report).
- Duplicates on (symbol, date): keep the most complete row, ties go to the first in the file. All but one were exact copies; the one conflict was a blank volume.
- Blank volume is kept (51 rows): the strategy does not use volume. Negative volume would be dropped (none found).
- Removing rows leaves small date gaps. SMAs are computed over rows (trading days present), not calendar days.

**Strategy**
- Buy = true cross up (`prev_fast <= prev_slow` and `fast > slow`); sell = true cross down. Equality counts as the "before" side.
- No signals while an SMA is NaN. If fast is already above slow at the first valid day, wait for the next real cross.
- Signal on day t close, executes at day t+1 open. Signal on the last day is ignored.
- Shares = floor(cash / (open * (1 + fee))): whole shares, fee included so cash never goes negative.
- Fee 0.1% on buy notional and on sell notional.
- Buy signal while holding, or sell signal while flat: ignored.
- Each stock is an independent portfolio with the full starting capital.

**Trade log**
- `trades.csv` has exactly the 8 spec columns. `pnl` is net of both fees; `return_pct` = pnl / total buy cost (including buy fee).
- An open position at the end is a labelled row (`exit_date` = "OPEN (marked DATE)", `exit_price` = last close, unrealised P&L, no sell fee). It is excluded from win rate, average win/loss and profit factor. (This run ended flat in all three stocks.)

**Metrics**
- Total return = final equity / starting capital - 1.
- CAGR uses calendar days / 365.25 between first and last date.
- Sharpe = mean(daily return - 0.04/252) / std(ddof=1) * sqrt(252). Returns are `None` if volatility is zero.
- Max drawdown = lowest equity / running peak - 1; peak date = highest equity up to the trough date.
- Profit factor = gross profit / gross loss in dollars; `null` in JSON when there are no losses (never inf).
- Buy and hold: buy at the first open with the same all-in, whole-share, fee rule; never sell; no exit fee.
- Portfolio = sum of the three equity curves (equal weight, 300k). If one stock has no row on a date, its last value is carried forward.

**Not done**
- Bonus B1/B2/B3 skipped to keep the submission small and fully explainable.
