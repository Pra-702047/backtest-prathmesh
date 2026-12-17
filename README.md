# SMA Crossover Backtest

Tests whether a 20/50-day moving-average crossover would have made money on AAPL, GOOGL and MSFT (daily data, Jan 2023 to Nov 2025).

## Setup
- Python 3.11+
```bash
pip install -r requirements.txt
```

## How to run
```bash
python main.py --input prices.csv --output output --fast 20 --slow 50 --capital 100000 --fee 0.001
python -m pytest -q        # run the tests
```
Options: `--fast`, `--slow` (whole days, fast < slow), `--capital` (per stock), `--fee` (0.001 = 0.1% per buy or sell).

## Project structure
- `data_loader.py` - reads and cleans the CSV, writes the data-quality report
- `strategy.py` - SMA signals, day-by-day simulation, buy-and-hold benchmark
- `metrics.py` - return, CAGR, Sharpe, drawdown, trade statistics
- `main.py` - command-line entry point, runs everything, writes `output/`
- `tests/test_backtest.py` - hand-checked tests
- `DECISIONS.md` - every judgment call, one line each
- `output/` - `trades.csv`, `equity_curve.csv`, `equity_curve.png`, `report.json`, `data_quality_report.json`

## Data cleaning decisions
- Raw file: 2271 rows, mixed date formats (ISO, US month-first, day-first), thousands commas in volume, 28 blank closes, 11 zero or negative closes, 15 closes about 5x too high (outside the day's high-low range), and 45 duplicate rows.
- Bad rows are dropped, never filled. Duplicates keep the most complete row. 2172 rows remain; 51 have blank volume, which is kept because the strategy never uses volume.
- Counts per rule: `output/data_quality_report.json`.

## Results summary
SMA 20/50, USD 100,000 per stock, 0.1% fee per side. All numbers come from the run in `output/`.

| | Return % | CAGR % | Sharpe | Max DD % | Trades | Win % | Profit factor | Buy & hold % |
|---|---|---|---|---|---|---|---|---|
| AAPL | -23.66 | -8.97 | -0.73 | -28.80 | 6 | 16.7 | 0.28 | -30.39 |
| GOOGL | -1.17 | -0.41 | -0.08 | -31.71 | 8 | 62.5 | 0.95 | 15.30 |
| MSFT | 7.79 | 2.65 | 0.01 | -23.08 | 6 | 33.3 | 1.56 | -26.57 |
| PORTFOLIO | -5.68 | -2.01 | -0.48 | -15.92 | 20 | 40.0 | 0.75 | -13.88 |

- The strategy lost money overall (-5.7%, Sharpe -0.48) but lost less than buy and hold (-13.9%). Only MSFT was profitable; AAPL lost most of the time (win rate 17%).
- I would not trade it as is: profit factor is below 1, there are only 20 trades, and nothing was tested out of sample.

## Limitations
- No slippage or spread; fills are at the exact open.
- Only 3 stocks, picked in advance (survivorship bias).
- Parameters (20/50) were not tuned or tested out of sample; tuning on this data would overfit.
- Daily bars only; no intraday stops, no short selling, no leverage.
- With more time: add the `--sweep` bonus with a train/test split.
