# N500 Momentum V1 - Base

## Idea

Buy the Nifty 500 stocks that have been rising the most, hold a small basket of six, and swap a stock out when it falls down the ranking or hits a stop. It is the most concentrated of the three Nifty 500 versions: few stocks, strict rank exit, and no view on the overall market.

## Universe

- Nifty 500 stocks (the current NSE list; see risks below).
- Benchmark: the Nifty 500 index (`^CRSLDX`).
- A stock needs at least 262 trading days of price history to be ranked.

## When it trades

- Monthly: the first trading day of each month.
- **Signal** is worked out on the closing prices of that day.
- **Orders** are placed the next trading morning and filled at the open (fill model `next_open`).
- Nothing happens between rebalance dates, including stop checks.

## Entry rules

A stock is bought only if it is ranked well and passes all three filters on the rebalance day:

1. Within 20% of its 52-week high.
2. Monthly RSI(14) between 50 and 70 (completed months only).
3. Price above its 200-day average.

Ranking score = 15% of the 1-month return + 40% of the 3-month + 30% of the 6-month + 15% of the 12-month return. Candidates must rank 6 or better among the stocks that pass the filters. Free slots are filled from the best rank downwards.

## Exit rules (priority order)

1. **SL**: price is 15% or more below the entry price.
2. **Trail**: price is 20% or more below the highest price seen since entry.
3. **Rotation**: the stock's rank is worse than 6, or it can no longer be ranked.

The entry filters are never used to sell. The first rule that fires labels the exit.

## Position sizing

- Up to 6 stocks, equal weight (one sixth of portfolio value for each new buy).
- Whole shares only; leftover money stays in cash and earns 5% a year.
- Existing holdings are not topped up or trimmed, so weights drift.

## Regime filter

None in V1. The strategy stays invested in a falling market until stops or rotation sell the stocks.

## Costs & assumptions

- Brokerage, taxes and slippage are all **zero** (a deliberate choice for now), so results are optimistic. The cost keys are in `strategy.yaml` with comments on how to fill them.
- Cash earns 5% a year.
- Start capital 10,00,000 INR. Backtest window 2021-11-01 to 2026-11-30.

## Known risks/limitations

- **Survivorship bias**: only today's Nifty 500 members are tested; stocks that dropped out earlier are missing, which flatters results.
- Stops are checked only on rebalance dates, so a stock can fall well past 15% in between.
- With only 6 stocks, one bad pick moves the result a lot.
- Many parameters were chosen on this period: there is a real overfit risk.
- Small and thin stocks may not fill at the open price you expect.

## Known differences from the original script

- The original script filled orders at the same close it used for the signal. This framework signals on the close and fills at the **next open**, so numbers will differ. A same-close parity variant exists only in `tests/fixtures/strategy.yaml` (used by the V1 parity test).
- Rank is measured among stocks that pass the entry filters (as in the V1 code); the prompt text says all ranked stocks.
- Prices are raw closes (not split-adjusted), as in the V1 code.
- The universe is the latest saved Nifty 500 snapshot, not the list from the original run.
- The framework loads about 300 trading days of history before the start date; the original loaded about 1000 calendar days. Early monthly RSI values can differ slightly.

## Changelog

- 2026-12: first version in the framework format, converted from the original V1 prompt. Execution set to next-open fills.

## How to run

```
python3 run.py strategy validate n500_momentum_v1_base
python3 run.py backtest n500_momentum_v1_base
python3 run.py holdings init n500_momentum_v1_base
python3 run.py suggest n500_momentum_v1_base
```

Run `data update` first on a machine with internet access. The original prompt is in `prompt.html`.
