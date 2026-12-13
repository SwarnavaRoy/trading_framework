# N500 Momentum V3 - Regime

## Idea

V2 (15 momentum stocks, rank exit at 30) plus a market safety switch. Once a month the strategy checks whether the Nifty 500 index is above its 200-day average. If it is not, the market is called BEAR: everything is sold and nothing new is bought until the index recovers. The aim is to sit out long market falls, at the risk of selling near a bottom and re-entering late.

## Universe

- Nifty 500 stocks (the current NSE list; see risks below).
- Benchmark and regime input: the Nifty 500 index (`^CRSLDX`).
- A stock needs at least 262 trading days of price history to be ranked.

## When it trades

- Monthly: the first trading day of each month.
- **Signal** (including the BULL/BEAR check) is worked out on the closing prices of that day.
- **Orders** are placed the next trading morning and filled at the open (fill model `next_open`).
- Nothing happens between rebalance dates, including stop checks and regime checks.

## Entry rules

A stock is bought only in a BULL market, if it is ranked well and passes all three filters:

1. Within 20% of its 52-week high.
2. Monthly RSI(14) between 50 and 70 (completed months only).
3. Price above its 200-day average.

Ranking score = 15% of the 1-month return + 40% of the 3-month + 30% of the 6-month + 15% of the 12-month return. Candidates must rank 30 or better among the stocks that pass the filters.

## Exit rules (priority order)

1. **SL**: price is 15% or more below the entry price.
2. **Trail**: price is 20% or more below the highest price seen since entry.
3. **Regime**: the market is BEAR, so every remaining position is sold.
4. **Rotation**: the stock's rank is worse than 30, or it can no longer be ranked.

A position that also hit a stop is labelled SL or Trail, not Regime. The entry filters are never used to sell.

## Position sizing

- Up to 15 stocks, equal weight (one fifteenth of portfolio value for each new buy).
- Whole shares only; leftover money stays in cash and earns 5% a year.
- Existing holdings are not topped up or trimmed, so weights drift.

## Regime filter

- BULL: the Nifty 500 close is above the average of its last 200 closes. BEAR: at or below it.
- If the index has fewer than 200 rows, the regime counts as BULL.
- In BEAR: sell all, buy nothing, hold cash at 5% a year. Re-entry is automatic at the first rebalance that is BULL again.
- The check happens only on rebalance dates, so a sharp fall can run for weeks before it is noticed.

## Costs & assumptions

- Brokerage, taxes and slippage are all **zero** (a deliberate choice for now), so results are optimistic. The cost keys are in `strategy.yaml` with comments on how to fill them.
- Selling everything at a BEAR signal creates a burst of trades, so real costs will matter in those months.
- Start capital 10,00,000 INR. Backtest window 2021-11-01 to 2026-11-30.

## Known risks/limitations

- **Survivorship bias**: only today's Nifty 500 members are tested, which flatters results.
- Stops and the regime are checked only on rebalance dates.
- The regime can flip back and forth near the 200-day line, causing costly whipsaws.
- Only a few BEAR periods fall in a 5-year window, so the benefit is hard to judge.
- Many parameters were chosen on this period: there is a real overfit risk.

## Known differences from the original script

- The original script filled orders at the same close it used for the signal. This framework signals on the close and fills at the **next open**, so numbers will differ. The same-close parity variant exists only for V1, in `tests/fixtures/strategy.yaml`.
- Rank is measured among stocks that pass the entry filters (as in the V1 code); the prompt text says all ranked stocks.
- Prices are raw closes (not split-adjusted), as in the V1 code.
- The universe is the latest saved Nifty 500 snapshot, not the list from the original run.
- The framework loads about 300 trading days of history before the start date; the original loaded about 1000 calendar days. Early monthly RSI values can differ slightly.
- The index is a Yahoo Finance series; any gaps in it affect the BULL/BEAR call.

## Changelog

- 2026-12: first version in the framework format, converted from the original V3 prompt. Execution set to next-open fills.

## How to run

```
python3 run.py strategy validate n500_momentum_v3_regime
python3 run.py backtest n500_momentum_v3_regime
python3 run.py holdings init n500_momentum_v3_regime
python3 run.py suggest n500_momentum_v3_regime
```

Run `data update` first on a machine with internet access. The original prompt is in `prompt.html`.
