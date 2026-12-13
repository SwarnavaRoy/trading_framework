# N500 Momentum V3 - Bi-weekly (example)

> **Example / template - not validated.** The rules are those of V3 - Regime. Only the schedule changed. The settings were not re-tuned for this frequency and no results are claimed.

## Idea

The V3 idea (15 momentum stocks, rank exit at 30, Nifty 500 200-day-average safety switch) run every second week. It exists to show how a schedule change is made in `strategy.yaml` and to let you see how the same rules behave at a different pace.

## Universe

- Nifty 500 stocks (the current NSE list; see risks below).
- Benchmark and regime input: the Nifty 500 index (`^CRSLDX`).
- A stock needs at least 262 trading days of price history to be ranked.

## When it trades

- Every second Friday, counted from the fixed anchor date 2021-11-05 in `strategy.yaml`, so the dates are the same whatever start date is used.
- **Signal** is worked out on the closing prices of that day (the previous trading day if the Friday is a holiday).
- **Orders** are placed the next trading morning and filled at the open (fill model `next_open`), normally Monday.
- Stops and the regime are checked only on these dates.

## Entry rules

A stock is bought only in a BULL market, if it ranks 30 or better among the stocks that pass all three filters:

1. Within 20% of its 52-week high.
2. Monthly RSI(14) between 50 and 70 (completed months only).
3. Price above its 200-day average.

Ranking score = 15% of the 1-month return + 40% of the 3-month + 30% of the 6-month + 15% of the 12-month return. The return windows count trading days, so they do not change with the schedule.

## Exit rules (priority order)

1. **SL**: price is 15% or more below the entry price.
2. **Trail**: price is 20% or more below the highest price seen since entry.
3. **Regime**: the market is BEAR, so every remaining position is sold.
4. **Rotation**: the stock's rank is worse than 30, or it can no longer be ranked.

## Position sizing

- Up to 15 stocks, equal weight (one fifteenth of portfolio value for each new buy).
- Whole shares only; leftover money stays in cash and earns 5% a year.
- Existing holdings are not topped up or trimmed.

## Regime filter

BULL when the Nifty 500 close is above its 200-day average, otherwise BEAR. In BEAR everything is sold and nothing is bought. The check runs every second week, so a change of regime is noticed sooner than in V3, and a flip back and forth near the line can happen more often.

## What changes compared with the monthly V3

| Area | Monthly V3 | This example |
| --- | --- | --- |
| Rebalance dates | about 12 a year | about 26 a year |
| Turnover | lower | likely higher, because rankings are re-read more often and small rank changes can trigger trades |
| Cost sensitivity | modest | higher: more orders means more brokerage, taxes and slippage |
| Stop checks | once a month | every second week, so a fall is caught closer to the 15% or 20% line |
| Trailing peak | updated monthly | updated every second week, so the peak follows the price more closely |
| Regime check | once a month | every second week (more whipsaw risk, faster reaction) |
| Monthly RSI filter | changes monthly | still changes only when a month completes, so it stays unchanged between month-ends |

Do the settings make sense at this speed? The 1/3/6/12-month lookbacks are slow signals, so rankings move gradually and most stocks keep their place from one date to the next. The rank exit at 30 gives a wide buffer against churn. The 15% stop and 20% trail were set for monthly checking; checked more often they can trigger on shorter dips that a monthly check would have skipped. No claim is made about whether that helps or hurts; test it.

## Costs & assumptions

- Brokerage, taxes and slippage are all **zero**, so results are optimistic, and more so at this frequency. Fill in the cost keys in `strategy.yaml` before judging it.
- Start capital 10,00,000 INR. Backtest window 2021-11-01 to 2026-11-30.

## Known risks/limitations

- **Survivorship bias**: only today's Nifty 500 members are tested.
- Higher trading frequency multiplies the effect of costs, which are zero here.
- Practical effort: you must act every second week.
- Overfit risk: the settings came from a monthly test.
- Thinly traded stocks may not fill at the open price you expect.

## Known differences from the original script

- There is no original script for this frequency; it is a new example built from V3.
- The same differences as V3 apply: next-open fills instead of same-close, rank among filtered stocks, raw closes, latest Nifty 500 snapshot, about 300 rows of warm-up history.

## Changelog

- 2026-12: example created from n500_momentum_v3_regime with a bi-weekly schedule. Not validated.

## How to run

```
python3 run.py strategy validate n500_momentum_v3_biweekly
python3 run.py backtest n500_momentum_v3_biweekly
python3 run.py suggest n500_momentum_v3_biweekly
python3 run.py compare <v3_regime_run> <this_run>
```

Run `data update` first on a machine with internet access. The original V3 prompt is in `prompt.html`.
