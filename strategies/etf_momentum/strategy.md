# ETF Momentum Rotation

## Idea

Hold the six NSE ETFs with the strongest recent price momentum out of a list of 54 (broad market, banks, sectors, themes, factors, international, gold/silver and bonds). Once a month, sell what has fallen out of the top six or hit a stop, and buy the new leaders, but only if they are above their 200-day average. It rotates between asset types, so it can move into gold or bonds when equities lag.

## Universe

- 54 NSE ETFs listed in `core/data/etf_universe.py` (edit that file to add or remove ETFs).
- Benchmark: the Nifty 500 index (`^CRSLDX`).
- An ETF is ranked only once it has 262 trading days of its own history.

## When it trades

- Monthly: the first trading day of each month.
- **Signal** is worked out on the closing prices of that day.
- **Orders** are placed the next trading morning and filled at the open (fill model `next_open`).
- Nothing happens between rebalance dates, including stop checks.

## Entry rules

- Ranking score = 15% of the 1-month return + 40% of the 3-month + 30% of the 6-month + 15% of the 12-month return.
- Only one filter: the price must be above its 200-day average. There is no 52-week-high filter and no RSI filter in this strategy.
- ETFs are bought from the best rank downwards until 6 are held, but only ranks 1 to 6 among the ETFs passing the filter are eligible.

## Exit rules (priority order)

1. **SL**: price is 15% or more below the entry price.
2. **Trail**: price is 20% or more below the highest price seen since entry.
3. **Rotation**: the ETF's rank is worse than 6, or it can no longer be ranked.

The 200-day filter is never used to sell. The first rule that fires labels the exit.

## Position sizing

- Up to 6 ETFs, equal weight (one sixth of portfolio value for each new buy).
- Whole units only; leftover money stays in cash and earns 5% a year.
- Existing holdings are not topped up or trimmed, so weights drift.

## Regime filter

None.

## Costs & assumptions

- Brokerage, taxes and slippage are all **zero** (a deliberate choice for now), so results are optimistic. The cost keys are in `strategy.yaml` with comments on how to fill them.
- Slippage is likely the biggest real cost for the less liquid ETFs.
- Cash earns 5% a year.
- Start capital 10,00,000 INR. Backtest window 2021-01-01 to 2026-08-31.

## Known risks/limitations

- **Survivorship bias**: the 54 ETFs are a fixed list chosen today, so ETFs that closed or merged are missing, and the list reflects what exists now.
- Stops are checked only on rebalance dates, so an ETF can fall well past 15% in between.
- **Thin liquidity**: several of the smaller ETFs trade little volume. The open price you get can be far from the backtest price, and a market order can move the price.
- Many of these ETFs are newer, so the usable history is short and the test period is small.
- Several ETFs overlap (for example the momentum and broad-market ones), so six holdings may be less diversified than they look.
- Many parameters were chosen on this period: there is a real overfit risk.

## Known differences from the original script

This is the closest config the available blocks allow. It is **not** an exact copy. Gaps:

1. **Empty slots versus substitution (real gap).** The original ranks all ETFs and takes the top 6. If one of those six is below its 200-day average, that slot stays in cash and the 7th is NOT bought. The framework ranks only ETFs that pass the filter, so the next-best ETF above its 200-day average is bought instead. The framework therefore tends to be more fully invested. The same rule changes rotation: an ETF is sold when its rank among the eligible ETFs is worse than 6, not its rank among all ETFs. There is no block option for the original behaviour; closing this gap needs a new block or an engine option (deferred).
2. **Fill timing.** The original filled at the same close it used for the signal. This framework fills at the **next open**, so numbers will differ.
3. **Short-history ETFs.** The original dropped an ETF for the whole run if its downloaded history was under 262 rows. The framework ranks an ETF from the date it first has 262 rows, so recent ETFs can enter later in the test.
4. **Price series.** The original used yfinance's default close, which is dividend-adjusted in recent yfinance versions. The framework uses the raw close from its price store.
5. **Calendar and prices.** The original used the union of ETF dates and forward-filled prices; the framework uses the benchmark's trading days and requires a real close on the day of a purchase.
6. **Universe snapshot.** The ETF list is the same 54 ETFs.
7. The framework loads about 300 trading days of history before the start date; the original loaded 400 calendar days.

## Changelog

- 2026-12: first version in the framework format, converted from `ETF_Momentum_Test_1.py` and its prompt. Execution set to next-open fills.

## How to run

```
python3 run.py strategy validate etf_momentum
python3 run.py data update --universe etf
python3 run.py backtest etf_momentum
python3 run.py holdings init etf_momentum
python3 run.py suggest etf_momentum
```

The original prompt is in `prompt.html`.
