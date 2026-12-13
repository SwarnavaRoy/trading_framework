# Strategy name (replace this title)

> Guidance (delete this note when done): write in plain language for a non-programmer, about 60 to 120 lines. This file is shown inside the HTML report, which supports only headings, bullet and numbered lists, tables, code fences, quotes, bold and code. No links, no images, no raw HTML. Keep the section headings below as they are.

## Idea

One paragraph. What does the strategy try to capture, and why might it work? Say what it does not try to do.

## Universe

- Which assets (Nifty 500, ETFs, your own list)?
- Benchmark.
- Minimum history needed to be ranked.

## When it trades

- Schedule: monthly, weekly or bi-weekly, and which day.
- **Signal** is worked out on the close of the rebalance day.
- **Orders** are placed the next trading morning and filled at the open.
- State clearly what is NOT checked between rebalance dates (stops, regime).

## Entry rules

- How assets are ranked (score and weights).
- Every filter a new position must pass, with the numbers from `strategy.yaml`.
- How many ranks are eligible.

## Exit rules (priority order)

1. First exit that is checked (for example SL).
2. Second.
3. Third.

Say which rule wins when two fire on the same day.

## Position sizing

- Number of positions, equal weight or not.
- Whole shares only, what happens to the leftover cash.
- Whether positions are topped up or trimmed.

## Regime filter

Describe the market filter and what it does in a bad market, or write "None".

## Costs & assumptions

- Costs used (they are zero until you fill in `costs:` in `strategy.yaml`) and why.
- Cash interest rate.
- Start capital and backtest window.

## Known risks/limitations

- Survivorship bias (today's list used for the past).
- Stops checked only on rebalance dates.
- Thin liquidity.
- Overfit risk (settings picked on the same period you test).
- Anything specific to this strategy.

## Known differences from the original script

List every way this folder differs from any original script or prompt it came from: fill timing, data, universe,
rules that blocks cannot express. Write "No original script" for a brand new idea.

## Changelog

- YYYY-MM: what changed and why.

## How to run

```
python3 run.py strategy validate my_new_strategy
python3 run.py backtest my_new_strategy
python3 run.py holdings init my_new_strategy
python3 run.py suggest my_new_strategy
```
