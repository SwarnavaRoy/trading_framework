# How to add a new strategy

A strategy is one folder under `strategies/` with three files: `strategy.yaml` (the rules the program reads), `strategy.md` (the same rules in plain words, shown in the report) and `prompt.html` (the original prompt it came from, optional for new ideas). Folders whose name starts with `_` or `.` are ignored, so this `_template` folder never shows up in `strategy list`.

Every key of the YAML file is described in `docs/STRATEGY_FORMAT.md`.

## 1. Steps

1. **Copy the template.** Copy `strategies/_template/` to `strategies/<your_name>/` (letters, digits and underscores). Do not edit `_template` itself.
2. **Edit `strategy.yaml`.** Set `name` to the folder name, then change the universe, schedule, filters, exits and costs. Keep the keys; the template is valid as it stands.
3. **Validate.** `python3 run.py strategy validate <your_name>`. It names the exact key of any problem, such as `exits[1].trailing_stop: ...`. Nothing is run; this is a check only.
4. **Backtest.** `python3 run.py backtest <your_name>` (needs price data: `python3 run.py data update` on a machine with internet, or `data import <folder>`). Raw results and the report go to `runs/<your_name>_<timestamp>/`, never over an older run.
5. **Read the report.** Open `report.html` in that folder (see section 3). `python3 run.py report <run folder>` rebuilds it.
6. **Compare.** `python3 run.py compare <run1> <run2> ...` puts several runs and the benchmark on one chart and in one table.
7. **Get suggestions.** `python3 run.py holdings init <your_name>` once, then `python3 run.py suggest <your_name>` on each rebalance day. Add `--dry-run --notify email,telegram` to preview an alert.
8. **Record what you really traded.** `python3 run.py record <your_name> --fills fills.csv` (or `--accept-suggestion <folder> --fill-date YYYY-MM-DD`) so the next suggestion starts from your real holdings.
9. **Write `strategy.md`.** Use the skeleton in `_template/strategy.md`. Fill every section, including "Known differences from the original script" and "Known risks/limitations".

## 2. Available blocks and parameters

This list is the output of `python3 run.py blocks`. Run that command for the current list; if you add a block in `core/blocks/`, it appears there automatically.

```
[score]
  momentum_score
      Weighted sum of percent returns over the lookbacks; NaN if history < min_history.
      - lookbacks (default [21, 63, 126, 252]): lookback windows in trading days (1M, 3M, 6M, 12M)
      - weights (default [0.15, 0.4, 0.3, 0.15]): weight of each lookback return
      - min_history (default 262): minimum rows of the stock's own history, else not scored

[entry_filter]
  dma_gate
      Pass if price > mean of the last ``period`` closes (strictly above). FAIL if fewer rows.
      - period (default 200): moving-average length in trading days
  monthly_rsi_gate
      Pass if the monthly Wilder RSI of the last completed month is within [rsi_min, rsi_max].
      - period (default 14): Wilder RSI period, in months
      - rsi_min (default 50): lower bound, inclusive
      - rsi_max (default 70): upper bound, inclusive
  near_high_gate
      Pass if price >= high * (1 - pct), high = max of the last ``lookback`` closes incl. today.
      - lookback (default 252): trading days in the high window (including today)
      - pct (default 0.2): allowed drop from the high, as a fraction (0.20 = within 20%)

[regime]
  regime_filter
      'BULL' if index close > mean of its last ``dma_period`` closes, else 'BEAR'.
      - index_symbol (default ^CRSLDX): index whose closes the engine passes in (not used by the maths)
      - dma_period (default 200): moving-average length in trading days
      - default_bull (default True): regime to report when the index has fewer than dma_period rows (True = BULL)

[exit]
  hard_stop
      Hard stop loss relative to the entry price.
      exit label: SL
      - sl_pct (default 0.15): sell if price <= entry * (1 - sl_pct)
  rank_rotation
      Rotation exit. ``ctx.exit_rank`` follows the V1 eligible-pool convention (see ``core.blocks.ranking``); ``None`` (not scored) sells.
      exit label: Rotation
      - rank_exit (default 6): sell if exit rank > rank_exit, or the stock is not ranked
  regime_exit
      Sell every position while the regime is BEAR.
      exit label: Regime
      (no parameters)
  trailing_stop
      Trailing stop relative to the (already ratcheted) peak price.
      exit label: Trail
      - trail_pct (default 0.2): sell if price <= peak * (1 - trail_pct)
```

A block is written in the YAML as `block: "<name>"` plus an optional `params:` map. Parameters you leave out take the default shown above. Wrong parameter names or values are refused by `strategy validate`.

A new signal that no block offers needs one small Python function with the `define_block` decorator in `core/blocks/`. Write a unit test with hand-worked numbers for it.

## 3. How to read the report

- **KPI cards at the top.** CAGR is the yearly growth rate, Max DD the biggest fall from a peak, Sharpe and Sortino reward return per unit of risk, Calmar is CAGR divided by Max DD. Compare them with the benchmark CAGR and alpha shown beside them.
- **Red "Costs are zero" box.** Appears while all costs are zero. Numbers are then optimistic; set the cost keys first.
- **Equity vs benchmark.** Your curve against the Nifty 500. Shaded bands mean BEAR regime.
- **Drawdown and monthly heatmap.** How deep and how long the bad patches were, and which months made the money.
- **Trade analysis and closed trades.** Why trades ended (SL, Trail, Regime, Rotation), win rate, average win and loss, holding days.
- **Open and pending trades.** What is still held at the end and what the last signal asked for.
- **Strategy rules, schedule, costs, notes.** The text of `strategy.md`, the parameters and the survivorship-bias note. Read the notes before trusting any number.

## 4. Go-live checklist

Do not trade real money until all of these hold. The robustness commands (parameter sweeps, split-period tests, cost stress tests) are **planned** (Sub-Task 10) and not available yet; until then, do the same by hand with `backtest --start/--end` and edited YAML copies.

1. **Sweeps stable.** Small changes to the main settings (number of holdings, rank exit, stop levels, weights) do not change the result drastically. A result that only works for one exact setting is overfit. (Sweep tool: planned.)
2. **Beats the benchmark after realistic costs.** Fill in the cost keys with your real brokerage, taxes and slippage, run again, and check that the strategy still beats the Nifty 500 on CAGR and drawdown. (Cost stress test: planned.)
3. **Works in different periods.** Run on separate windows (for example first half and second half) and look at the bad years. (Split-period test: planned.)
4. **Paper-trade several cycles.** Run `suggest` on each rebalance day, record what you would have done, and compare with what happened. At least 3 to 6 cycles; more for a monthly schedule.
5. **Start small.** Begin with a fraction of the intended capital to see real fills, real costs and how you cope with the drawdowns.
6. **Review quarterly.** Every quarter compare live results with the backtest, check the data quality (`data quality`) and re-read the known risks in `strategy.md`.

Past results do not predict future results. These strategies are experiments, not advice.
