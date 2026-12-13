# strategy.yaml format

Every strategy lives in `strategies/<name>/strategy.yaml`. The file is checked by `python3 run.py strategy validate <name>` (or a path to a YAML file). Unknown keys, unknown block names and bad values are refused with the path of the problem. Keys marked **required** must be present; everything else has the default shown.

For the list of blocks and their parameters run `python3 run.py blocks`. A commented, working example is `strategies/_template/strategy.yaml`.

## Top-level keys

| Key | Required | Allowed values | Default | Meaning |
| --- | --- | --- | --- | --- |
| `name` | yes | non-empty text | none | Strategy name. Use the folder name. |
| `description` | no | text | empty | One-line summary shown in reports. |
| `universe` | yes | `"nifty500"`, `"etf"`, or a non-empty list of symbols | none | What can be bought. A list is upper-cased, for example `["RELIANCE", "TCS"]`. |
| `benchmark` | no | text | `"^CRSLDX"` | Index for the benchmark line and the regime filter. |
| `schedule` | yes | mapping, see below | none | When to rebalance. |
| `execution` | no | mapping, see below | next_open | Signal and fill timing. |
| `capital` | yes | mapping, see below | none | Money and number of positions. |
| `score` | yes | block spec | none | How assets are ranked. |
| `entry_filters` | yes | list of block specs (may be `[]`) | none | Gates a NEW position must pass. |
| `regime` | no | `null` or regime spec | `null` | Market on/off switch. |
| `exits` | yes | non-empty list of block specs | none | Sell rules, in priority order. |
| `costs` | no | mapping, see below | all 0.0 | Trading costs. |
| `cash_rate` | no | number >= 0 | `0.05` | Yearly interest on idle cash (0.05 = 5%). |
| `start_date` | no | `"YYYY-MM-DD"` | none (all data) | First backtest date. Must not be after `end_date`. |
| `end_date` | no | `"YYYY-MM-DD"` | none (all data) | Last backtest date. |

No other top-level key is accepted.

## schedule

| Key | Required | Allowed values | Default | Meaning |
| --- | --- | --- | --- | --- |
| `frequency` | yes | `monthly`, `weekly`, `biweekly` | none | `monthly`: first trading day of each month. `weekly`: every week. `biweekly`: every second week. |
| `weekday` | no | `mon`, `tue`, `wed`, `thu`, `fri` (names or 0 to 4) | `fri` | Day of the signal for weekly and bi-weekly. If it is a holiday the previous trading day is used. Not used for monthly. |
| `anchor` | no | `"YYYY-MM-DD"` | first week of the data | Bi-weekly only: a date that fixes which weeks count, so dates do not move with the start date. |

The signal is worked out on the close of the rebalance day. The order is filled on the next trading day.

## execution

| Key | Allowed values | Default | Meaning |
| --- | --- | --- | --- |
| `signal_on` | `close` | `close` | Signals use the closing prices of the rebalance day. |
| `fill` | `next_open`, `same_close` | `next_open` | `next_open`: filled at the open of the next trading day (recommended). `same_close`: filled at the signal close; only for parity tests against old scripts. |

## capital

| Key | Allowed values | Default | Meaning |
| --- | --- | --- | --- |
| `initial_capital` | number > 0 | `1000000` | Starting money in INR. |
| `n_hold` | integer >= 1 | `6` | Maximum number of positions. |
| `sizing` | `equal_weight` | `equal_weight` | Each new buy gets `1/n_hold` of the portfolio value, whole shares only. |

## Block specs

A block is written as a mapping with the block name and its parameters:

```
- block: "dma_gate"
  params:
    period: 200
```

`params` may be left out to use the defaults. A bare name (`"dma_gate"`) also works. Parameter names and values are checked against the block (`python3 run.py blocks`).

| Section | Kind of block | Blocks available |
| --- | --- | --- |
| `score` | score | `momentum_score` |
| `entry_filters` | entry_filter | `dma_gate`, `near_high_gate`, `monthly_rsi_gate` |
| `regime` | regime | `regime_filter` |
| `exits` | exit | `hard_stop`, `trailing_stop`, `regime_exit`, `rank_rotation` |

Entry filters apply to new positions only; a held position is never sold for failing one. Exits are checked in the order written and the first that fires labels the sale (SL, Trail, Regime, Rotation). The rank used by `rank_rotation` and for entries is the rank among the assets that pass all entry filters.

## regime

Either `null` (no regime filter) or:

| Key | Allowed values | Default | Meaning |
| --- | --- | --- | --- |
| `block` | `regime_filter` | `regime_filter` | Regime block. |
| `params` | block parameters | block defaults | `index_symbol`, `dma_period`, `default_bull`. |
| `exit_all` | true, false | `true` | In BEAR, sell every position. The engine adds the `regime_exit` before `rank_rotation` for you, so you do not list it in `exits`. |
| `skip_entries` | true, false | `true` | In BEAR, make no new purchases. |

A strategy with a regime needs the index series (the `benchmark`) in the price store.

## costs

All values are numbers >= 0, written as a fraction of traded value (0.001 means 0.1%), and are charged on both the buy and the sell. They default to zero, which makes backtests optimistic.

| Key | Meaning |
| --- | --- |
| `brokerage_pct` | Broker commission per side. |
| `stt_pct` | Securities transaction tax. |
| `slippage_pct` | Price impact: buys fill higher and sells lower by this fraction. |
| `other_pct` | Exchange charges, SEBI fee, stamp duty, GST on fees, depository charges. |

## Overrides

Values can be changed in code or tests with dot-notation, for example `capital.n_hold`, `costs.slippage_pct` or `exits` (see `Strategy.with_overrides`). The result is validated again.
