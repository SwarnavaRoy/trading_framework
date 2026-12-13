# First-run checklist (print me)

Run every command from inside the `trading_framework/` folder, with the virtual environment active.
Full explanations, expected output and troubleshooting: [`README.md`](../README.md).

Machine: ____________________   Date: ____________   Python: ________

## A. Install and prove the install (offline except `pip`)

- [ ] Copied the **whole** `trading_framework/` folder (including `tests/reference/`); did NOT copy `data/`, `runs/`, `holdings/` contents or any `.env`
- [ ] `python3 -m venv .venv` then activate it (`source .venv/bin/activate`, Windows: `.venv\Scripts\activate`)
- [ ] `pip install -r requirements.txt` (Python 3.9 or newer)
- [ ] `python run.py doctor` shows `Result: OK` (WARN for duckdb / alerts is fine)
- [ ] `python run.py doctor --network` shows three `reachable` lines   (D1)
- [ ] `python run.py selftest` ends with `Overall: PASS (11 passed ...)`  and exit code 0
- [ ] `python run.py strategy validate n500_momentum_v1_base` says `is valid`

## B. Real data (uses the network, only when you run it)

- [ ] `python run.py data update` finishes (exit 0; exit 2 = re-run it)   (D2)
- [ ] `python run.py data status`: about 500 stocks + 54 ETFs + index, about 12 years, last date = latest trading day   (D3)
- [ ] `python run.py data quality`: reviewed the jump list (raw-close jumps are splits/bonuses, not bad data), gaps and stale symbols   (D4)
- [ ] Compared a few stored closes with the V1 output   (D5)

## C. Prove the engine on real prices

- [ ] V1 parity: `python -m pytest tests/test_v1_parity.py -v -rs` shows PASSED, not SKIPPED   (D6)
      (needs data starting before 2019-02-05; tuning: `PARITY_MAX_TRADE_MISMATCH`, `PARITY_VALUE_RTOL`, `PARITY_MIN_COVERAGE`)
- [ ] `python -m pytest tests -q` passes (the parity test counts as skipped only before data exists)   (D23)

## D. First real backtests and reports

- [ ] `python run.py backtest n500_momentum_v1_base`, then `n500_momentum_v2_wider`, then `n500_momentum_v3_regime`; read the `Note:` lines   (D7, D8, D17)
- [ ] `python run.py compare <runV1> <runV2> <runV3>` made `comparison.html`   (D10)
- [ ] Opened `runs/<run>/report.html` in a browser with the network off: 5 charts render, tables scroll, rules and prompt link show, KPIs look sane   (D9, D11, D12)
- [ ] V3 run: BEAR periods shaded, `snapshots.csv` shows `Regime` sells and no buys in BEAR   (D18)
- [ ] Weekly / bi-weekly / ETF examples run (`n500_momentum_v3_weekly`, `n500_momentum_v3_biweekly`, `etf_momentum`)   (D19, D20)
- [ ] Filled in your real `costs:` in each `strategy.yaml` and re-ran (zero costs are optimistic)   (D21)

## E. Going live (start small, paper-trade first)

- [ ] `python run.py holdings init <strategy> --cash <amount>`, then edit the holdings CSV / cash file if you already own shares
- [ ] `python run.py suggest <strategy>`: stops, ranks and quantities look sensible   (D15)
- [ ] Suggest-equivalence on real data: `suggest --as-of <past signal date>` matches the backtest snapshot of that date   (D16)
- [ ] Credentials set as environment variables only (never in a file in the project): email + Telegram
- [ ] `python run.py suggest <strategy> --notify email,telegram --dry-run` names no missing variables
- [ ] One real email and one real Telegram message arrived   (D13, D14)
- [ ] Placed the orders next morning, then `python run.py record <strategy> --fills fills.csv` (fills.csv: `symbol,side,quantity,price,date,fees`)
- [ ] Re-running the same `record` is refused (idempotency) and `holdings show <strategy>` matches the broker
- [ ] Scheduled job (cron / launchd / Task Scheduler) ran once by hand, then once on its own; log read   (D22)
- [ ] Bi-weekly jobs use `--only-on-schedule`; a stale-data or error run (exit 1 or 2) is looked at the same day

Not covered by any command (known gaps, see README section 8): daily stop checks between rebalances, and the original
ETF "no substitution" rule.
