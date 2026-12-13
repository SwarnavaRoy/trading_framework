# Trading framework: handover guide

A small, offline-first toolkit to **backtest** rule-based momentum strategies on Indian stocks and ETFs, and to
turn the same rules into a **BUY / SELL / HOLD list** for your real holdings on a rebalance day. It was built
from three scripts (N500 Momentum V1, V2/V3 and the ETF test). The strategy rules live in plain YAML files, so
a new strategy is a new folder, not new code.

It does **not** place orders and has **no broker connection**. You place the trades yourself and tell the tool
what you really did (`record`). This is research software, **not financial advice**.

Requires **Python 3.9 or newer** (`python_requires >= 3.9`; there is no `setup.py`, `python run.py doctor`
checks the version). Third-party packages are listed in [`requirements.txt`](requirements.txt).

Printable tick-box version of the first-run steps: [`docs/FIRST_RUN_CHECKLIST.md`](docs/FIRST_RUN_CHECKLIST.md).

---

## 1. What this is

```
 data update (network, only when YOU run it)         selftest / doctor (offline)
        |                                                   |
        v                                                   v
 data/prices/*.parquet  --->  backtest <strategy>  --->  runs/<strategy>_<time>/  report.html, results.xlsx
        |                                                   (compare: several runs on one chart)
        +------------->  suggest <strategy>  <---  holdings/<strategy>.csv + _cash.json
                              |                              ^
                              v                              |
                runs/suggest_.../ + email/Telegram      record <strategy> --fills fills.csv
                              |                              ^
                              +--> you place orders next morning -+
```

Only two commands ever touch the network, and only when you run them: `python run.py data update` and
`python run.py doctor --network`. Alerts (`suggest --notify ...`) contact your mail server / Telegram only when
you ask for them. Everything else, including `selftest`, is offline.

### Folder map

```
trading_framework/
  run.py                  the command line (all commands start here)
  requirements.txt        Python packages (minimum versions)
  README.md               this guide
  docs/                   FIRST_RUN_CHECKLIST.md, STRATEGY_FORMAT.md (every YAML key explained)
  strategies/             one folder per strategy: strategy.yaml, strategy.md, prompt.html
    _template/            copy this to start a new strategy (README_HOW_TO.md inside)
    n500_momentum_v1_base, n500_momentum_v2_wider, n500_momentum_v3_regime,
    n500_momentum_v3_weekly, n500_momentum_v3_biweekly, etf_momentum
  core/                   the code
    data/                 price store (Parquet), downloader, Nifty 500 list, importer, data-quality checks
    blocks/               reusable rules: momentum score, RSI/DMA/near-high gates, stops, rotation, regime
    engine.py, backtest.py, suggest.py, holdings.py, record.py, notify.py,
    metrics.py, report.py, compare.py, schedule.py, strategy.py, pricedata.py, selftest.py, paths.py
  tests/                  automated tests (pytest); tests/reference/ holds the V1 results + Nifty 500 list
  data/                   price store + universe snapshots   (created by you, NOT copied)
  runs/                   backtest / suggestion outputs      (NOT copied)
  holdings/               your positions, cash, journal      (NOT copied; personal)
```

Handy extras: `python run.py blocks` lists every rule block and its parameters;
[`docs/STRATEGY_FORMAT.md`](docs/STRATEGY_FORMAT.md) documents every YAML key;
[`strategies/_template/README_HOW_TO.md`](strategies/_template/README_HOW_TO.md) explains how to add a strategy.

---

## 2. What to copy to the other system

**Copy the whole `trading_framework/` folder** (zip it or `rsync` it). That includes `tests/reference/`
(`N500_Momentum_V1_Results.xlsx` and `Nifty500_Constituents.csv`): the V1 parity test needs both, so do not
trim `tests/`. Optionally also copy the original V1 output folder `N500_Momentum_V1_Output/` from the project
root; it is only used for a by-eye comparison of the V1 report KPIs (deferred item D9 below).

**Do not copy:**

| Do not copy | Why |
|---|---|
| `data/` contents | Rebuilt on the new system by `data update` (or `data import`). Prices are large and machine-specific. |
| `runs/` contents | Old outputs; the new system makes its own. |
| `holdings/` contents | Your real positions and cash. Personal; create them again with `holdings init`. |
| any `.env` or file with passwords/tokens | The framework never reads a `.env` file. Credentials are **environment variables only** and are never written to any file by this tool. |
| `__pycache__/`, `.pytest_cache/`, `.venv/` | Recreated automatically; a virtual environment is not portable between machines. |

`.gitignore` already excludes `data/*`, `runs/*`, `holdings/*` (keeping only `.gitkeep`), `.env`, `*.secret`
and caches, in case you use git.

---

## 3. Setup (about five minutes, needs internet once for `pip`)

Run everything from inside the `trading_framework/` folder.

```
python3 -m venv .venv
source .venv/bin/activate            # Windows (cmd):  .venv\Scripts\activate    PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py doctor                 # offline: Python version, packages, folders writable, which alert variables are set
python run.py doctor --network       # also tests that NSE, NSE archives and Yahoo Finance answer (connectivity only)
python run.py selftest               # offline end-to-end check on synthetic data; must print "Overall: PASS"
```

(On Windows use `python` where this guide says `python3`.) `doctor` exits 1 if anything is `FAIL`
(missing package, Python too old, folder not writable, host unreachable with `--network`); `WARN` lines such as
"duckdb not importable" or "notifications not configured" are fine at this stage.

### What `selftest` checks

`python run.py selftest [--keep]` builds deterministic synthetic prices in a **temporary folder** (never the real
`data/`, `runs/`, `holdings/`), then runs 11 checks and prints one PASS/FAIL line each with timings:

1. price store write + `get_prices`; 2. data quality (clean data passes, an injected bad tick is caught);
3. a strategy folder loads; 4. the bundled strategies validate; 5. a backtest with `next_open` fills and non-zero
test costs; 6. `report.html` + `results.xlsx` are written and the HTML has no external script or link;
7. `suggest` reproduces the backtest's decisions on every signal date (the "suggest-equivalence" check);
8. holdings write/read, `record` with a fills file, and refusal to apply the same file twice;
9. notifications in dry-run mode and with fake transports; 10. the real `data/`, `runs/`, `holdings/` were not
touched; 11. zero network attempts (the `socket` connect/DNS calls are blocked during the run, and a probe proves the
block works). Exit code 0 = all PASS, 1 = any FAIL. `--keep` leaves the temporary folder and prints where it is.

Expected output (timings and some numbers vary a little):

```
Selftest: offline end-to-end check on synthetic data (no network, no real data touched)
[ 1/11] PASS  price store write + get_prices                   0.12s  12 symbols (+index), 200 rows each
...
[11/11] PASS  zero network attempts (guard verified)           0.00s  0 attempts during the run; guard verified live ...
Overall: PASS (11 passed, 0 failed, 0 skipped) in 2.4s
Temporary folder removed.
```

---

## 4. First-run checklist (on the other system)

Do these in order. A printable version is in [`docs/FIRST_RUN_CHECKLIST.md`](docs/FIRST_RUN_CHECKLIST.md).
Items marked **(D#)** are things that could not be tested where the framework was built because they need real
market data or the internet; the full list is in section 5.

| # | Step and command | You should see | If it fails |
|---|---|---|---|
| 1 | `python run.py doctor` | `Result: OK` (warnings for duckdb / alerts are fine) | `FAIL` lines name the problem: install missing packages with `pip install -r requirements.txt`; use Python 3.9+; make sure `data/`, `runs/`, `holdings/` are writable. |
| 2 | `python run.py doctor --network` **(D1)** | three `[PASS] Network ...: reachable (HTTP ...)` lines | `unreachable`: check internet, proxy, firewall/VPN. An HTTP error code still counts as reachable. If only NSE fails, see "NSE blocked" in section 9. |
| 3 | `python run.py selftest` | `Overall: PASS (11 passed ...)`, exit code 0 | Read the first `FAIL` line; most failures are a missing/old package (re-run step 1) or a modified file. Re-run with `--keep` and look at the kept folder. Do not use real data until this passes. |
| 4 | `python run.py strategy list` and `python run.py strategy validate n500_momentum_v1_base` | six strategy names; `Strategy '...' is valid.` | `Validation Error: ...` gives the YAML path of the problem; fix the YAML (see `docs/STRATEGY_FORMAT.md`). |
| 5 | `python run.py data update` **(D2)** | `NOTE: ... uses the NETWORK`, then `Nifty 500 list: ~500 symbols (dated snapshot saved)`, progress per batch, a summary, exit 0 | Exit 2 = some batches/symbols failed (rate limit or no data): just run it again, it only fetches what is missing. `Error: Could not download the Nifty 500 list ...`: see section 9. First run can take a while (about 550 symbols, 12 years). |
| 6 | `python run.py data status` **(D3)** | about 500 stocks + 54 ETFs + the index, date range of roughly 12 years, last date = the latest trading day | Far fewer symbols: check the update log for failed batches and re-run. Old last date: re-run `data update`. |
| 7 | `python run.py data quality` **(D4)** | a list of findings (see "How to read data quality" below); exit 2 simply means "there are findings" | Not an error by itself. Review jumps for your own holdings before trusting a SELL. |
| 8 | V1 parity test **(D6)**: `python -m pytest tests/test_v1_parity.py -v -rs` | `PASSED` (not `SKIPPED`) | See "V1 parity test" below. |
| 9 | First real backtests **(D7, D18-D22)**: `python run.py backtest n500_momentum_v1_base`, then `n500_momentum_v2_wider`, `n500_momentum_v3_regime` | `Backtest '...' (next_open fills): N rebalances, ...`, `Raw results written to runs/...`, `Report:` and `Excel:` paths | `Error: the price store is empty` -> step 5. `Note:` lines list data problems (missing symbols, short history); read them. |
| 10 | `python run.py compare <runV1> <runV2> <runV3>` **(D10)** (run folder names are printed by each backtest, or `ls runs`) | `comparison.html` and `comparison.xlsx` | Check the three folder names exist under `runs/`. |
| 11 | Review the reports **(D9, D11, D12)**: open `runs/<run>/report.html` in a browser, ideally with Wi-Fi off | five charts render, tables scroll, strategy rules and the "Original prompt" link show, KPIs look sane | A blank page or missing charts: report a bug with the run folder; it should work fully offline. |
| 12 | Holdings and alerts **(D14-D17)**: `python run.py holdings init <strategy>`, then `suggest <strategy> --notify email,telegram --dry-run` | a suggestion table; the dry run prints what would be sent and names any missing variables | Section 7 explains the variables; section 9 the errors. |

### How to read `data quality`

`python run.py data quality [--jump-threshold 0.40] [--stale-days 7]` checks every stored symbol. Findings:

* **jump**: a one-day close-to-close move bigger than the threshold (default 40%). The stored `close` is the
  **raw** traded close, **not adjusted for splits or bonus issues**, so a genuine split (for example 1:5) shows as
  an 80% "drop". The finding also says whether `adj_close` (Yahoo's adjusted close) jumped too:
  *close jumped, adj_close did not* = a split/bonus, expected; *both jumped* = a real crash or a bad tick, look
  at it. **Split jumps matter**: the strategies use raw `close`, so a split in a stock you hold looks like a crash
  to the stop-loss and to the momentum score. Before you act on a SELL, check whether that symbol has a jump
  finding, and after a split edit your holdings (quantity and entry price) by hand.
* **gap**: trading days of the reference calendar (the index `^CRSLDX` if stored) missing between a symbol's
  first and last date. A few gaps on thinly traded ETFs are normal; many gaps on a big stock mean a bad download.
* **stale**: the symbol's last date is more than 7 days behind the newest date in the store (delisted, renamed
  ticker, or Yahoo stopped serving it). Stale symbols quietly drop out of rankings.
* **duplicate_dates** and **non_positive** (zero/negative prices): should not occur; if they do, re-download that
  symbol or fix the imported file.

Recently listed ETFs have short histories (a strategy needs `min_history`, 262 rows, before it scores a symbol)
and some Yahoo tickers return no data at all. Neither is a bug in the framework.

### V1 parity test

Purpose: prove that the refactored engine reproduces the original V1 script's trades and equity on real prices.

```
python -m pytest tests/test_v1_parity.py -v -rs
```

Requirements: `data update` (or `data import`) done, and the stored history must **start before 2019-02-05**
(the default 12-year first run does; if you passed `--start`, make sure it is earlier). The test uses the
V1-equivalent YAML (`tests/fixtures/strategy.yaml`: same-close fills, zero costs, window 2021-11-01 to 2026-11-30)
and the 500 reference symbols from `tests/reference/`. It compares every trade (symbol, entry date, exit date,
exit reason must match; quantity and prices within 0.1%), the per-rebalance portfolio value, cash and holdings count,
and the final value. Tuning variables (all optional): `PARITY_MAX_TRADE_MISMATCH` (default 0),
`PARITY_VALUE_RTOL` (default 0.001), `PARITY_MIN_COVERAGE` (default 0.98); for example
`PARITY_VALUE_RTOL=0.002 python -m pytest tests/test_v1_parity.py -v -rs` (Windows PowerShell:
`$env:PARITY_VALUE_RTOL="0.002"` first).

* `SKIPPED` with a message = the store holds none (or too few) of the reference symbols; run `data update`.
* `FAILED`: likely causes, most common first: prices downloaded at a different date than V1 used (Yahoo revises
  history after corporate actions); some of the 500 reference stocks missing from the store (check `data status`
  and the failing message); a mismatch of one or two trades is borderline and can be accepted by raising
  `PARITY_MAX_TRADE_MISMATCH` after you have looked at the trades. Do not trust real backtests until you understand
  the difference.

---

## 5. Everything deferred to the other system

These were written and unit-tested offline but could not be run against real data or the internet where the
framework was built. Each row has the command that verifies it.

| ID | From | What still has to be verified | Command / how |
|---|---|---|---|
| D1 | Sub-Task 1 | NSE, NSE archives and Yahoo Finance are reachable from the new system | `python run.py doctor --network` |
| D2 | Sub-Task 2 | Real `data update`: the Nifty 500 list downloads and a dated snapshot appears in `data/universe/`, all batches finish, `^CRSLDX` is stored. The downloader code (`YFinanceFetcher`, `NseUniverseFetcher`) never ran against the real services and the yfinance column handling was only tested on synthetic frames, so check it against the installed yfinance version | `python run.py data update`, then `ls data/universe` and `python run.py data status` |
| D3 | Sub-Task 2 | Store size and span: about 500 stocks + 54 ETFs + the index, roughly 12 years | `python run.py data status` |
| D4 | Sub-Task 2 | Real data quality: review the jump list (splits and bonuses), gaps, stale symbols, short ETF histories, tickers with no data | `python run.py data quality` |
| D5 | Sub-Task 2 | A few stored `close` values agree with the V1 output (early sanity check before the full parity test) | `python -c "from core.data.store import PriceStore; print(PriceStore().read('RELIANCE').tail())"` and compare with `tests/reference/N500_Momentum_V1_Results.xlsx` (or `N500_Momentum_V1_Output/`) |
| D6 | Sub-Tasks 3, 4, 5 | V1 parity: blocks, engine and backtest reproduce the original V1 trades and equity on real prices (no block was ever run on real data) | `python -m pytest tests/test_v1_parity.py -v -rs` |
| D7 | Sub-Task 5 | Speed of a multi-year Nifty 500 backtest (never timed; if slow, the cost is in the per-stock scoring loops, not the fill logic) | `time python run.py backtest n500_momentum_v1_base` (Windows: `Measure-Command { python run.py backtest n500_momentum_v1_base }`) |
| D8 | Sub-Task 5 | Backtest data notes on real data: symbols loaded, warm-up rows, any "Note:" lines; `run_meta.json` records them | read the `Note:` lines printed by `backtest` and `runs/<run>/run_meta.json` |
| D9 | Sub-Task 6 | Open a real `report.html` in a browser with the network off: all 5 charts render, BEAR shading on a V3-style run, tables scroll, and the KPIs (CAGR, MaxDD, Sharpe, Sortino, Calmar, volatility, monthly win rate) agree closely with the V1 report/workbook when run with same-close fills and zero costs | `python run.py backtest n500_momentum_v1_base --fill same_close --open`, then compare with `N500_Momentum_V1_Report.html` / the Results workbook |
| D10 | Sub-Task 6 | `report <run>` and `compare <run1> <run2>` on real runs; the comparison curves and table look right | `python run.py report <run>` and `python run.py compare <run1> <run2> --open` |
| D11 | Sub-Task 6 | HTML size and load time of a real 10-year run with hundreds of trades (expect a few MB above the plotly bundle) | `ls -lh runs/*/report.html` |
| D12 | Sub-Task 6 / 8 | `strategy.md` is embedded and the relative link to `prompt.html` resolves in a real report (the link only works while the folder layout is unchanged) | open the report, check the strategy-rules section and "Original prompt" link |
| D13 | Sub-Task 7 | A real email send (Gmail-style app password, port 587 vs 465) | `python run.py suggest <strategy> --notify email --dry-run`, then without `--dry-run` |
| D14 | Sub-Task 7 | A real Telegram send (bot token and chat id correct) | `python run.py suggest <strategy> --notify telegram --dry-run`, then without `--dry-run` |
| D15 | Sub-Task 7 | `suggest` on real data: `holdings init`, enter real positions, `suggest`, check stops and ranks look right, then `record` the real fills | section 6 |
| D16 | Sub-Task 7 | Suggest-equivalence on real data: `suggest --as-of <past signal date>` gives the same trades as the real backtest on that date | `python run.py holdings init <strategy> --holdings holdings/check.csv`, run `backtest <strategy>`, take the first `signal_date` in `runs/<run>/snapshots.csv`, then `python run.py suggest <strategy> --holdings holdings/check.csv --as-of <that date>`: symbols, actions, reasons and ranks must equal that snapshot's entries (quantities too when costs are zero) |
| D17 | Sub-Task 8 | All six strategies validate and run on real data; V1/V2/V3 compared in one report | `strategy validate <name>`, `backtest <name>` for each, `compare` |
| D18 | Sub-Task 8 | V3 BEAR-period behaviour: in BEAR rows of `snapshots.csv` the strategy sells everything with reason `Regime` and buys nothing; the report shades those periods | `python run.py backtest n500_momentum_v3_regime`, inspect `runs/<run>/snapshots.csv` (column `regime`) |
| D19 | Sub-Task 8 | Weekly and bi-weekly example strategies on real data (they are examples, not validated), with real costs filled in | `python run.py backtest n500_momentum_v3_weekly` / `..._biweekly` |
| D20 | Sub-Task 8 | ETF history check: which ETFs have fewer than 262 rows (shown as data notes) | `python run.py backtest etf_momentum` |
| D21 | Sub-Task 8 | Fill in your real cost values (they are **zero** by design until you do): `costs:` in each `strategy.yaml` | edit the YAML, see `docs/STRATEGY_FORMAT.md`, re-run the backtests |
| D22 | Sub-Task 9 | Scheduling in the scheduler's own environment (environment variables visible, correct paths, correct time zone) | run the scheduled job once by hand with `--dry-run`, then let it fire once and read the log |
| D23 | Sub-Task 9 | `selftest` and the full test suite on the new system | `python run.py selftest` and `python -m pytest tests -q` (the parity test shows `skipped` until data exists) |

Known gaps that are **not** testable by a command (features not built; see section 8): daily stop checking between
rebalance dates, and the ETF "no substitution" rule of the original ETF script. The report's Excel `Universe` sheet is
only written when a universe frame is passed in; it is not written for the named `nifty500` universe.

---

## 6. Daily, weekly and bi-weekly routine

For each live strategy, on the evening of its signal day (after the market closes and the data provider has the
day's bar):

```
python run.py data update
python run.py suggest <strategy> --notify email,telegram
# next morning: place the orders with your broker, then tell the tool what really happened:
python run.py record <strategy> --fills fills.csv
```

* Open `runs/suggest_<strategy>_<date>_<time>/suggestion.html` (also `suggestion.txt`, `suggestions.csv`, `meta.json`).
  Each row is BUY, SELL or HOLD with quantity, reference price, rank and reason (stop, trail, regime, rotation, new
  entry), plus the stop levels of held stocks, regime, cash, estimated costs and the next scheduled signal date.
* With `next_open` strategies (all bundled ones) the quantities are based on the signal-day close, and the order
  is meant for the **next trading day's open**. Real fills will differ; that is why you `record` the real ones.
* Only `suggest` reads your holdings; **`suggest` never changes them**. Only `record` (and you, by editing the
  files) change holdings.

### Holdings files

`python run.py holdings init <strategy> [--cash 500000] [--holdings path.csv] [--force]` creates, in `holdings/`:

| File | Content |
|---|---|
| `<strategy>.csv` | one row per open position: `symbol,quantity,entry_price,entry_date,peak_price,notes` (date `YYYY-MM-DD`; `peak_price` = highest close since entry, start with the entry price) |
| `<strategy>_cash.json` | `{"cash": 1000000.0, ...}` cash available, default = the strategy's `initial_capital` |
| `<strategy>_journal.csv` | audit log of everything `record` applied (also the memory that refuses duplicates) |
| `backups/` | timestamped copies made before every overwrite |

`init` refuses to overwrite existing files (use `--force`; a backup is kept). If you already own shares, edit the
CSV and the cash file by hand once; `python run.py holdings show <strategy>` prints them back. These files are
personal and git-ignored.

### fills.csv (what you really executed)

```
symbol,side,quantity,price,date,fees
RELIANCE,BUY,10,2450.50,2025-03-03,22.10
TCS,SELL,5,3890.00,2025-03-03,17.50
```

`side` is BUY or SELL (any case), `quantity` a positive whole number, `price` per share, `date` the execution day
`YYYY-MM-DD`, `fees` optional total charges of that fill (default 0). Rules: SELLs on a date are applied before BUYs;
a BUY opens a position (or tops up an existing one at an averaged entry price, with a warning); a partial SELL keeps
the entry price/date. Cash moves by `-(qty*price+fees)` for a BUY and `+(qty*price-fees)` for a SELL.
Nothing is written if any row is invalid (selling shares you do not hold, selling more than held, buying more than your
cash). Useful options: `--dry-run` shows the result and writes nothing; `--force` applies what is possible and also
allows re-recording a file; `python run.py record <strategy> --accept-suggestion <suggestion folder> --fill-date
YYYY-MM-DD [--prices prices.csv] [--yes]` applies a saved suggestion at its suggested quantities (`prices.csv` is
`symbol,price` for the prices you really got; others use the suggestion's reference price, with a warning).
**Idempotency:** applying the same fills file twice is refused (`Refused: ... already recorded`) because a
SHA-256 of the file is kept in the journal; it protects you from double-booking.

### Exit codes

| Code | Meaning | Commands |
|---|---|---|
| 0 | OK | all |
| 1 | Error or refusal: empty store ("run data update first"), missing/invalid holdings or cash file, unknown strategy, refused fills, failed alert, `doctor` FAIL, `selftest` FAIL | all |
| 2 | Ran, but with warnings: `suggest` (stale data, off-schedule/preview, same-close parity setting, data-quality flags), `record` (for example a top-up), `data update` (some batches failed), `data quality` (findings), invalid strategy YAML in `strategy validate`/`backtest`/`suggest` | several |

Cron and Task Scheduler record the exit code; treat 1 as "look at the log now" and 2 as "read the warnings".

### Stale data and off-schedule days: what `suggest` does today

* **Stale data** (the newest stored trading day is older than the previous business day): the suggestion is still
  computed and saved, prefixed with a `STALE DATA` warning, exit code 2, and **alerts are not sent** (you see
  `Alerts NOT sent: the data is stale`) unless you pass `--allow-stale`. Fix: run `data update` and re-run.
  (A holiday on the previous business day can also show as stale; check the date and decide.)
* **Off-schedule day** (the date is not a scheduled signal date for the strategy): the suggestion is still
  computed, saved and printed with an `OFF-SCHEDULE / PREVIEW` warning, exit code 2, and alerts **are** sent,
  because they are not blocked. Treat it as a preview, not a rebalance. That is noisy if a job runs more often
  than the strategy trades, which is why `--only-on-schedule` exists:
* **`--only-on-schedule`** (added for cron): if the day is not a scheduled signal date, `suggest` prints one line
  (`Not a rebalance day for <strategy>: ... Next scheduled signal: <date>. Nothing saved, no alerts sent.`),
  saves nothing, sends nothing and exits **0**. On a scheduled day it behaves exactly as without the flag. It never
  hides **stale data**: a stale run is processed and warned about as usual, so a broken data job stays visible.
* **How "scheduled" is decided:** the newest stored bar counts as a signal day for a weekly schedule, and for the
  "on" weeks of a bi-weekly schedule, because the coming Friday cannot be told apart from a holiday Friday (when a
  Friday is a holiday the previous trading day is the signal date). So for weekly/bi-weekly strategies, **run the job
  on the signal weekday** (Friday in the bundled examples) in the evening; a run on, say, Wednesday of a weekly
  strategy is also treated as a signal day. Monthly strategies signal on the first trading day of the month, so a
  daily job with `--only-on-schedule` is quiet on all other days. The check looks at the newest stored bar, not at
  the wall clock: if the job also fires on an exchange holiday, it sees the previous trading day's bar again and
  can repeat that day's suggestion (and alert). Order the data update first and ignore a repeated alert, or run the
  job only on the days you want.

---

## 7. Scheduling

`suggest` needs fresh data, so every job does `data update` first. Put the credentials in a private file **outside**
the project, never in the project folder. Example `~/.trading_env` (mode `chmod 600`; the values below are
placeholders):

```
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=you@example.com
SMTP_PASSWORD=your-16-character-app-password
ALERT_EMAIL_FROM=you@example.com
ALERT_EMAIL_TO=you@example.com
TELEGRAM_BOT_TOKEN=123456:ABC-your-token
TELEGRAM_CHAT_ID=123456789
```

Variables: email needs `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_EMAIL_FROM`, `ALERT_EMAIL_TO` (several
recipients separated by commas) and optionally `SMTP_PORT` (default 587 = STARTTLS; 465 = SSL); Telegram needs
`TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. Missing variables mean that channel is skipped and the message names
the variables (never the values). `python run.py doctor` shows which are set. Passwords and tokens are masked in
every error message and are never written to any output file.

Interactive use: `export SMTP_HOST=...` in the shell (or set `$env:SMTP_HOST` in PowerShell), or `set -a; . ~/.trading_env; set +a`.

**Gmail app password (short):** a Gmail account with 2-Step Verification turned on can create an "app password" in
the Google Account security settings: a 16-character password that works for one app and can be revoked
separately. Use it as `SMTP_PASSWORD` (your normal password will not work), with `SMTP_HOST=smtp.gmail.com`,
`SMTP_USER` = the full address, port 587 (or 465).

**Telegram bot (short):** in Telegram, chat with `@BotFather`, send `/newbot`, choose a name; it replies with a bot
token (`TELEGRAM_BOT_TOKEN`). Send any message to your new bot (a bot cannot message you first). Then open
`https://api.telegram.org/bot<TOKEN>/getUpdates` with your token in place of `<TOKEN>` (browser or `curl`, on your
own machine only: the URL contains the token) and read `"chat":{"id": ...}`; that number is `TELEGRAM_CHAT_ID`
(a group's id is negative). Never paste the token into chat, tickets or the repository.

### A wrapper script outside the project (macOS / Linux)

Save as `~/tf_suggest.sh`, `chmod 700 ~/tf_suggest.sh`. It loads the variables, updates data, runs `suggest`, and
logs everything:

```sh
#!/bin/sh
# usage: tf_suggest.sh <strategy>      (lives OUTSIDE the project; holds no secrets itself)
set -a; . "$HOME/.trading_env"; set +a
cd "$HOME/trading_framework" || exit 1
mkdir -p "$HOME/trading_logs"
{
  date
  .venv/bin/python run.py data update || echo "data update exit code $?"
  .venv/bin/python run.py suggest "$1" --notify email,telegram --only-on-schedule
  echo "suggest exit code $?"
} >> "$HOME/trading_logs/$1.log" 2>&1
```

### cron (macOS / Linux): `crontab -e`

Times are the machine's local time zone (NSE closes at 15:30 IST; allow time for the data to appear).

```
# Weekly strategy: every Friday 19:30
30 19 * * 5  $HOME/tf_suggest.sh n500_momentum_v3_weekly

# Bi-weekly strategy: cron cannot say "every 2 weeks", so run EVERY Friday and let the strategy decide.
# On the off-week the command prints "Not a rebalance day ..." to the log and exits 0 without alerting.
30 19 * * 5  $HOME/tf_suggest.sh n500_momentum_v3_biweekly

# Monthly strategy: run every weekday evening; it is quiet except on the first trading day of the month
30 19 * * 1-5  $HOME/tf_suggest.sh n500_momentum_v1_base
```

Without `--only-on-schedule`, an off-week Friday would run, save a preview folder, send an `OFF-SCHEDULE / PREVIEW`
alert and exit 2. The "on" Fridays of a bi-weekly strategy come from its `schedule.anchor` date in
`strategy.yaml`, so the cycle is stable whatever day you start. Cron does not run jobs missed while the computer was
off, and it uses a minimal environment (hence the wrapper that loads the variables). If you expect a Friday alert and
none arrives, read `~/trading_logs/<strategy>.log` first: stale data or a failed download blocks alerts by design.

### launchd (macOS)

launchd runs a job missed during sleep when the Mac wakes; cron does not. Save as
`~/Library/LaunchAgents/com.example.tf-suggest.plist` (replace the label and strategy), then
`launchctl load ~/Library/LaunchAgents/com.example.tf-suggest.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.example.tf-suggest</string>
  <key>ProgramArguments</key><array>
    <string>/bin/sh</string><string>-c</string>
    <string>"$HOME/tf_suggest.sh" n500_momentum_v3_biweekly</string>
  </array>
  <key>StartCalendarInterval</key><dict>
    <key>Weekday</key><integer>5</integer>   <!-- 5 = Friday; 0 or 7 = Sunday -->
    <key>Hour</key><integer>19</integer><key>Minute</key><integer>30</integer>
  </dict>
</dict></plist>
```

The credentials stay in `~/.trading_env`, read by the wrapper, so the plist contains no secrets.

### Windows Task Scheduler

1. Put the credentials in your **user** environment variables (Start > "Edit environment variables for your account",
   or in PowerShell once per variable: `setx SMTP_HOST "smtp.gmail.com"`), so they are not in any project file. They
   are readable by your Windows account; use an app password, not your main password. Open a new window afterwards.
2. Save a batch file **outside** the project, for example `%USERPROFILE%\tf_suggest.bat`:
   ```
   @echo off
   cd /d "%USERPROFILE%\trading_framework"
   .venv\Scripts\python.exe run.py data update >> "%USERPROFILE%\tf_log.txt" 2>&1
   .venv\Scripts\python.exe run.py suggest %1 --notify email,telegram --only-on-schedule >> "%USERPROFILE%\tf_log.txt" 2>&1
   ```
3. Task Scheduler > Create Basic Task > name it > Trigger **Weekly**, tick **Friday**, time 19:30 > Action **Start a
   program** > Program: `%USERPROFILE%\tf_suggest.bat`, Arguments: `n500_momentum_v3_biweekly`.
4. Open the task's Properties: tick "Run whether user is logged on or not" if the PC is unattended, and "Run task as
   soon as possible after a scheduled start is missed" if you want catch-up.
5. Right-click the task > Run once to test, and read `tf_log.txt`.

---

## 8. Honest limitations

* **Survivorship bias.** NSE publishes only today's Nifty 500 list. A backtest over past years trades today's
  constituents, so it never sees stocks that were dropped or delisted; results are flattered. Dated list snapshots
  accumulate from your first `data update` onward, which improves future runs only.
* **Same-close vs next-open.** The original scripts filled at the same close that produced the signal, which you
  cannot do in real life. All bundled strategies use `next_open` (signal on the close, fill at the next day's open),
  so their numbers differ from V1/V2/V3. `same_close` exists only for the parity test and `--fill same_close`.
* **Costs are zero by default.** Brokerage, STT, slippage and other charges are all `0.0` until you fill in the
  `costs:` block of each strategy (user decision). Zero-cost results are optimistic, especially for weekly and
  bi-weekly schedules.
* **Stops are checked only on rebalance dates.** There is no daily stop monitoring (as in the original scripts). A
  15% stop on a monthly strategy can be breached by far more before the next signal date. The daily stop check is a
  deferred feature.
* **Raw closes.** Signals use the raw traded `close`, not split-adjusted prices (as V1 did). Splits and bonus
  issues appear as price crashes; see "How to read data quality".
* **yfinance quirks.** Yahoo data is unofficial and can change without notice: column layouts differ between
  yfinance versions, history is revised after corporate actions, some tickers return nothing or are rate-limited,
  prices may arrive late, and index and ETF volumes can be zero. Re-running `data update` heals most transient
  failures; always read `data quality`.
* **No broker integration.** Nothing is ordered for you, holdings are only what you tell it (`record`, or editing
  the files), and the tool cannot see your actual account. If the files disagree with your broker, the
  suggestions are wrong.
* **ETF gap.** The original ETF script keeps a slot empty when a top-6 ETF is below its 200-day average. The framework
  ranks only ETFs that pass the entry filters, so the next-best ETF fills the slot. There is no option for the original
  rule yet. `etf_momentum` also has thin liquidity risk on small ETFs.
* **Examples are not validated.** The weekly and bi-weekly strategies reuse the V3 numbers without re-tuning.
* **Rank is among eligible stocks** (the V1 code's behaviour), whereas the V1/V3 prompt texts say among all scored
  stocks; each `strategy.md` lists its known differences from the original script.
* **Not financial advice.** Backtests do not predict future returns. Taxes, liquidity, price impact and your own
  risk limits are your responsibility. Start with small amounts and paper-trade several cycles first.

---

## 9. Troubleshooting

| Symptom (message) | Cause | What to do |
|---|---|---|
| `Price store is empty (no symbols). Run 'data update' ...` / `Error: the price store is empty (data/)` | No prices yet (new system, or wrong folder) | `python run.py data update`, or `python run.py data import <folder>` (one CSV/Parquet per symbol; the symbol comes from the file name, a trailing `.NS` is dropped). Run from inside `trading_framework/`. |
| `STALE DATA: last stored trading day is ...` and `Alerts NOT sent: the data is stale` | Data not updated since the previous business day (or the download failed) | `python run.py data update`, then re-run `suggest`. `--allow-stale` sends anyway (not recommended). |
| `OFF-SCHEDULE / PREVIEW`, exit 2 | The date is not a scheduled signal date | A preview only. In cron use `--only-on-schedule`. To check an old date use `--as-of YYYY-MM-DD`. |
| `email: missing environment variable(s): ...` / `telegram: missing ...` (channel `skipped`) | Variables not set in the environment that runs the command (cron/Task Scheduler do not see your shell exports) | Set them as in section 7; check with `python run.py doctor`; test with `--notify ... --dry-run`. |
| `email send failed: ...` / `telegram send failed ...` (secrets shown as `***`) | Wrong password or app password, wrong port, blocked network, wrong chat id, you never messaged the bot | Gmail: app password + 2-Step Verification, port 587 or 465. Telegram: message the bot once, re-read the chat id from `getUpdates`. |
| `ImportError: Unable to find a usable engine; tried using: 'pyarrow', 'fastparquet'` or `[FAIL] Package pyarrow` | `pyarrow` missing (pandas needs it for Parquet) | `pip install -r requirements.txt` inside the virtual environment (is it activated?). |
| `Error: cannot build the report (...). Install the requirements first.` | `plotly` or `openpyxl` missing | `pip install -r requirements.txt`. |
| `[FAIL] Python version` | Python older than 3.9 | Install a newer Python and re-create the virtual environment. |
| `Error: Could not download the Nifty 500 list from NSE and no cached copy exists at nifty500_cache.csv ...` | NSE blocks or is unreachable and no earlier list is stored | Retry later or from another network. Workaround: copy a Nifty 500 CSV (columns `Company Name,Industry,Symbol,Series,ISIN Code`) to `data/universe/nifty500_cache.csv`; for a stop-gap use `tests/reference/Nifty500_Constituents.csv` (an older list: survivorship bias). `data update --universe etf` works without the NSE list. If a saved snapshot exists the update continues with it. |
| `Warning: using cached Nifty 500 list` | NSE download failed, the cached copy was used | Fine for now; retry later to refresh. |
| `data update` exits 2, "failed batches/symbols" | Yahoo rate limit or tickers with no data | Re-run `data update` (it resumes); persistent no-data tickers are listed in the summary and `data quality`. If Yahoo keeps failing, `data import` files from another source. |
| `Error: holdings file <name>.csv not found. Create it with 'python run.py holdings init ...'` | No holdings yet | `python run.py holdings init <strategy> [--cash N]`. |
| `Error: cash file ... not found` | Holdings CSV exists but not `<strategy>_cash.json` | Create `{"cash": 100000}` in that file by hand (keeps your positions). `holdings init <strategy> --force` also works but resets the positions file to empty (a backup is kept). |
| `Refused: ... already recorded` (exit 1) | The same fills file (same content) was applied before | Do nothing, it is protecting you. Only if you really mean it: `--force`. |
| `Refused (nothing was written): - SELL ...` | Fills sell something you do not hold or more than you hold, or buy more than your cash | Fix `fills.csv` (or the holdings/cash files), re-run; `--dry-run` shows the result first. |
| `Validation Error: ...` | A strategy YAML key is wrong | The message names the path (for example `exits[1].trailing_stop`); see `docs/STRATEGY_FORMAT.md`; `python run.py blocks` lists block names and parameters. |
| `only N price rows before the first signal date ...; the score needs min_history=262` | Not enough history before the first date | Use a later `start_date`, or load longer history (`data update --start` earlier on a fresh store). |
| V1 parity test `SKIPPED` | No (or too few) reference symbols in the store | Complete `data update` first (history must start before 2019-02-05). |
| `selftest` shows `FAIL` | Broken install or modified code | Fix what the FAIL line says, re-run; `--keep` keeps the temp folder for inspection. |
| On Windows `python3` or `source` not found | Different shell conventions | Use `python`, and `.venv\Scripts\activate`. |

Still stuck: run `python run.py doctor` and `python run.py selftest`, and keep their output together with the run
folder (it never contains secrets) when asking for help.

---

## 10. Command reference

| Command | Purpose | Network |
|---|---|---|
| `python run.py doctor [--network]` | check Python, packages, folders, alert variables (+ connectivity) | only with `--network` |
| `python run.py selftest [--keep]` | offline end-to-end check on synthetic data | never |
| `python run.py data update [--universe nifty500\|etf\|all] [--start YYYY-MM-DD]` | download missing prices | **yes** |
| `python run.py data import <folder>` | load CSV/Parquet price files | no |
| `python run.py data status` | symbols and date range stored | no |
| `python run.py data quality [--jump-threshold 0.40] [--stale-days 7]` | data-quality findings | no |
| `python run.py strategy list` / `strategy validate <name>` | list and validate strategies | no |
| `python run.py blocks` | list rule blocks and parameters | no |
| `python run.py backtest <strategy> [--start D] [--end D] [--fill next_open\|same_close] [--data-dir P] [--open]` | simulate and write `runs/<strategy>_<time>/` with report | no |
| `python run.py report <run>` | rebuild `report.html` and `results.xlsx` of a saved run | no |
| `python run.py compare <run1> <run2> ... [--out DIR] [--open]` | several runs on one chart and table | no |
| `python run.py holdings init <strategy>` / `holdings show <strategy>` | create / print holdings and cash | no |
| `python run.py suggest <strategy> [--as-of D] [--notify email,telegram] [--dry-run] [--allow-stale] [--only-on-schedule] [--open]` | today's BUY/SELL/HOLD list and alerts | only to send alerts |
| `python run.py record <strategy> (--fills F \| --accept-suggestion DIR --fill-date D) [--dry-run] [--force]` | book the trades you really executed | no |

`<strategy>` is a folder name under `strategies/` or a path to a `strategy.yaml`; `<run>` is a run folder path or its
name under `runs/`.
