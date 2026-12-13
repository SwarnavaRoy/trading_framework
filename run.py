#!/usr/bin/env python3
"""Command line entry point for the trading framework.

Commands: doctor, data, strategy, blocks, backtest, report, compare, suggest, holdings, record, selftest.
All are implemented: ``doctor``, ``data`` (update, import, status, quality), ``strategy``, ``blocks``,
``backtest``, ``report``, ``compare``, ``suggest``, ``holdings`` (init, show), ``record`` and ``selftest``.
This script never installs packages. The only commands that use the network
are ``doctor --network`` and ``data update``, and only when you run them.
"""

import argparse
import importlib
import os
import sys
import tempfile

from core import paths

MIN_PYTHON = (3, 9)

# (pip name, import name)
REQUIRED_PACKAGES = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("yfinance", "yfinance"),
    ("pyarrow", "pyarrow"),
    ("pyyaml", "yaml"),
    ("plotly", "plotly"),
    ("openpyxl", "openpyxl"),
    ("requests", "requests"),
    ("pytest", "pytest"),
]
OPTIONAL_PACKAGES = [("duckdb", "duckdb")]

# Notification settings: only the names are checked, values are never printed.
EMAIL_ENV_VARS = [
    "SMTP_HOST",
    "SMTP_PORT",
    "SMTP_USER",
    "SMTP_PASSWORD",
    "ALERT_EMAIL_FROM",
    "ALERT_EMAIL_TO",
]
TELEGRAM_ENV_VARS = ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"]

NETWORK_HOSTS = [
    ("NSE website", "https://www.nseindia.com"),
    ("NSE archives", "https://nsearchives.nseindia.com"),
    ("Yahoo Finance", "https://query1.finance.yahoo.com"),
]
NETWORK_TIMEOUT_SECONDS = 10

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


# ---------------------------------------------------------------- doctor ---

def check_python():
    version = "{}.{}.{}".format(*sys.version_info[:3])
    if sys.version_info[:2] >= MIN_PYTHON:
        return [(PASS, "Python version", version)]
    need = "{}.{}".format(*MIN_PYTHON)
    return [(FAIL, "Python version", "{} found, {}+ required".format(version, need))]


def check_packages():
    results = []
    groups = [(REQUIRED_PACKAGES, FAIL), (OPTIONAL_PACKAGES, WARN)]
    for packages, missing_level in groups:
        for pip_name, import_name in packages:
            label = "Package {}".format(pip_name)
            optional = missing_level == WARN
            try:
                module = importlib.import_module(import_name)
            except Exception as exc:  # missing or broken install
                kind = "optional, " if optional else ""
                detail = "not importable ({}{}); install with: pip install {}".format(
                    kind, type(exc).__name__, pip_name
                )
                results.append((missing_level, label, detail))
                continue
            version = getattr(module, "__version__", "version unknown")
            results.append((PASS, label, str(version)))
    return results


def check_writable(folder):
    label = "Folder {}/".format(folder.name)
    if not folder.is_dir():
        return (FAIL, label, "missing")
    try:
        with tempfile.NamedTemporaryFile(dir=str(folder), prefix=".doctor_"):
            pass
    except OSError as exc:
        return (FAIL, label, "not writable ({})".format(type(exc).__name__))
    return (PASS, label, "writable")


def check_folders():
    return [
        check_writable(paths.data_dir()),
        check_writable(paths.runs_dir()),
        check_writable(paths.holdings_dir()),
    ]


def check_env_group(title, names):
    set_names = [n for n in names if os.environ.get(n)]
    missing = [n for n in names if n not in set_names]
    label = "Notifications: {}".format(title)
    if not missing:
        return (PASS, label, "all set ({})".format(", ".join(names)))
    if not set_names:
        return (WARN, label, "not configured; missing: {}".format(", ".join(missing)))
    return (WARN, label, "partly configured; missing: {}".format(", ".join(missing)))


def check_notifications():
    return [
        check_env_group("email", EMAIL_ENV_VARS),
        check_env_group("Telegram", TELEGRAM_ENV_VARS),
    ]


def check_network():
    """Connectivity test only. Called solely when --network is passed."""
    import urllib.error
    import urllib.request

    results = []
    for name, url in NETWORK_HOSTS:
        label = "Network {}".format(name)
        request = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": "Mozilla/5.0 (doctor)"}
        )
        try:
            with urllib.request.urlopen(request, timeout=NETWORK_TIMEOUT_SECONDS) as resp:
                results.append((PASS, label, "reachable (HTTP {})".format(resp.status)))
        except urllib.error.HTTPError as exc:
            # The server answered, so the host is reachable.
            results.append((PASS, label, "reachable (HTTP {})".format(exc.code)))
        except Exception as exc:
            results.append((FAIL, label, "unreachable ({})".format(type(exc).__name__)))
    return results


def cmd_doctor(args):
    results = []
    results += check_python()
    results += check_packages()
    results += check_folders()
    results += check_notifications()
    if args.network:
        results += check_network()
    else:
        print("(network check skipped; use 'doctor --network' to run it)\n")

    print("Framework root: {}\n".format(paths.root_dir().name + "/"))
    for level, label, detail in results:
        print("[{}] {}: {}".format(level, label, detail))

    fails = sum(1 for r in results if r[0] == FAIL)
    warns = sum(1 for r in results if r[0] == WARN)
    passes = sum(1 for r in results if r[0] == PASS)
    print("\nSummary: {} PASS, {} WARN, {} FAIL".format(passes, warns, fails))
    if fails:
        print("Result: FAIL (fix the FAIL items above)")
        return 1
    print("Result: OK" + (" (with warnings)" if warns else ""))
    return 0


# ---------------------------------------------------------------- data ---
# Data-layer imports are done inside the functions so 'doctor' and the stubs
# keep working even if pandas or pyarrow are missing.

def cmd_data_status(args):
    from core.data.store import PriceStore

    print(PriceStore().status_text())
    return 0


def cmd_data_quality(args):
    from core.data.quality import run_quality
    from core.data.store import PriceStore

    store = PriceStore()
    report = run_quality(
        store, jump_threshold=args.jump_threshold, stale_days=args.stale_days
    )
    print(report.text())
    return 0 if report.ok else 2


def cmd_data_import(args):
    from pathlib import Path

    from core.data.importer import import_folder
    from core.data.store import PriceStore

    try:
        summary = import_folder(Path(args.folder), PriceStore())
    except FileNotFoundError as exc:
        print("Error: {}".format(exc))
        return 1
    print(summary.text())
    return 0


def cmd_data_update(args):
    print("NOTE: 'data update' uses the NETWORK (NSE archive + Yahoo Finance).")
    print("It runs only because you invoked it; nothing else in the framework goes online.\n")

    from core.data import universe as uni
    from core.data.fetch import (
        FetchError,
        NseUniverseFetcher,
        YFinanceFetcher,
    )
    from core.data.store import PriceStore
    from core.data.updater import update_all

    store = PriceStore()
    symbols = []
    if args.universe in ("nifty500", "all"):
        try:
            df = uni.update_nifty500_snapshot(NseUniverseFetcher())
            print("Nifty 500 list: {} symbols (dated snapshot saved)".format(len(df)))
            print(
                "WARNING: survivorship bias - NSE publishes only TODAY's Nifty 500 "
                "list; snapshots accumulate from this first update onward."
            )
        except FetchError as exc:
            print("Error: {}".format(exc))
            df = uni.latest_snapshot()
            if df is None:
                if args.universe == "nifty500":
                    return 1
            else:
                print("Continuing with the latest saved snapshot.")
        symbols += uni.nifty500_symbols(df)
    if args.universe in ("etf", "all"):
        symbols += uni.etf_symbols()
    symbols.append(uni.BENCHMARK_SYMBOL)
    symbols = list(dict.fromkeys(symbols))

    print("Updating {} symbols (incl. benchmark {})...".format(len(symbols), uni.BENCHMARK_SYMBOL))
    summary = update_all(
        YFinanceFetcher(),
        store,
        symbols,
        default_start=args.start,
        pause=1.0,
    )
    print(summary.text())
    print()
    print(store.status_text())
    return 0 if summary.ok else 2


def build_data_parser(sub):
    p = sub.add_parser("data", help="update, import and inspect the local price store")
    dsub = p.add_subparsers(dest="data_command", metavar="<action>")
    dsub.required = True

    u = dsub.add_parser("update", help="download missing prices (USES THE NETWORK)")
    u.add_argument(
        "--universe", choices=["nifty500", "etf", "all"], default="all",
        help="what to update (default: all; the benchmark index is always included)",
    )
    u.add_argument(
        "--start", default=None,
        help="first-run start date YYYY-MM-DD (default: about 12 years back)",
    )
    u.set_defaults(func=cmd_data_update)

    i = dsub.add_parser("import", help="load price CSV/Parquet files from a folder (offline)")
    i.add_argument("folder", help="folder with one CSV/Parquet file per symbol")
    i.set_defaults(func=cmd_data_import)

    s = dsub.add_parser("status", help="show symbol count and date range held (offline)")
    s.set_defaults(func=cmd_data_status)

    q = dsub.add_parser("quality", help="run data-quality checks (offline)")
    q.add_argument("--jump-threshold", type=float, default=0.40,
                   help="flag one-day moves above this fraction (default 0.40)")
    q.add_argument("--stale-days", type=int, default=7,
                   help="flag symbols this many days behind the newest date (default 7)")
    q.set_defaults(func=cmd_data_quality)
    return p


# ------------------------------------------------------------ strategy ---

def cmd_strategy_list(args):
    from core.strategy import list_strategies

    strategies = list_strategies()
    if not strategies:
        print("No strategies found under strategies/ (empty or only .gitkeep).")
        return 0
    print("Available strategies:")
    for name in strategies:
        print(f"  - {name}")
    return 0


def cmd_strategy_validate(args):
    from core.strategy import StrategyValidationError, load_strategy

    try:
        strat = load_strategy(args.name)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    except StrategyValidationError as exc:
        print(f"Validation Error: {exc}")
        return 2

    print(f"Strategy '{strat.name}' is valid.")
    print(f"  Universe:    {strat.universe}")
    print(f"  Schedule:    {strat.schedule.frequency}")
    print(f"  Holdings:    {strat.capital.n_hold} positions ({strat.capital.sizing})")
    print(f"  Score block: {strat.score.name}")
    print(f"  Filters:     {[f.name for f in strat.entry_filters]}")
    print(f"  Regime:      {strat.regime.block if strat.regime else 'None'}")
    print(f"  Exits:       {[e.name for e in strat.exits]}")
    return 0


def blocks_text():
    """Plain-text list of every registered block and its parameters (from ``blocks.describe()``)."""
    from core import blocks

    lines = []
    for kind in blocks.KINDS:
        group = blocks.describe(kind)
        if not group:
            continue
        lines.append("[{}]".format(kind))
        for d in group:
            lines.append("  {}".format(d["name"]))
            lines.append("      {}".format(" ".join(str(d["doc"]).split())))
            if d.get("reason"):
                lines.append("      exit label: {}".format(d["reason"]))
            if not d["params"]:
                lines.append("      (no parameters)")
            for p in d["params"]:
                default = "required" if p["required"] else "default {}".format(p["default"])
                lines.append("      - {} ({}): {}".format(p["name"], default, p["doc"]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def cmd_blocks(args):
    print(blocks_text(), end="")
    return 0


def build_blocks_parser(sub):
    p = sub.add_parser("blocks", help="list the available strategy blocks and their parameters (offline)")
    p.set_defaults(func=cmd_blocks)
    return p


def build_strategy_parser(sub):
    p = sub.add_parser("strategy", help="inspect and validate strategy YAML files (offline)")
    ssub = p.add_subparsers(dest="strategy_command", metavar="<action>")
    ssub.required = True

    l = ssub.add_parser("list", help="list all strategies found in strategies/")
    l.set_defaults(func=cmd_strategy_list)

    v = ssub.add_parser("validate", help="validate a strategy YAML file or strategy name")
    v.add_argument("name", help="strategy name (in strategies/<name>/) or path to strategy.yaml")
    v.set_defaults(func=cmd_strategy_validate)
    return p


# ------------------------------------------------------------ backtest ---

def cmd_backtest(args):
    from datetime import datetime
    from pathlib import Path

    from core.backtest import BacktestError, run_backtest, save_result
    from core.data.store import PriceStore
    from core.pricedata import load_price_data
    from core.strategy import StrategyValidationError, load_strategy

    try:
        strat = load_strategy(args.strategy)
    except FileNotFoundError as exc:
        print("Error: {}".format(exc))
        return 1
    except StrategyValidationError as exc:
        print("Validation Error: {}".format(exc))
        return 2

    store = PriceStore(Path(args.data_dir)) if args.data_dir else PriceStore()
    if not store.symbols():
        print("Error: the price store is empty ({}).".format(store.base.name + "/"))
        print("Run data update first ('python run.py data update', or 'data import <folder>').")
        return 1

    start = args.start or strat.start_date
    end = args.end or strat.end_date
    try:
        data = load_price_data(strat, store=store, start=start, end=end)
        if len(data.closes.columns) == 0:
            print("Error: none of the strategy's universe symbols are in the price store.")
            print("Run data update first ('python run.py data update').")
            return 1
        for note in data.notes:
            print("Note: {}".format(note))
        result = run_backtest(strat, data, start=start, end=end, fill=args.fill)
    except (BacktestError, ValueError) as exc:
        print("Error: {}".format(exc))
        return 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = save_result(
        result, strat, paths.run_dir(strat.name, stamp),
        extra_meta={"data_dir": store.base.name + "/", "data_notes": data.notes,
                    "symbols_loaded": int(len(data.closes.columns))},
    )
    s = result.summary()
    print("Backtest '{}' ({} fills): {} rebalances, {} closed trades, {} open, {} pending actions".format(
        strat.name, result.fill_mode, s["rebalances"], s["closed_trades"],
        s["open_positions"], s["pending_actions"]))
    print("Final value: {:,.0f} (start {:,.0f}); costs paid: {:,.0f}".format(
        s["final_value"], s["initial_capital"], s["total_costs_paid"]))
    for w in result.warnings[:10]:
        print("Warning: {}".format(w))
    if len(result.warnings) > 10:
        print("... {} more warnings in run_meta.json".format(len(result.warnings) - 10))
    print("Raw results written to runs/{}/".format(out.name))
    return _write_report(out, args.open)


def build_backtest_parser(sub):
    p = sub.add_parser("backtest", help="run a strategy backtest on the local price store (offline)")
    p.add_argument("strategy", help="strategy name (strategies/<name>/) or path to strategy.yaml")
    p.add_argument("--start", default=None, help="first signal date YYYY-MM-DD (default: strategy start_date)")
    p.add_argument("--end", default=None, help="last date YYYY-MM-DD (default: strategy end_date, else all data)")
    p.add_argument("--fill", choices=["next_open", "same_close"], default=None,
                   help="fill model (default: from the strategy YAML; same_close is for V1 parity only)")
    p.add_argument("--data-dir", default=None, help="price store folder (default: data/)")
    p.add_argument("--open", action="store_true", help="open report.html in the default browser when done")
    p.set_defaults(func=cmd_backtest)
    return p


# -------------------------------------------------------------- reports ---

def _open_in_browser(path):
    import webbrowser

    try:
        webbrowser.open(path.resolve().as_uri())
    except Exception as exc:  # opening is a convenience only
        print("Could not open a browser: {}".format(exc))


def _write_report(run_dir, open_browser):
    """Build report.html + results.xlsx for a saved run folder and print the paths."""
    from core.report import build_report_from_run

    try:
        out = build_report_from_run(run_dir)
    except ImportError as exc:
        print("Error: cannot build the report ({}). Install the requirements first.".format(exc))
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print("Error: {}".format(exc))
        return 1
    print("Report:  {}".format(out.html_path))
    print("Excel:   {}".format(out.xlsx_path))
    if open_browser:
        _open_in_browser(out.html_path)
    return 0


def cmd_report(args):
    return _write_report(args.run_dir, args.open)


def build_report_parser(sub):
    p = sub.add_parser("report", help="rebuild report.html and results.xlsx from a saved run folder (offline)")
    p.add_argument("run_dir", help="run folder (path, or a folder name under runs/)")
    p.add_argument("--open", action="store_true", help="open report.html in the default browser when done")
    p.set_defaults(func=cmd_report)
    return p


def cmd_compare(args):
    from core.compare import compare_runs

    try:
        out = compare_runs(args.runs, args.out)
    except ImportError as exc:
        print("Error: cannot build the comparison ({}). Install the requirements first.".format(exc))
        return 1
    except (FileNotFoundError, ValueError) as exc:
        print("Error: {}".format(exc))
        return 1
    print("Compared {} runs: {}".format(len(out.labels), ", ".join(out.labels)))
    print("Comparison: {}".format(out.html_path))
    print("Excel:      {}".format(out.xlsx_path))
    if args.open:
        _open_in_browser(out.html_path)
    return 0


def build_compare_parser(sub):
    p = sub.add_parser("compare", help="compare saved runs on one chart and in one table (offline)")
    p.add_argument("runs", nargs="+", help="run folders (paths, or folder names under runs/)")
    p.add_argument("--out", default=None, help="output folder (default: runs/compare_<timestamp>/)")
    p.add_argument("--open", action="store_true", help="open comparison.html in the default browser when done")
    p.set_defaults(func=cmd_compare)
    return p


# ------------------------------------------------------------- suggest ---
# Exit codes of suggest: 0 ok, 1 error (no data, no holdings, bad input, a failed alert),
# 2 ran but with warnings (stale data, off-schedule / preview, same_close parity setting, ...).

def _load_strategy_or_report(name):
    from core.strategy import StrategyValidationError, load_strategy

    try:
        return load_strategy(name), 0
    except FileNotFoundError as exc:
        print("Error: {}".format(exc))
        return None, 1
    except StrategyValidationError as exc:
        print("Validation Error: {}".format(exc))
        return None, 2


def cmd_suggest(args):
    from pathlib import Path

    from core import holdings as hld
    from core import notify as ntf
    from core.data.store import PriceStore
    from core.pricedata import load_price_data
    from core.suggest import SuggestError, suggest

    strat, code = _load_strategy_or_report(args.strategy)
    if strat is None:
        return code

    store = PriceStore(Path(args.data_dir)) if args.data_dir else PriceStore()
    if not store.symbols():
        print("Error: the price store is empty ({}).".format(store.base.name + "/"))
        print("Run data update first ('python run.py data update', or 'data import <folder>').")
        return 1

    hpath = hld.resolve_path(strat.name, args.holdings)
    try:
        positions = hld.load_holdings(hpath)
        cash = hld.load_cash(hpath)
    except FileNotFoundError:
        print("Error: holdings file {} not found. Create it with 'python run.py holdings init {}'.".format(
            hpath.name, strat.name))
        return 1
    except hld.HoldingsError as exc:
        print("Error: {}".format(exc))
        return 1
    if cash is None:
        print("Error: cash file {} not found. Create it with 'python run.py holdings init {} --force' "
              "or write {{\"cash\": 100000}} to it.".format(hld.cash_path(hpath).name, strat.name))
        return 1

    channels = [c.strip().lower() for c in (args.notify or "").split(",") if c.strip()]
    bad = [c for c in channels if c not in ("email", "telegram")]
    if bad:
        print("Error: unknown --notify channel(s): {} (use email,telegram)".format(", ".join(bad)))
        return 1

    try:
        data = load_price_data(strat, store=store)
        if len(data.closes.columns) == 0:
            print("Error: none of the strategy's universe symbols are in the price store.")
            print("Run data update first ('python run.py data update').")
            return 1
        for note in data.notes:
            print("Note: {}".format(note))
        report = suggest(strat, data, positions, cash, as_of=args.as_of, store=store)
    except (SuggestError, ValueError) as exc:
        print("Error: {}".format(exc))
        return 1

    if args.only_on_schedule and report.off_schedule and not report.stale:
        print("Not a rebalance day for {}: {} is not a scheduled signal date ({}). Next scheduled signal: {}. "
              "Nothing saved, no alerts sent.".format(
                  strat.name, report.as_of.date(), report.schedule_text,
                  report.next_signal.date() if report.next_signal is not None else "n/a"))
        return 0

    report.save()
    print(report.to_text())

    code = report.exit_code
    if channels:
        print()
        if report.stale and not args.allow_stale and not args.dry_run:
            print("Alerts NOT sent: the data is stale. Update the data, or pass --allow-stale to send anyway.")
        else:
            results = ntf.notify(report, channels=channels, dry_run=args.dry_run)
            print("Alerts{}:".format(" (dry run)" if args.dry_run else ""))
            print(ntf.results_text(results))
            if any(r.status == "failed" for r in results):
                code = 1
    if args.open:
        _open_in_browser(report.report_dir / "suggestion.html")
    return code


def build_suggest_parser(sub):
    p = sub.add_parser("suggest", help="suggest BUY/SELL/HOLD trades from your holdings and the latest data (offline)")
    p.add_argument("strategy", help="strategy name (strategies/<name>/) or path to strategy.yaml")
    p.add_argument("--as-of", default=None, help="signal date YYYY-MM-DD (default: last stored trading day; "
                                                 "an earlier date is a historical check)")
    p.add_argument("--data-dir", default=None, help="price store folder (default: data/)")
    p.add_argument("--holdings", default=None, help="holdings CSV (default: holdings/<strategy>.csv; the cash file "
                                                    "<name>_cash.json sits next to it)")
    p.add_argument("--notify", default=None, help="comma list of alert channels: email, telegram "
                                                  "(credentials from environment variables)")
    p.add_argument("--dry-run", action="store_true", help="with --notify: print what would be sent, send nothing")
    p.add_argument("--allow-stale", action="store_true", help="send alerts even when the data is stale")
    p.add_argument("--only-on-schedule", action="store_true",
                   help="for cron: on a day that is not a scheduled signal date print one line, save nothing, "
                        "send no alert and exit 0 (stale data is never silenced)")
    p.add_argument("--open", action="store_true", help="open suggestion.html in the default browser when done")
    p.set_defaults(func=cmd_suggest)
    return p


# ------------------------------------------------------------ holdings ---

def cmd_holdings_init(args):
    from core import holdings as hld

    strat, code = _load_strategy_or_report(args.strategy)
    if strat is None:
        return code
    try:
        target = hld.init_holdings(strat, path=args.holdings, cash=args.cash, force=args.force)
    except hld.HoldingsError as exc:
        print("Error: {}".format(exc))
        return 1
    print("Created {} and {} (starting cash {:,.2f}).".format(
        target.name, hld.cash_path(target).name, hld.load_cash(target)))
    print("Edit them if your real positions or cash differ; one row per position in the CSV.")
    return 0


def cmd_holdings_show(args):
    from core import holdings as hld

    strat, code = _load_strategy_or_report(args.strategy)
    if strat is None:
        return code
    hpath = hld.resolve_path(strat.name, args.holdings)
    try:
        positions = hld.load_holdings(hpath)
        cash = hld.load_cash(hpath)
    except FileNotFoundError:
        print("Error: holdings file {} not found. Create it with 'python run.py holdings init {}'.".format(
            hpath.name, strat.name))
        return 1
    except hld.HoldingsError as exc:
        print("Error: {}".format(exc))
        return 1
    print("Holdings for {} ({})".format(strat.name, hpath.name))
    print(hld.holdings_summary(positions, cash))
    return 0


def build_holdings_parser(sub):
    p = sub.add_parser("holdings", help="create and inspect your holdings + cash files (offline)")
    hsub = p.add_subparsers(dest="holdings_command", metavar="<action>")
    hsub.required = True

    i = hsub.add_parser("init", help="create an empty holdings file with starting cash")
    i.add_argument("strategy")
    i.add_argument("--cash", type=float, default=None, help="starting cash (default: strategy initial_capital)")
    i.add_argument("--holdings", default=None, help="holdings CSV path (default: holdings/<strategy>.csv)")
    i.add_argument("--force", action="store_true", help="overwrite existing files (a backup is kept)")
    i.set_defaults(func=cmd_holdings_init)

    s = hsub.add_parser("show", help="print positions (at entry prices) and cash")
    s.add_argument("strategy")
    s.add_argument("--holdings", default=None, help="holdings CSV path (default: holdings/<strategy>.csv)")
    s.set_defaults(func=cmd_holdings_show)
    return p


# -------------------------------------------------------------- record ---

def cmd_record(args):
    from pathlib import Path

    from core import holdings as hld
    from core import record as rec

    strat, code = _load_strategy_or_report(args.strategy)
    if strat is None:
        return code
    hpath = hld.resolve_path(strat.name, args.holdings)
    try:
        if args.fills:
            fills, digest = rec.load_fills(args.fills)
            source, extra = "fills:" + Path(args.fills).name, []
        else:
            if not args.fill_date:
                print("Error: --accept-suggestion needs --fill-date YYYY-MM-DD (the day you executed the orders).")
                return 1
            fills, digest, extra = rec.fills_from_suggestion(args.accept_suggestion, args.fill_date, args.prices)
            source = "suggestion:" + Path(args.accept_suggestion).name
        if args.accept_suggestion and not (args.dry_run or args.yes):
            preview = rec.record_trades(strat.name, fills, hpath, source, digest, force=args.force,
                                        dry_run=True, extra_warnings=extra)
            print(preview.text())
            try:
                answer = input("Apply these fills to the holdings? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("Aborted; nothing written.")
                return 1
        result = rec.record_trades(strat.name, fills, hpath, source, digest, force=args.force,
                                   dry_run=args.dry_run, extra_warnings=extra)
    except FileNotFoundError as exc:
        print("Error: {}".format(exc))
        return 1
    except rec.AlreadyRecorded as exc:
        print("Refused: {}".format(exc))
        return 1
    except rec.RecordError as exc:
        print("Refused (nothing was written):")
        for msg in exc.errors:
            print("  - {}".format(msg))
        print("Fix the fills file, or use --force to apply what is possible.")
        return 1
    except hld.HoldingsError as exc:
        print("Error: {}".format(exc))
        return 1
    print(result.text())
    if not args.dry_run:
        print("Journal: {} ({} line(s) appended); holdings and cash updated, old files backed up.".format(
            hld.journal_path(hpath).name, result.journal_lines))
    return 2 if result.warnings else 0


def build_record_parser(sub):
    p = sub.add_parser("record", help="record the trades you actually executed into holdings + cash (offline)")
    p.add_argument("strategy")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fills", default=None, help="fills CSV: symbol,side,quantity,price,date[,fees]")
    src.add_argument("--accept-suggestion", default=None, metavar="DIR",
                     help="apply a saved suggestion folder at the suggested quantities")
    p.add_argument("--fill-date", default=None, help="execution date YYYY-MM-DD (with --accept-suggestion)")
    p.add_argument("--prices", default=None, help="CSV symbol,price with the prices you really got (with --accept-suggestion)")
    p.add_argument("--holdings", default=None, help="holdings CSV path (default: holdings/<strategy>.csv)")
    p.add_argument("--force", action="store_true", help="apply even if already recorded or not fully valid (see docs)")
    p.add_argument("--dry-run", action="store_true", help="validate and show the result, write nothing")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt of --accept-suggestion")
    p.set_defaults(func=cmd_record)
    return p


# ------------------------------------------------------------- selftest ---

def cmd_selftest(args):
    from core.selftest import run_selftest

    result = run_selftest(keep=args.keep)
    return 0 if result.ok else 1


def build_selftest_parser(sub):
    p = sub.add_parser("selftest", help="offline end-to-end check on synthetic data, no network (exit 0 = PASS)")
    p.add_argument("--keep", action="store_true", help="keep the temporary folder and print its location")
    p.set_defaults(func=cmd_selftest)
    return p


# ------------------------------------------------------------------ CLI ---

def build_parser():
    parser = argparse.ArgumentParser(
        prog="run.py", description="NSE trading framework: backtest and trade suggestions."
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    p = sub.add_parser("doctor", help="check Python, packages, folders, notifications")
    p.add_argument(
        "--network",
        action="store_true",
        help="also test connectivity to NSE and Yahoo hosts (no network call without this flag)",
    )
    p.set_defaults(func=cmd_doctor)

    build_data_parser(sub)
    build_strategy_parser(sub)
    build_blocks_parser(sub)
    build_backtest_parser(sub)
    build_report_parser(sub)
    build_compare_parser(sub)
    build_suggest_parser(sub)
    build_holdings_parser(sub)
    build_record_parser(sub)

    build_selftest_parser(sub)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
