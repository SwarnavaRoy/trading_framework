"""Offline end-to-end self-test on deterministic synthetic prices (``python run.py selftest``).

What it does (everything inside a TEMPORARY folder; the real ``data/``, ``runs/`` and ``holdings/``
are never written, and check 10 proves it):

 1. price store: write synthetic OHLCV, read it back with ``get_prices`` (open/close/warm-up)
 2. data quality: clean synthetic data gives no issues, an injected bad tick IS caught
 3. strategy folder: write a small built-in strategy into a temp ``strategies/`` folder and load it
 4. bundled strategies: every folder under the real ``strategies/`` validates (read only)
 5. backtest: ``next_open`` fills and NON-ZERO costs, raw results saved
 6. report: ``report.html`` + ``results.xlsx`` exist, the HTML has no external script or link
 7. suggest-equivalence: ``suggest`` reproduces the backtest decision on every signal date
    (exact quantities with zero costs; cost-resized BUYs with costs), final date via the holdings files
 8. holdings + record: init, write/read, ``record_trades`` with a fills file, idempotency refusal
 9. notify: dry run and fake transports for email and Telegram (no real send, secrets masked)
10. the real ``data/``, ``runs/`` and ``holdings/`` folders were not touched
11. zero network attempts: ``socket`` connect / DNS are replaced by a guard for the whole run

The module imports nothing from ``tests/`` and needs no pytest. Credentials in check 9 are obviously fake
strings passed as a dictionary, never read from or written to the environment.
"""

from __future__ import annotations

import math
import re
import shutil
import socket
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core import paths

# --------------------------------------------------------------- scenario ---

SEED = 20240229
START = "2023-01-02"
N_DAYS = 200                      # 40 weeks: the last bar is a Friday, so the final day is a signal day
SYMBOLS = tuple("SYN%02d" % i for i in range(1, 13))
BENCHMARK = "SYNIDX"
STRATEGY_NAME = "selftest_momentum"
FIRST_SIGNAL_BAR = 40             # strategy start_date = this bar of the synthetic calendar

FAKE_ENV = {                      # obviously fake; passed as a dict, never put in os.environ
    "SMTP_HOST": "smtp.invalid",
    "SMTP_PORT": "587",
    "SMTP_USER": "selftest-user",
    "SMTP_PASSWORD": "selftest-password",
    "ALERT_EMAIL_FROM": "from@example.invalid",
    "ALERT_EMAIL_TO": "to@example.invalid",
    "TELEGRAM_BOT_TOKEN": "123456:selftest-token-not-real-xxxxxxxxxx",
    "TELEGRAM_CHAT_ID": "42",
}


def synthetic_prices(n_days: int = N_DAYS, seed: int = SEED, start: str = START) -> Dict[str, pd.DataFrame]:
    """Deterministic OHLCV frames for ``SYMBOLS`` plus the index ``BENCHMARK`` (``numpy.RandomState``).

    The market dips for 30 bars (so a 30-bar-DMA regime filter goes BEAR) and recovers; ``SYN05`` crashes
    about 22% over 8 bars (stop-loss); drifts differ per symbol, so ranks change and rotation happens. No
    one-day move is larger than 15%, so the default data-quality jump threshold (40%) stays quiet.
    """
    rs = np.random.RandomState(seed)
    idx = pd.bdate_range(start, periods=n_days)
    idx.name = "date"
    t = np.arange(n_days)
    mkt = 0.0006 + 0.005 * rs.standard_normal(n_days)
    mkt = mkt - 0.0065 * ((t >= 95) & (t < 125)) + 0.004 * ((t >= 125) & (t < 150)) + 0.0015 * (t >= 150)

    def frame(close: np.ndarray) -> pd.DataFrame:
        open_ = close * (1.0 + 0.004 * rs.standard_normal(n_days))
        high = np.maximum(open_, close) * 1.005
        low = np.minimum(open_, close) * 0.995
        return pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "adj_close": close,
             "volume": np.full(n_days, 100_000.0)},
            index=idx,
        )

    out: Dict[str, pd.DataFrame] = {BENCHMARK: frame(1000.0 * np.cumprod(1.0 + mkt))}
    for i, sym in enumerate(SYMBOLS):
        r = (-0.0008 + 0.0004 * i) + (0.6 + 0.08 * i) * mkt + 0.010 * rs.standard_normal(n_days)
        if sym == "SYN05":
            r[70:78] -= 0.03
        r = np.clip(r, -0.15, 0.15)
        out[sym] = frame((100.0 + 37.0 * i) * np.cumprod(1.0 + r))
    return out


def selftest_strategy_dict(first_signal: str) -> Dict[str, Any]:
    """Small built-in strategy (real blocks, short windows, non-zero costs, regime filter, weekly Friday)."""
    return {
        "name": STRATEGY_NAME,
        "description": "Built-in selftest strategy on synthetic prices (not a real strategy).",
        "universe": list(SYMBOLS),
        "benchmark": BENCHMARK,
        "schedule": {"frequency": "weekly", "weekday": "fri"},
        "execution": {"signal_on": "close", "fill": "next_open"},
        "capital": {"initial_capital": 1_000_000, "n_hold": 4, "sizing": "equal_weight"},
        "score": {"block": "momentum_score",
                  "params": {"lookbacks": [5, 10, 20], "weights": [0.3, 0.4, 0.3], "min_history": 25}},
        "entry_filters": [
            {"block": "near_high_gate", "params": {"lookback": 20, "pct": 0.20}},
            {"block": "dma_gate", "params": {"period": 20}},
        ],
        "regime": {"block": "regime_filter",
                   "params": {"index_symbol": BENCHMARK, "dma_period": 30},
                   "exit_all": True, "skip_entries": True},
        "exits": [
            {"block": "hard_stop", "params": {"sl_pct": 0.10}},
            {"block": "trailing_stop", "params": {"trail_pct": 0.15}},
            {"block": "rank_rotation", "params": {"rank_exit": 6}},
        ],
        "costs": {"brokerage_pct": 0.0003, "stt_pct": 0.001, "slippage_pct": 0.0005, "other_pct": 0.0001},
        "cash_rate": 0.05,
        "start_date": first_signal,
    }


STRATEGY_MD = """# selftest_momentum

Built-in strategy used only by `python run.py selftest`. It trades 12 synthetic symbols weekly (Friday
signal, next-open fill) with small non-zero costs. It is not a real strategy.
"""


# ---------------------------------------------------------- network guard ---

class NetworkBlocked(OSError):
    """Raised by the guard when something tries to open a network connection or resolve a host."""


class NetworkGuard:
    """Context manager: ``socket.socket.connect/connect_ex``, ``socket.getaddrinfo/gethostbyname`` and
    ``socket.create_connection`` raise ``NetworkBlocked`` and every attempt is recorded in ``attempts``."""

    def __init__(self) -> None:
        self.attempts: List[str] = []
        self._saved: List[Tuple[Any, str, Any]] = []

    def _blocker(self, label: str, address_arg: int) -> Callable[..., Any]:
        def blocked(*args: Any, **kwargs: Any) -> Any:
            target = args[address_arg] if len(args) > address_arg else kwargs.get("address", "?")
            self.attempts.append("{} {!r}".format(label, target))
            raise NetworkBlocked("network access is blocked during selftest ({} {!r})".format(label, target))

        return blocked

    def __enter__(self) -> "NetworkGuard":
        patches = [
            (socket.socket, "connect", self._blocker("connect", 1)),
            (socket.socket, "connect_ex", self._blocker("connect_ex", 1)),
            (socket, "getaddrinfo", self._blocker("getaddrinfo", 0)),
            (socket, "gethostbyname", self._blocker("gethostbyname", 0)),
            (socket, "create_connection", self._blocker("create_connection", 0)),
        ]
        for owner, name, replacement in patches:
            self._saved.append((owner, name, getattr(owner, name)))
            setattr(owner, name, replacement)
        return self

    def __exit__(self, *exc_info: Any) -> None:
        for owner, name, original in reversed(self._saved):
            setattr(owner, name, original)
        self._saved = []


# ----------------------------------------------------------------- result ---

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


class SelfTestFailure(Exception):
    """A check found something wrong (the message says what)."""


def _expect(condition: Any, message: str) -> None:
    if not condition:
        raise SelfTestFailure(message)


@dataclass
class CheckResult:
    number: int
    name: str
    status: str
    seconds: float
    detail: str = ""

    def line(self, total: int) -> str:
        return "[{:>2}/{}] {:<4}  {:<46} {:>6.2f}s  {}".format(
            self.number, total, self.status, self.name, self.seconds, self.detail).rstrip()


@dataclass
class SelfTestResult:
    checks: List[CheckResult] = field(default_factory=list)
    seconds: float = 0.0
    kept_dir: Optional[Path] = None
    network_attempts: List[str] = field(default_factory=list)

    @property
    def failed(self) -> int:
        return sum(1 for c in self.checks if c.status == FAIL)

    @property
    def passed(self) -> int:
        return sum(1 for c in self.checks if c.status == PASS)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and self.failed == 0

    def summary_line(self) -> str:
        skipped = sum(1 for c in self.checks if c.status == SKIP)
        return "Overall: {} ({} passed, {} failed, {} skipped) in {:.1f}s".format(
            "PASS" if self.ok else "FAIL", self.passed, self.failed, skipped, self.seconds)


class _Ctx:
    """Shared state between checks (later checks need what earlier ones built)."""

    def __init__(self, tmp: Path, guard: NetworkGuard, real_before: Dict[str, Any]) -> None:
        self.tmp = tmp
        self.guard = guard
        self.real_before = real_before
        self.state: Dict[str, Any] = {}

    def need(self, key: str) -> Any:
        if key not in self.state:
            raise SelfTestFailure("not run: needs '{}' from an earlier check that failed".format(key))
        return self.state[key]


# ----------------------------------------------------------------- checks ---

def _universe_closes(store: Any, field_name: str = "close") -> pd.DataFrame:
    return store.get_prices(list(SYMBOLS), field=field_name)


def check_store(c: _Ctx) -> str:
    from core.data.store import PriceStore

    prices = synthetic_prices()
    store = PriceStore(c.tmp / "data")
    for sym, df in prices.items():
        store.write(sym, df, source="selftest")
    _expect(sorted(store.symbols()) == sorted(prices), "stored symbols differ from the written ones")
    closes = _universe_closes(store)
    opens = _universe_closes(store, "open")
    _expect(closes.shape == (N_DAYS, len(SYMBOLS)), "close panel has shape {}".format(closes.shape))
    _expect(not closes.isna().any().any() and not opens.isna().any().any(), "NaN in the stored panels")
    _expect(np.allclose(closes["SYN03"].to_numpy(), prices["SYN03"]["close"].to_numpy()), "close round trip differs")
    _expect(np.allclose(opens["SYN03"].to_numpy(), prices["SYN03"]["open"].to_numpy()), "open round trip differs")
    cal = closes.index
    warm = store.get_prices(["SYN01"], start=cal[50], warmup_bars=10)
    _expect(len(warm) == N_DAYS - 50 + 10, "warm-up rows: expected {}, got {}".format(N_DAYS - 50 + 10, len(warm)))
    c.state.update(store=store, prices=prices, calendar=cal)
    return "{} symbols (+index), {} rows each".format(len(SYMBOLS), N_DAYS)


def check_quality(c: _Ctx) -> str:
    from core.data.quality import run_quality
    from core.data.store import PriceStore

    store = c.need("store")
    report = run_quality(store, index_symbol=BENCHMARK)
    _expect(report.ok, "synthetic data should be clean but has issues: {}".format(report.counts()))
    bad_store = PriceStore(c.tmp / "data_badtick")
    bad = c.need("prices")["SYN01"].copy()
    bad.iloc[100:, bad.columns.get_indexer(["open", "high", "low", "close", "adj_close"])] *= 1.8   # +80% jump
    bad_store.write("BADTICK", bad, source="selftest")
    found = run_quality(bad_store, index_symbol=BENCHMARK)
    _expect(len(found.by_kind("jump")) == 1, "an injected +80% jump was not reported: {}".format(found.counts()))
    return "{} symbols clean; injected jump caught".format(report.symbols_checked)


def check_strategy_folder(c: _Ctx) -> str:
    import yaml

    from core.strategy import load_strategy

    cal = c.need("calendar")
    first = str(cal[FIRST_SIGNAL_BAR].date())
    folder = c.tmp / "strategies" / STRATEGY_NAME
    folder.mkdir(parents=True)
    (folder / "strategy.yaml").write_text(
        yaml.safe_dump(selftest_strategy_dict(first), sort_keys=False), encoding="utf-8")
    (folder / "strategy.md").write_text(STRATEGY_MD, encoding="utf-8")
    strat = load_strategy(STRATEGY_NAME, base=c.tmp / "strategies")
    _expect(strat.name == STRATEGY_NAME and strat.capital.n_hold == 4, "loaded strategy has unexpected fields")
    _expect(strat.execution.fill == "next_open", "fill should be next_open")
    cost = strat.costs
    _expect(cost.brokerage_pct > 0 and cost.stt_pct > 0 and cost.slippage_pct > 0, "test costs should be non-zero")
    _expect(strat.regime is not None and strat.schedule.frequency == "weekly", "regime/schedule not loaded")
    c.state["strategy"] = strat
    return "loaded {}/strategy.yaml: weekly Fri, {} holdings, regime filter".format(STRATEGY_NAME, strat.capital.n_hold)


def check_bundled_strategies(c: _Ctx) -> Tuple[str, str]:
    from core.strategy import load_strategy, list_strategies

    names = list_strategies()
    if not names:
        return SKIP, "no strategies found under strategies/ (was the whole folder copied?)"
    failures = []
    for name in names:
        try:
            load_strategy(name)
        except Exception as exc:  # report every broken strategy, not just the first
            failures.append("{}: {}".format(name, exc))
    _expect(not failures, "; ".join(failures))
    return PASS, "{} bundled strategies validate".format(len(names))


def _run_backtest(c: _Ctx, strat: Any) -> Any:
    from core.backtest import run_backtest
    from core.pricedata import load_price_data

    data = load_price_data(strat, store=c.need("store"))
    return data, run_backtest(strat, data, keep_decisions=True)


def check_backtest(c: _Ctx) -> str:
    from core.backtest import save_result

    strat = c.need("strategy")
    data, res = _run_backtest(c, strat)
    _expect(res.fill_mode == "next_open", "fill mode is {}".format(res.fill_mode))
    _expect(len(res.snapshots) >= 10, "only {} rebalances".format(len(res.snapshots)))
    _expect(len(res.trades) >= 3, "only {} closed trades; the scenario should trade".format(len(res.trades)))
    _expect(float(res.trades["costs_paid"].sum()) > 0, "costs were not charged")
    _expect((res.trades["entry_date"] > res.trades["entry_signal_date"]).all(), "an entry was filled on its signal day")
    _expect(math.isfinite(res.final_value) and res.final_value > 0, "final value is not a positive number")
    _expect(not res.equity_daily.empty, "daily equity is empty")
    actions = {t.action for d in res.decisions for t in d.evaluation.trades}
    _expect({"BUY", "SELL", "HOLD"} <= actions, "scenario did not exercise BUY, SELL and HOLD: {}".format(sorted(actions)))
    regimes = {d.evaluation.regime for d in res.decisions}
    _expect({"BULL", "BEAR"} <= regimes, "scenario did not exercise BULL and BEAR: {}".format(sorted(map(str, regimes))))
    run_dir = save_result(res, strat, c.tmp / "runs" / "selftest_run",
                          extra_meta={"data_notes": data.notes, "symbols_loaded": int(len(data.closes.columns))})
    for name in ("trades.csv", "snapshots.csv", "equity_daily.csv", "strategy.yaml", "run_meta.json"):
        _expect((run_dir / name).is_file(), "{} was not written".format(name))
    c.state.update(data=data, result=res, run_dir=run_dir)
    return "{} rebalances, {} trades, {} costs paid, final {:,.0f}".format(
        len(res.snapshots), len(res.trades), "{:,.0f}".format(float(res.trades["costs_paid"].sum())), res.final_value)


_SCRIPT_BODY = re.compile(r"<script[^>]*>.*?</script>", re.S | re.I)


def html_has_external_references(html: str) -> List[str]:
    """Reasons why ``html`` would need the network (empty list: self-contained). The plotly.js bundle in
    ``<script>`` bodies contains URL strings that are never fetched, so bodies are removed first."""
    problems = []
    if re.search(r"<script[^>]+src\s*=", html, re.I):
        problems.append("<script src=...>")
    markup = _SCRIPT_BODY.sub("<script></script>", html)
    if re.search(r"<link\b", markup, re.I):
        problems.append("<link>")
    if re.search(r"(src|href|action|poster)\s*=\s*[\"']?\s*(https?:)?//", markup, re.I):
        problems.append("http(s) or protocol-relative src/href")
    if "@import" in markup or re.search(r"url\(\s*[\"']?(https?:)?//", markup, re.I):
        problems.append("CSS @import / external url()")
    return problems


def check_report(c: _Ctx) -> str:
    from core.report import build_report_from_run

    run_dir = c.need("run_dir")
    try:
        out = build_report_from_run(run_dir)
    except ImportError as exc:
        raise SelfTestFailure("cannot build the report: {} (pip install -r requirements.txt)".format(exc))
    for path in (out.html_path, out.xlsx_path):
        _expect(path.is_file() and path.stat().st_size > 1000, "{} missing or empty".format(path.name))
    html = out.html_path.read_text(encoding="utf-8")
    problems = html_has_external_references(html)
    _expect(not problems, "report.html references external resources: {}".format(", ".join(problems)))
    _expect("Backtest Report" in html and "Cost assumptions" in html, "report.html misses expected sections")
    import openpyxl

    book = openpyxl.load_workbook(out.xlsx_path, read_only=True)
    _expect("Closed_Trades" in book.sheetnames, "results.xlsx has no Closed_Trades sheet")
    book.close()
    return "report.html {:.1f} MB (no external script/link), results.xlsx {} sheets".format(
        out.html_path.stat().st_size / 1e6, len(book.sheetnames))


def _trade_key(rows: List[Tuple[Any, ...]]) -> List[Tuple[Any, ...]]:
    return sorted(rows)


def _compare_to_decision(report: Any, decision: Any, exact_qty: bool, label: str) -> None:
    """``report`` (SuggestionReport) must reproduce ``decision`` (backtest) on one signal date."""
    ev = decision.evaluation
    engine_rows = {t.symbol: t for t in ev.trades}
    suggested = {r.symbol: r for r in report.rows}
    extra = set(suggested) - set(engine_rows)
    _expect(not extra, "{}: suggestion has symbols the backtest did not trade: {}".format(label, sorted(extra)))
    missing = set(engine_rows) - set(suggested)
    for sym in missing:
        _expect(engine_rows[sym].action == "BUY" and not exact_qty,
                "{}: suggestion is missing {} {}".format(label, engine_rows[sym].action, sym))
    for sym, row in suggested.items():
        t = engine_rows[sym]
        reason = "Entry" if row.reason == "New entry" else row.reason
        _expect((row.action, reason) == (t.action, t.reason), "{}: {} is {} {} in suggest but {} {} in the backtest".format(
            label, sym, row.action, reason, t.action, t.reason))
        _expect(row.rank == t.rank and math.isclose(row.ref_price, t.ref_price, rel_tol=1e-9),
                "{}: {} rank/reference price differ".format(label, sym))
        if row.action == "BUY" and not exact_qty:
            _expect(1 <= row.qty <= t.qty, "{}: BUY {} qty {} vs engine {}".format(label, sym, row.qty, t.qty))
        else:
            _expect(row.qty == t.qty, "{}: {} {} qty {} vs {}".format(label, row.action, sym, row.qty, t.qty))
    _expect(report.regime == ev.regime, "{}: regime {} vs {}".format(label, report.regime, ev.regime))


def check_suggest_equivalence(c: _Ctx) -> str:
    from core import holdings as hld
    from core.suggest import suggest

    strat = c.need("strategy")
    res = c.need("result")
    data = c.need("data")
    store = c.need("store")
    calendar = c.need("calendar")
    last_day = calendar.max()
    today = last_day + pd.offsets.BDay(1)

    # (a) zero-cost variant: quantities must match the engine exactly on every signal date
    zero = strat.with_overrides({"costs.brokerage_pct": 0.0, "costs.stt_pct": 0.0,
                                 "costs.slippage_pct": 0.0, "costs.other_pct": 0.0})
    _, zres = _run_backtest(c, zero)
    for d in zres.decisions:
        rep = suggest(zero, data, d.holdings_before, d.cash_before, as_of=d.signal_date, today=today)
        _compare_to_decision(rep, d, True, "zero-cost {}".format(d.signal_date.date()))

    # (b) costed strategy: same trades, BUY quantities re-sized with fees and slippage (<= engine quantity)
    for d in res.decisions[:-1]:
        rep = suggest(strat, data, d.holdings_before, d.cash_before, as_of=d.signal_date, today=today)
        _compare_to_decision(rep, d, False, "costed {}".format(d.signal_date.date()))

    # (c) FINAL date, default as-of, holdings and cash through the holdings files
    final = res.decisions[-1]
    _expect(final.signal_date == last_day, "the last signal date {} is not the last data day {}".format(
        final.signal_date.date(), last_day.date()))
    hpath = c.tmp / "holdings_suggest" / (STRATEGY_NAME + ".csv")
    hld.save_holdings(hpath, final.holdings_before)
    hld.save_cash(hpath, final.cash_before)
    rep = suggest(strat, data, hld.load_holdings(hpath), hld.load_cash(hpath), as_of=None, today=today, store=store)
    _compare_to_decision(rep, final, False, "final {}".format(last_day.date()))
    _expect(len(final.holdings_before) > 0 and any(r.action != "HOLD" for r in rep.rows),
            "the final-date scenario is trivial (no positions or no trades); adjust synthetic_prices()")

    _expect(rep.scheduled and not rep.stale and not rep.historical,
            "final suggestion should be on a scheduled, current, non-historical day")
    out = rep.save(c.tmp / "runs")
    for name in ("suggestions.csv", "suggestion.html", "suggestion.txt", "meta.json"):
        _expect((out / name).is_file(), "suggestion output {} missing".format(name))
    _expect(not html_has_external_references(rep.to_html()), "suggestion.html references external resources")
    c.state["suggestion"] = rep
    counts = rep.counts()
    return "{} + {} dates match; final {}: {} BUY, {} SELL, {} HOLD".format(
        len(zres.decisions), len(res.decisions) - 1, last_day.date(), counts["BUY"], counts["SELL"], counts["HOLD"])


def check_holdings_and_record(c: _Ctx) -> str:
    from core import holdings as hld
    from core import record as rec

    strat = c.need("strategy")
    cal = c.need("calendar")
    hpath = c.tmp / "holdings" / (STRATEGY_NAME + ".csv")
    hld.init_holdings(strat, path=hpath, cash=500_000)
    _expect(hld.load_holdings(hpath) == {} and hld.load_cash(hpath) == 500_000.0, "fresh holdings should be empty")
    try:
        hld.init_holdings(strat, path=hpath, cash=1)
    except hld.HoldingsError:
        pass
    else:
        raise SelfTestFailure("init_holdings overwrote existing files without --force")

    d1, d2 = cal[60], cal[61]
    fills_file = c.tmp / "fills.csv"
    fills_file.write_text(
        "symbol,side,quantity,price,date,fees\n"
        "SYN01,BUY,100,250.00,{d1},12.50\n"
        "SYN02,BUY,50,400.00,{d1},10\n"
        "SYN01,SELL,40,260.00,{d2},5\n".format(d1=d1.date(), d2=d2.date()), encoding="utf-8")
    fills, digest = rec.load_fills(fills_file)
    _expect(len(fills) == 3, "expected 3 fills, parsed {}".format(len(fills)))
    result = rec.record_trades(STRATEGY_NAME, fills, hpath, source="fills:fills.csv", source_hash=digest)
    positions = hld.load_holdings(hpath)
    _expect(sorted(positions) == ["SYN01", "SYN02"], "positions after record: {}".format(sorted(positions)))
    _expect(positions["SYN01"].qty == 60 and positions["SYN02"].qty == 50, "quantities after record are wrong")
    _expect(math.isclose(positions["SYN01"].entry_price, 250.0), "entry price of the remaining SYN01 changed")
    expected_cash = 500_000 - (100 * 250 + 12.5) - (50 * 400 + 10) + (40 * 260 - 5)
    _expect(math.isclose(hld.load_cash(hpath), expected_cash, abs_tol=0.01),
            "cash {} != expected {}".format(hld.load_cash(hpath), expected_cash))
    journal = rec.read_journal(hpath)
    _expect(len(journal) == 3 and result.journal_lines == 3, "journal should hold 3 lines, has {}".format(len(journal)))

    before = (hpath.read_bytes(), hld.cash_path(hpath).read_bytes())
    try:
        rec.record_trades(STRATEGY_NAME, fills, hpath, source="fills:fills.csv", source_hash=digest)
    except rec.AlreadyRecorded:
        pass
    else:
        raise SelfTestFailure("re-applying the same fills file was NOT refused")
    after = (hpath.read_bytes(), hld.cash_path(hpath).read_bytes())
    _expect(before == after, "a refused re-apply still changed the holdings or cash file")
    _expect(len(rec.read_journal(hpath)) == 3, "a refused re-apply still wrote journal lines")

    sell_too_much = c.tmp / "oversell.csv"
    sell_too_much.write_text("symbol,side,quantity,price,date\nSYN02,SELL,999,400,{}\n".format(d2.date()), encoding="utf-8")
    bad, bad_digest = rec.load_fills(sell_too_much)
    try:
        rec.record_trades(STRATEGY_NAME, bad, hpath, source="fills:oversell.csv", source_hash=bad_digest)
    except rec.RecordError:
        pass
    else:
        raise SelfTestFailure("selling more than held was NOT refused")
    _expect(hld.load_holdings(hpath)["SYN02"].qty == 50, "a refused oversell changed the holdings")
    _expect("SYN01" in hld.holdings_summary(positions, hld.load_cash(hpath)), "holdings_summary lacks a position")
    return "init, write/read, 3 fills applied (cash {:,.2f}), re-apply and oversell refused".format(expected_cash)


def check_notify(c: _Ctx) -> str:
    from core import notify as ntf

    report = c.need("suggestion")
    name = report.strategy_name

    def boom(*args: Any, **kwargs: Any) -> None:
        raise SelfTestFailure("a transport was called in dry-run mode")

    quiet = lambda text: None  # noqa: E731 - dry-run prints are not wanted in the selftest output
    dry = ntf.notify(report, ("email", "telegram"), dry_run=True, env=FAKE_ENV,
                     email_sender=boom, telegram_sender=boom, out=quiet)
    _expect([r.status for r in dry] == ["dry-run", "dry-run"], "dry run statuses: {}".format([r.status for r in dry]))

    sent_mail: List[Any] = []
    sent_tg: List[Tuple[str, str, str]] = []
    live = ntf.notify(report, ("email", "telegram"), env=FAKE_ENV,
                      email_sender=lambda msg, cfg: sent_mail.append((msg, cfg)),
                      telegram_sender=lambda token, chat, text: sent_tg.append((token, chat, text)), out=quiet)
    _expect([r.status for r in live] == ["sent", "sent"], "fake-transport statuses: {}".format([(r.channel, r.status, r.detail) for r in live]))
    _expect(len(sent_mail) == 1 and len(sent_tg) == 1, "each fake transport should be used exactly once")
    msg, cfg = sent_mail[0]
    _expect("[{}]".format(name) in msg["Subject"] and msg["To"] == FAKE_ENV["ALERT_EMAIL_TO"], "email subject/recipient wrong")
    attachments = [p.get_filename() for p in msg.iter_attachments()]
    _expect({"suggestion.html", "suggestions.csv"} <= set(attachments), "email attachments: {}".format(attachments))
    _expect(sent_tg[0][1] == "42" and name in sent_tg[0][2], "telegram message/chat id wrong")

    none = ntf.notify(report, ("email", "telegram"), env={}, out=quiet)
    _expect([r.status for r in none] == ["skipped", "skipped"], "missing credentials should skip both channels")
    _expect("SMTP_HOST" in none[0].detail and FAKE_ENV["SMTP_PASSWORD"] not in none[0].detail, "skip message wrong")

    def leaky(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("login failed for {} / {}".format(FAKE_ENV["SMTP_USER"], FAKE_ENV["SMTP_PASSWORD"]))

    failed = ntf.notify(report, ("email",), env=FAKE_ENV, email_sender=leaky, out=quiet)[0]
    _expect(failed.status == "failed", "a failing transport should give 'failed'")
    _expect(FAKE_ENV["SMTP_PASSWORD"] not in failed.detail and FAKE_ENV["SMTP_USER"] not in failed.detail,
            "a secret leaked into the failure message")
    return "dry-run, fake email + Telegram sent, missing creds skipped, secrets masked"


def snapshot_folder(folder: Path) -> Dict[str, Tuple[int, int]]:
    """``{relative path: (size, mtime_ns)}`` for every file below ``folder`` (empty when it does not exist)."""
    out: Dict[str, Tuple[int, int]] = {}
    if folder.is_dir():
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                st = p.stat()
                out[p.relative_to(folder).as_posix()] = (st.st_size, st.st_mtime_ns)
    return out


def real_folder_snapshot() -> Dict[str, Any]:
    return {"data": snapshot_folder(paths.data_dir()), "runs": snapshot_folder(paths.runs_dir()),
            "holdings": snapshot_folder(paths.holdings_dir())}


def check_real_folders_untouched(c: _Ctx) -> str:
    now = real_folder_snapshot()
    changed = []
    for name, before in c.real_before.items():
        if now[name] != before:
            diff = sorted(set(now[name]) ^ set(before)) or sorted(k for k in now[name] if now[name][k] != before.get(k))
            changed.append("{}/ ({})".format(name, ", ".join(diff[:3])))
    _expect(not changed, "the selftest changed real folders: {}".format("; ".join(changed)))
    return "data/, runs/ and holdings/ are unchanged"


def check_no_network(c: _Ctx) -> str:
    guard = c.guard
    attempted = list(guard.attempts)
    _expect(not attempted, "{} network attempt(s) were blocked: {}".format(len(attempted), "; ".join(attempted[:3])))
    # Prove the guard is live: a deliberate probe must be blocked (and is then removed from the record).
    try:
        socket.getaddrinfo("selftest.invalid", 80)
    except NetworkBlocked:
        guard.attempts.clear()
    else:
        raise SelfTestFailure("the network guard did not block a DNS lookup")
    try:
        socket.socket().connect(("203.0.113.1", 80))
    except NetworkBlocked:
        guard.attempts.clear()
    except OSError:
        raise SelfTestFailure("socket.connect was not intercepted by the guard")
    else:
        raise SelfTestFailure("the network guard did not block socket.connect")
    return "0 attempts during the run; guard verified live (DNS and connect probes blocked)"


CHECKS: List[Tuple[str, Callable[[_Ctx], Any]]] = [
    ("price store write + get_prices", check_store),
    ("data quality (clean + injected bad tick)", check_quality),
    ("strategy folder load", check_strategy_folder),
    ("bundled strategies validate", check_bundled_strategies),
    ("backtest next_open + test costs", check_backtest),
    ("report.html + results.xlsx, self-contained", check_report),
    ("suggest == backtest decisions", check_suggest_equivalence),
    ("holdings + record round trip + idempotency", check_holdings_and_record),
    ("notify: dry-run + fake transports", check_notify),
    ("real data/runs/holdings untouched", check_real_folders_untouched),
    ("zero network attempts (guard verified)", check_no_network),
]


# ----------------------------------------------------------------- runner ---

def run_selftest(keep: bool = False, out: Callable[[str], None] = print,
                 temp_root: Optional[Path] = None) -> SelfTestResult:
    """Run every check in a temporary folder and return the result (nothing is raised for a failing check).

    ``keep=True`` leaves the temporary folder in place (``result.kept_dir``); otherwise it is deleted.
    ``temp_root`` is the folder in which the temporary folder is created (default: the system temp folder).
    """
    result = SelfTestResult()
    total = len(CHECKS)
    started = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="tf_selftest_", dir=str(temp_root) if temp_root else None))
    out("Selftest: offline end-to-end check on synthetic data (no network, no real data touched)")
    try:
        with NetworkGuard() as guard:
            ctx = _Ctx(tmp, guard, real_folder_snapshot())
            for number, (name, func) in enumerate(CHECKS, start=1):
                t0 = time.perf_counter()
                status, detail = PASS, ""
                try:
                    value = func(ctx)
                    if isinstance(value, tuple):
                        status, detail = value
                    else:
                        detail = value or ""
                except SelfTestFailure as exc:
                    status, detail = FAIL, str(exc)
                except Exception as exc:  # an unexpected error is a failed check, with its location
                    frame = traceback.extract_tb(exc.__traceback__)[-1]
                    status = FAIL
                    detail = "{}: {} ({}:{})".format(type(exc).__name__, exc, Path(frame.filename).name, frame.lineno)
                check = CheckResult(number, name, status, time.perf_counter() - t0, detail)
                result.checks.append(check)
                out(check.line(total))
            result.network_attempts = list(guard.attempts)
    finally:
        if keep:
            result.kept_dir = tmp
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    result.seconds = time.perf_counter() - started
    out(result.summary_line())
    if keep:
        out("Temporary folder kept: {}".format(tmp))
    else:
        out("Temporary folder removed.")
    if not result.ok:
        out("Selftest FAILED: fix the FAIL lines above (see README, Troubleshooting) before using real data.")
    return result
