"""CLI smoke tests for suggest / holdings / record via ``run.main`` (tmp dirs only, no network)."""

import json

import numpy as np
import pandas as pd
import pytest

import run as run_cli
from core import holdings as hld
from core import notify
from core.data.store import PriceStore
from tests.synth import N, calendar
from tests.test_backtest import _write_strategy_yaml, ramps

ENV_NAMES = ["SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_FROM", "ALERT_EMAIL_TO",
             "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A tmp store, strategy yaml, runs dir and holdings path; module paths redirected to tmp."""
    store = PriceStore(tmp_path / "store")
    idx = calendar()
    for sym, path in {**ramps(), "IDX": np.linspace(100, 130, N)}.items():
        close = pd.Series(path, index=idx)
        store.write(sym, pd.DataFrame({"open": close * 0.99, "high": close, "low": close * 0.98,
                                       "close": close, "volume": 1000.0}), source="test")
    runs = tmp_path / "runs"
    monkeypatch.setattr(run_cli.paths, "runs_dir", lambda: runs)
    monkeypatch.setattr(run_cli.paths, "holdings_dir", lambda: tmp_path / "holdings")
    monkeypatch.setattr(run_cli.paths, "holdings_file", lambda name: tmp_path / "holdings" / f"{name}.csv")

    class E:
        pass

    e = E()
    e.yml = str(_write_strategy_yaml(tmp_path / "strategy.yaml"))
    e.store = str(tmp_path / "store")
    e.runs = runs
    e.holdings = tmp_path / "h" / "mine.csv"
    e.tmp = tmp_path
    return e


def init(e, cash="1000000"):
    return run_cli.main(["holdings", "init", e.yml, "--holdings", str(e.holdings), "--cash", cash])


# ---------------------------------------------------------------- holdings ---

def test_holdings_init_show_and_refuse_overwrite(env, capsys):
    assert init(env, "250000") == 0
    assert hld.load_cash(env.holdings) == 250000.0 and hld.load_holdings(env.holdings) == {}
    assert run_cli.main(["holdings", "show", env.yml, "--holdings", str(env.holdings)]) == 0
    assert "250,000" in capsys.readouterr().out
    assert init(env) == 1
    assert "already exists" in capsys.readouterr().out
    assert run_cli.main(["holdings", "init", env.yml, "--holdings", str(env.holdings), "--force"]) == 0
    assert hld.load_cash(env.holdings) == 1_000_000.0                     # default: strategy initial_capital


def test_holdings_default_path_comes_from_core_paths(env):
    assert run_cli.main(["holdings", "init", env.yml]) == 0
    assert (env.tmp / "holdings" / "synthetic.csv").is_file()
    assert (env.tmp / "holdings" / "synthetic_cash.json").is_file()


def test_holdings_show_missing_file_and_unknown_strategy(env, capsys):
    assert run_cli.main(["holdings", "show", env.yml, "--holdings", str(env.holdings)]) == 1
    assert "holdings init" in capsys.readouterr().out
    assert run_cli.main(["holdings", "show", str(env.tmp / "nope.yaml")]) == 1


# ----------------------------------------------------------------- suggest ---

def test_suggest_with_an_empty_store_says_run_data_update(env, capsys):
    rc = run_cli.main(["suggest", env.yml, "--data-dir", str(env.tmp / "empty"), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 1 and "data update" in out
    assert not env.runs.exists()


def test_suggest_without_holdings_file_points_to_holdings_init(env, capsys):
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings)])
    assert rc == 1 and "holdings init" in capsys.readouterr().out


def test_suggest_without_cash_file_is_an_error(env, capsys):
    hld.save_holdings(env.holdings, {})
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings)])
    assert rc == 1 and "cash file" in capsys.readouterr().out


def test_suggest_with_a_bad_holdings_file_is_an_error(env, capsys):
    init(env)
    env.holdings.write_text("symbol,quantity,entry_price,entry_date,peak_price\nA,-1,10,2024-01-02,10\n")
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings)])
    assert rc == 1 and "Error" in capsys.readouterr().out


def test_suggest_unknown_notify_channel_is_an_error(env, capsys):
    init(env)
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings),
                       "--notify", "pigeon"])
    assert rc == 1 and "pigeon" in capsys.readouterr().out


def test_suggest_historic_as_of_writes_the_report_folder(env, capsys):
    init(env)
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings),
                       "--as-of", "2024-01-26"])               # a Friday signal date
    out = capsys.readouterr().out
    assert rc in (0, 2), out
    assert "BUY" in out
    folders = list(env.runs.iterdir())
    assert len(folders) == 1 and folders[0].name.startswith("suggest_synthetic_2024-01-26_")
    for name in ("suggestions.csv", "suggestion.html", "suggestion.txt", "meta.json"):
        assert (folders[0] / name).is_file()
    meta = json.loads((folders[0] / "meta.json").read_text())
    assert meta["strategy"] == "synthetic"
    frame = pd.read_csv(folders[0] / "suggestions.csv")
    assert set(frame["action"]) == {"BUY"} and list(frame["symbol"][:3]) == ["A", "B", "C"]


def test_suggest_defaults_to_the_last_stored_day_and_flags_old_data(env, capsys):
    init(env)
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings)])
    out = capsys.readouterr().out
    assert "2024-02-09" in out and rc == 2                    # the synthetic data is years old -> stale warning
    assert "stale" in out.lower()


def test_suggest_notify_dry_run_lists_missing_env_names_and_sends_nothing(env, capsys, monkeypatch):
    init(env)

    def boom(*a, **k):
        raise AssertionError("network/transport must not be touched in a dry run")

    monkeypatch.setattr(notify, "_default_smtp_send", boom, raising=False)
    monkeypatch.setattr(notify, "_default_telegram_send", boom, raising=False)
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings),
                       "--notify", "email,telegram", "--dry-run"])
    out = capsys.readouterr().out
    assert rc in (0, 2)
    assert "dry run" in out.lower()
    for name in ("SMTP_HOST", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        assert name in out


def test_suggest_notify_dry_run_with_credentials_never_prints_secret_values(env, capsys, monkeypatch):
    init(env)
    secrets = {"SMTP_HOST": "smtp.example.test", "SMTP_PORT": "587", "SMTP_USER": "me@example.test",
               "SMTP_PASSWORD": "pw-SECRET-123", "ALERT_EMAIL_FROM": "me@example.test",
               "ALERT_EMAIL_TO": "you@example.test", "TELEGRAM_BOT_TOKEN": "123456:TOKEN-SECRET",
               "TELEGRAM_CHAT_ID": "42"}
    for k, v in secrets.items():
        monkeypatch.setenv(k, v)
    import smtplib
    import socket

    def deny(*a, **k):
        raise AssertionError("network touched")

    monkeypatch.setattr(smtplib, "SMTP", deny)
    monkeypatch.setattr(smtplib, "SMTP_SSL", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings),
                       "--notify", "email,telegram", "--dry-run"])
    out = capsys.readouterr().out
    assert rc in (0, 2)
    assert "pw-SECRET-123" not in out and "TOKEN-SECRET" not in out
    for f in env.tmp.rglob("*"):
        if f.is_file():
            assert "pw-SECRET-123" not in f.read_text(errors="ignore")
            assert "TOKEN-SECRET" not in f.read_text(errors="ignore")


def test_suggest_stale_data_blocks_real_alerts_unless_allowed(env, capsys, monkeypatch):
    init(env)
    sent = []

    def fake_notify(report, channels=(), dry_run=False, **kw):
        sent.append((tuple(channels), dry_run))
        return []

    monkeypatch.setattr(notify, "notify", fake_notify)
    args = ["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings), "--notify", "telegram"]
    run_cli.main(args)
    out = capsys.readouterr().out
    assert "NOT sent" in out and sent == []
    run_cli.main(args + ["--allow-stale"])
    capsys.readouterr()
    assert sent == [(("telegram",), False)]


# ------------------------------------------------------------------ record ---

def _fills(e, body="AAA,BUY,10,100,2024-02-12,5\n"):
    f = e.tmp / "fills.csv"
    f.write_text("symbol,side,quantity,price,date,fees\n" + body, encoding="utf-8")
    return str(f)


def test_record_applies_fills_then_refuses_the_same_file_again(env, capsys):
    init(env, "10000")
    fills = _fills(env)
    base = ["record", env.yml, "--holdings", str(env.holdings), "--fills", fills]
    assert run_cli.main(base + ["--dry-run"]) == 0
    assert "DRY RUN" in capsys.readouterr().out and hld.load_holdings(env.holdings) == {}
    assert run_cli.main(base) == 0
    assert "AAA" in hld.load_holdings(env.holdings) and hld.load_cash(env.holdings) == pytest.approx(10000 - 1005)
    assert hld.journal_path(env.holdings).is_file()
    capsys.readouterr()
    assert run_cli.main(base) == 1
    assert "already recorded" in capsys.readouterr().out
    assert hld.load_holdings(env.holdings)["AAA"].qty == 10
    assert run_cli.main(base + ["--force"]) == 2                      # applied, with the top-up warning
    assert hld.load_holdings(env.holdings)["AAA"].qty == 20


def test_record_refusal_exits_1_and_writes_nothing(env, capsys):
    init(env, "100")
    assert run_cli.main(["record", env.yml, "--holdings", str(env.holdings), "--fills", _fills(env)]) == 1
    out = capsys.readouterr().out
    assert "Refused" in out and "nothing was written" in out
    assert hld.load_holdings(env.holdings) == {} and not hld.journal_path(env.holdings).exists()


def test_record_missing_fills_file_and_missing_fill_date(env, capsys):
    init(env)
    assert run_cli.main(["record", env.yml, "--holdings", str(env.holdings),
                         "--fills", str(env.tmp / "nope.csv")]) == 1
    assert run_cli.main(["record", env.yml, "--holdings", str(env.holdings),
                         "--accept-suggestion", str(env.tmp)]) == 1
    assert "--fill-date" in capsys.readouterr().out


def test_suggest_then_accept_suggestion_round_trip(env, capsys):
    init(env)
    run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings),
                  "--as-of", "2024-01-26"])
    folder = next(env.runs.iterdir())
    capsys.readouterr()
    rc = run_cli.main(["record", env.yml, "--holdings", str(env.holdings), "--accept-suggestion", str(folder),
                       "--fill-date", "2024-01-26", "--yes"])
    out = capsys.readouterr().out
    assert rc == 2, out                                   # warnings: reference prices were used
    held = hld.load_holdings(env.holdings)
    assert set(held) == {"A", "B", "C"}
    assert hld.load_cash(env.holdings) < 1_000_000


# ------------------------------------------------------- --only-on-schedule ---

def _notify_spy(monkeypatch):
    sent = []

    def fake_notify(report, channels=(), dry_run=False, **kw):
        sent.append((tuple(channels), dry_run))
        return []

    monkeypatch.setattr(notify, "notify", fake_notify)
    return sent


def _biweekly_yaml(e):
    """The synthetic strategy on a bi-weekly Friday schedule: on-weeks are 01-12, 01-26, 02-09; 02-02 is an off-week."""
    import yaml

    d = yaml.safe_load(open(e.yml, encoding="utf-8"))
    d["schedule"] = {"frequency": "biweekly", "weekday": "fri", "anchor": "2024-01-12"}
    path = e.tmp / "biweekly.yaml"
    path.write_text(yaml.safe_dump(d), encoding="utf-8")
    return str(path)


def _store_cut_at(e, name, last_day):
    cut = PriceStore(e.tmp / name)
    for sym in PriceStore(e.store).symbols():
        cut.write(sym, PriceStore(e.store).read(sym, end=last_day), source="test")
    return str(e.tmp / name)


def test_off_schedule_day_without_the_flag_still_saves_and_exits_2(env, capsys):
    init(env)
    capsys.readouterr()
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings),
                       "--as-of", "2024-01-24"])                       # a Wednesday: not a weekly-Friday signal date
    out = capsys.readouterr().out
    assert rc == 2 and "OFF-SCHEDULE" in out
    assert len(list(env.runs.iterdir())) == 1


def test_only_on_schedule_is_quiet_on_a_non_rebalance_day(env, capsys, monkeypatch):
    init(env)
    capsys.readouterr()
    sent = _notify_spy(monkeypatch)
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings),
                       "--as-of", "2024-01-24", "--only-on-schedule", "--notify", "email,telegram"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Not a rebalance day" in out and "Next scheduled signal: 2024-01-26" in out
    assert len(out.strip().splitlines()) == 1
    assert sent == [] and not env.runs.exists()                        # no alert, nothing saved


def test_only_on_schedule_does_nothing_special_on_a_rebalance_day(env, capsys, monkeypatch):
    init(env)
    capsys.readouterr()
    sent = _notify_spy(monkeypatch)
    rc = run_cli.main(["suggest", env.yml, "--data-dir", env.store, "--holdings", str(env.holdings),
                       "--as-of", "2024-01-26", "--only-on-schedule", "--notify", "telegram"])
    out = capsys.readouterr().out
    assert rc in (0, 2) and "BUY" in out and "Not a rebalance day" not in out
    assert sent == [(("telegram",), False)]
    assert len(list(env.runs.iterdir())) == 1


def test_only_on_schedule_biweekly_off_week_is_quiet_and_on_week_is_not(env, capsys, monkeypatch):
    yml = _biweekly_yaml(env)
    run_cli.main(["holdings", "init", yml, "--holdings", str(env.holdings), "--cash", "1000000"])
    capsys.readouterr()
    sent = _notify_spy(monkeypatch)
    base = ["suggest", yml, "--data-dir", env.store, "--holdings", str(env.holdings), "--only-on-schedule"]
    assert run_cli.main(base + ["--as-of", "2024-02-02", "--notify", "telegram"]) == 0     # off-week Friday
    out = capsys.readouterr().out
    assert "Not a rebalance day" in out and "Next scheduled signal: 2024-02-09" in out and sent == []
    assert run_cli.main(base + ["--as-of", "2024-01-26", "--notify", "telegram"]) in (0, 2)   # on-week Friday
    assert "Not a rebalance day" not in capsys.readouterr().out and len(sent) == 1


def test_only_on_schedule_never_hides_stale_data(env, capsys, monkeypatch):
    yml = _biweekly_yaml(env)
    run_cli.main(["holdings", "init", yml, "--holdings", str(env.holdings), "--cash", "1000000"])
    capsys.readouterr()
    cut = _store_cut_at(env, "store_off_week", "2024-02-02")           # last bar = off-week Friday, years old
    sent = _notify_spy(monkeypatch)
    rc = run_cli.main(["suggest", yml, "--data-dir", cut, "--holdings", str(env.holdings),
                       "--only-on-schedule", "--notify", "telegram"])
    out = capsys.readouterr().out
    assert rc == 2 and "STALE DATA" in out and "OFF-SCHEDULE" in out and "Not a rebalance day" not in out
    assert "NOT sent" in out and sent == []                            # stale blocks the alert, loudly
    assert len(list(env.runs.iterdir())) == 1


def test_weekly_strategy_treats_the_last_stored_bar_as_a_signal_day_even_mid_week(env, capsys):
    """Documents today's behaviour (see README): for weekly schedules the newest bar is always a signal date,
    because the coming Friday cannot be told apart from a holiday Friday. Run suggest on the signal weekday."""
    init(env)
    capsys.readouterr()
    cut = _store_cut_at(env, "store_thursday", "2024-02-08")           # a Thursday
    rc = run_cli.main(["suggest", env.yml, "--data-dir", cut, "--holdings", str(env.holdings), "--only-on-schedule"])
    out = capsys.readouterr().out
    assert "OFF-SCHEDULE" not in out and "Not a rebalance day" not in out
    assert rc == 2 and "STALE DATA" in out                             # the only warning: the data is years old
