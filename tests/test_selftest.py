"""Tests for ``core.selftest`` / ``run.py selftest``, the README and the first-run checklist (offline, tmp dirs)."""

import argparse
import ast
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import run as run_cli
from core import paths
from core import selftest as st
from core.strategy import list_strategies

ROOT = paths.root_dir()
README = ROOT / "README.md"
CHECKLIST = ROOT / "docs" / "FIRST_RUN_CHECKLIST.md"
PARITY_COMMAND = "python -m pytest tests/test_v1_parity.py -v -rs"


# ---------------------------------------------------------------- helpers ---

def real_folders():
    return st.real_folder_snapshot()


def run_in_process(**kwargs):
    lines = []
    result = st.run_selftest(out=lines.append, **kwargs)
    return result, lines


# ---------------------------------------------------------------- selftest ---

def test_selftest_passes_in_process_with_numbered_lines_and_timings(tmp_path):
    result, lines = run_in_process(temp_root=tmp_path)
    assert result.ok, "\n".join(lines)
    assert [c.number for c in result.checks] == list(range(1, len(st.CHECKS) + 1))
    assert len(result.checks) == 11 and all(c.status == st.PASS for c in result.checks)
    numbered = [ln for ln in lines if re.match(r"^\[\s*\d+/11\] (PASS|FAIL)", ln)]
    assert len(numbered) == 11 and all(re.search(r"\d+\.\d\ds", ln) for ln in numbered)
    assert any(ln.startswith("Overall: PASS") for ln in lines)
    assert result.network_attempts == []
    assert list(tmp_path.iterdir()) == []                         # temp folder cleaned up
    assert result.kept_dir is None


def test_selftest_command_via_cli_main_returns_zero(tmp_path, capsys):
    assert run_cli.main(["selftest"]) == 0
    out = capsys.readouterr().out
    assert "Overall: PASS" in out and "not implemented" not in out


def test_selftest_subprocess_exit_code_and_output():
    proc = subprocess.run([sys.executable, "run.py", "selftest"], cwd=str(ROOT), capture_output=True, text=True,
                          timeout=240)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Overall: PASS (11 passed, 0 failed, 0 skipped)" in proc.stdout
    assert "Temporary folder removed." in proc.stdout


def test_selftest_works_without_the_tests_folder(tmp_path):
    """The handover copy may omit tests/: copy only run.py, core/ and strategies/ and run the command there."""
    target = tmp_path / "tf"
    target.mkdir()
    shutil.copy2(ROOT / "run.py", target / "run.py")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "core", target / "core", ignore=ignore)
    shutil.copytree(ROOT / "strategies", target / "strategies", ignore=ignore)
    for name in ("data", "runs", "holdings"):
        (target / name).mkdir()
    assert not (target / "tests").exists()
    proc = subprocess.run([sys.executable, "run.py", "selftest"], cwd=str(target), capture_output=True, text=True,
                          timeout=240)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Overall: PASS" in proc.stdout
    for name in ("data", "runs", "holdings"):
        assert list((target / name).iterdir()) == []


def test_selftest_module_never_imports_from_tests_or_pytest():
    tree = ast.parse((ROOT / "core" / "selftest.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"tests", "pytest"}


def test_selftest_leaves_real_data_runs_holdings_untouched(tmp_path):
    before = real_folders()
    result, _ = run_in_process(temp_root=tmp_path)
    assert result.ok
    assert real_folders() == before
    for name in ("data", "runs", "holdings"):
        assert [p.name for p in (ROOT / name).iterdir() if not p.name.startswith(".git")] == [], name


def test_keep_retains_the_temp_folder_and_default_removes_it(tmp_path):
    result, lines = run_in_process(keep=True, temp_root=tmp_path)
    assert result.ok and result.kept_dir is not None and result.kept_dir.parent == tmp_path
    assert result.kept_dir.is_dir()
    assert (result.kept_dir / "data" / "prices" / "SYN01.parquet").is_file()
    assert (result.kept_dir / "runs" / "selftest_run" / "report.html").is_file()
    assert (result.kept_dir / "runs" / "selftest_run" / "results.xlsx").is_file()
    assert (result.kept_dir / "holdings" / "selftest_momentum.csv").is_file()
    assert any(str(result.kept_dir) in ln for ln in lines) and any("kept" in ln.lower() for ln in lines)
    other = tmp_path / "other"
    other.mkdir()
    result2, lines2 = run_in_process(temp_root=other)
    assert result2.kept_dir is None and list(other.iterdir()) == []
    assert any("removed" in ln.lower() for ln in lines2)


def test_cli_keep_flag_prints_the_folder_and_it_exists(capsys):
    assert run_cli.main(["selftest", "--keep"]) == 0
    out = capsys.readouterr().out
    match = re.search(r"Temporary folder kept: (.+)", out)
    assert match, out
    kept = Path(match.group(1).strip())
    try:
        assert kept.is_dir() and kept.name.startswith("tf_selftest_")
    finally:
        shutil.rmtree(kept, ignore_errors=True)


def test_synthetic_prices_are_deterministic_and_well_formed():
    a, b = st.synthetic_prices(), st.synthetic_prices()
    assert sorted(a) == sorted([st.BENCHMARK, *st.SYMBOLS])
    for sym in a:
        assert a[sym].equals(b[sym])
        frame = a[sym]
        assert len(frame) == st.N_DAYS and frame.index.is_monotonic_increasing
        assert (frame[["open", "high", "low", "close"]] > 0).all().all()
        assert (frame["high"] >= frame[["open", "close"]].max(axis=1) - 1e-9).all()
        assert (frame["low"] <= frame[["open", "close"]].min(axis=1) + 1e-9).all()
    assert st.synthetic_prices(seed=1)["SYN01"]["close"].iloc[-1] != a["SYN01"]["close"].iloc[-1]
    assert a["SYN01"].index[-1].weekday() == 4                     # the final day is a Friday = a signal day


def test_a_failing_check_gives_overall_fail_and_exit_code_1(monkeypatch, capsys):
    def broken(ctx):
        raise st.SelfTestFailure("deliberate failure")

    monkeypatch.setattr(st, "CHECKS", [("works", lambda ctx: "fine"), ("broken", broken)])
    assert run_cli.main(["selftest"]) == 1
    out = capsys.readouterr().out
    assert "[ 1/2] PASS" in out and "[ 2/2] FAIL" in out and "deliberate failure" in out
    assert "Overall: FAIL (1 passed, 1 failed, 0 skipped)" in out


def test_an_unexpected_exception_is_reported_as_fail_not_raised(monkeypatch):
    def crash(ctx):
        return {}["missing"]

    monkeypatch.setattr(st, "CHECKS", [("crash", crash)])
    result, lines = run_in_process()
    assert not result.ok and result.checks[0].status == st.FAIL and "KeyError" in result.checks[0].detail


# ----------------------------------------------------------- network guard ---

def test_network_guard_blocks_dns_and_connect_and_records_attempts():
    original_connect = socket.socket.connect
    original_getaddrinfo = socket.getaddrinfo
    with st.NetworkGuard() as guard:
        with pytest.raises(st.NetworkBlocked):
            socket.getaddrinfo("example.invalid", 80)
        with pytest.raises(st.NetworkBlocked):
            socket.gethostbyname("example.invalid")
        with pytest.raises(st.NetworkBlocked):
            socket.create_connection(("203.0.113.9", 80), timeout=1)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(st.NetworkBlocked):
                sock.connect(("203.0.113.9", 80))
            with pytest.raises(st.NetworkBlocked):
                sock.connect_ex(("203.0.113.9", 80))
        finally:
            sock.close()
    assert len(guard.attempts) == 5
    assert any("203.0.113.9" in a for a in guard.attempts) and any("example.invalid" in a for a in guard.attempts)
    assert socket.socket.connect is original_connect and socket.getaddrinfo is original_getaddrinfo   # restored


def test_network_guard_is_released_after_an_exception():
    original = socket.getaddrinfo
    with pytest.raises(RuntimeError):
        with st.NetworkGuard():
            raise RuntimeError("boom")
    assert socket.getaddrinfo is original


def test_urllib_and_smtplib_are_blocked_inside_the_guard():
    import smtplib
    import urllib.error
    import urllib.request

    with st.NetworkGuard() as guard:
        with pytest.raises((urllib.error.URLError, st.NetworkBlocked)):
            urllib.request.urlopen("http://example.invalid/", timeout=1)
        with pytest.raises((st.NetworkBlocked, OSError)):
            smtplib.SMTP("smtp.invalid", 587, timeout=1)
    assert guard.attempts


def test_a_network_attempt_during_the_selftest_fails_it(monkeypatch):
    def sneaky(ctx):
        try:
            socket.create_connection(("203.0.113.9", 80), timeout=1)
        except OSError:
            pass                                                   # swallowed, but the guard recorded it
        return "pretended to be offline"

    monkeypatch.setattr(st, "CHECKS", [("sneaky", sneaky), ("network", st.check_no_network)])
    result, lines = run_in_process()
    assert not result.ok
    assert result.checks[0].status == st.PASS and result.checks[1].status == st.FAIL
    assert "network attempt" in result.checks[1].detail and len(result.network_attempts) == 1


def test_html_external_reference_detector():
    ok = "<html><head><style>a{}</style></head><body><script>var u='https://x.invalid/a';</script></body></html>"
    assert st.html_has_external_references(ok) == []
    assert st.html_has_external_references('<script src="https://cdn.invalid/p.js"></script>')
    assert st.html_has_external_references('<link rel="stylesheet" href="x.css">')
    assert st.html_has_external_references('<img src="//cdn.invalid/i.png">')
    assert st.html_has_external_references("<style>@import url(x.css);</style>")


# ------------------------------------------------- requirements / consistency ---

def _third_party_imports():
    found = {}
    stdlib = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else None
    local = {"core", "tests", "run"}
    files = list((ROOT / "core").rglob("*.py")) + [ROOT / "run.py"]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if top in local or (stdlib is not None and top in stdlib):
                    continue
                found.setdefault(top, set()).add(path.name)
    return found


def test_every_third_party_import_is_listed_in_requirements():
    if not hasattr(sys, "stdlib_module_names"):
        pytest.skip("needs Python 3.10+ (sys.stdlib_module_names) to tell the standard library apart")
    pip_name = {"yaml": "pyyaml"}
    listed = set()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            listed.add(re.split(r"[<>=!~ ]", line)[0].lower())
    missing = {mod: sorted(files) for mod, files in _third_party_imports().items()
               if pip_name.get(mod, mod).lower() not in listed}
    assert not missing, "imported but not in requirements.txt: {}".format(missing)
    assert "pyarrow" in listed                                     # used indirectly by pandas for Parquet
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert re.search(r"^# duckdb", text, re.M) and not re.search(r"^duckdb", text, re.M)   # optional, commented
    assert all(re.search(r">=\d", ln) for ln in text.splitlines() if ln and not ln.startswith("#"))  # minimum versions


def _subcommands(parser, prefix=()):
    """Every (possibly nested) sub-command path of an argparse parser, e.g. ('data', 'update')."""
    out = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                out.append(prefix + (name,))
                out.extend(_subcommands(sub, prefix + (name,)))
    return out


def _options(parser):
    opts = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                opts.extend(_options(sub))
        else:
            opts.extend(o for o in action.option_strings if o.startswith("--"))
    return opts


def test_readme_mentions_every_run_py_subcommand():
    text = README.read_text(encoding="utf-8")
    commands = _subcommands(run_cli.build_parser())
    assert ("data", "update") in commands and ("selftest",) in commands and ("suggest",) in commands
    missing = [" ".join(c) for c in commands if "run.py {}".format(" ".join(c)) not in text]
    assert not missing, "README lacks 'run.py <command>' for: {}".format(missing)


def test_readme_mentions_every_option_of_every_command():
    text = README.read_text(encoding="utf-8")
    options = sorted(set(_options(run_cli.build_parser())) - {"--help"})
    missing = [o for o in options if o not in text]
    assert not missing, "README does not mention: {}".format(missing)


def test_readme_mentions_every_strategy_folder():
    text = README.read_text(encoding="utf-8")
    names = list_strategies() + ["_template"]
    assert len(names) == 7
    missing = [n for n in names if n not in text]
    assert not missing
    on_disk = sorted(p.name for p in (ROOT / "strategies").iterdir() if p.is_dir())
    assert sorted(names) == on_disk


def test_readme_has_the_required_sections_and_facts():
    text = README.read_text(encoding="utf-8")
    for heading in ("What this is", "What to copy to the other system", "Setup", "First-run checklist",
                    "Everything deferred to the other system", "Daily, weekly and bi-weekly routine", "Scheduling",
                    "Honest limitations", "Troubleshooting", "Command reference"):
        assert re.search(r"^## \d+\. {}".format(re.escape(heading)), text, re.M), heading
    for needle in ("tests/reference/", "python_requires", "3.9", "pip install -r requirements.txt",
                   "python run.py doctor --network", "python run.py selftest", PARITY_COMMAND,
                   "PARITY_MAX_TRADE_MISMATCH", "PARITY_VALUE_RTOL", "PARITY_MIN_COVERAGE", "2019-02-05",
                   "survivorship", "same-close", "not financial advice", "FIRST_RUN_CHECKLIST.md",
                   "--only-on-schedule", "crontab", "launchd", "Task Scheduler", "BotFather", "api.telegram.org",
                   "app password", "SMTP_HOST", "TELEGRAM_CHAT_ID", "symbol,side,quantity,price,date,fees",
                   "jump", "gap", "stale", "split", "No broker integration", "Troubleshooting"):
        assert needle.lower() in text.lower(), needle


def test_readme_deferred_table_lists_every_id_and_the_checklist_uses_them():
    text = README.read_text(encoding="utf-8")
    table_ids = re.findall(r"^\| (D\d+) \|", text, re.M)
    assert table_ids == ["D{}".format(i) for i in range(1, 24)]
    checklist = CHECKLIST.read_text(encoding="utf-8")
    used = set(re.findall(r"\bD(\d+)\b", checklist))
    assert {str(i) for i in range(1, 24)} <= used, "checklist misses: {}".format(
        sorted({str(i) for i in range(1, 24)} - used))
    sections = text.split("## 5. Everything deferred")[1].split("## 6.")[0]
    for must in ("doctor --network", "data update", "data quality", "test_v1_parity", "report.html", "compare",
                 "--notify email", "--notify telegram", "--as-of", "Regime", "etf_momentum", "costs:"):
        assert must in sections, must


def test_first_run_checklist_exists_is_referenced_and_has_the_parity_command():
    assert CHECKLIST.is_file()
    text = CHECKLIST.read_text(encoding="utf-8")
    assert PARITY_COMMAND in text
    assert text.count("- [ ]") >= 20
    for needle in ("doctor", "selftest", "data update", "data status", "data quality", "backtest", "compare",
                   "holdings init", "suggest", "record", "--only-on-schedule", "2019-02-05"):
        assert needle in text, needle
    assert "docs/FIRST_RUN_CHECKLIST.md" in README.read_text(encoding="utf-8")


def test_no_absolute_paths_or_secrets_in_the_new_files():
    for path in (README, CHECKLIST, ROOT / "core" / "selftest.py", ROOT / "requirements.txt"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"/Users/|/home/|[A-Za-z]:\\\\Users", text), path.name
    readme = README.read_text(encoding="utf-8")
    assert not re.search(r"\d{6,}:[A-Za-z0-9_-]{30,}", readme)     # no real-looking Telegram token
    assert "your-16-character-app-password" in readme               # only placeholders in the examples


def test_credentials_are_environment_variables_only():
    readme = README.read_text(encoding="utf-8")
    assert "environment variables only" in readme.lower()
    assert "never reads a `.env` file" in readme
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in (".env", "data/*", "runs/*", "holdings/*"):
        assert entry in gitignore
