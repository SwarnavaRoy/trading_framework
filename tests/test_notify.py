"""Notifications with FAKE transports only: no socket, no smtplib connection, no HTTP request is ever made."""

import socket
from email.message import EmailMessage

import numpy as np
import pandas as pd
import pytest

from core import notify as ntf
from core.notify import MissingCredentials, NotifyError
from core.suggest import suggest
from tests.synth import N, calendar, make_data, make_strategy, ramp

CAL = calendar()
SECRET_PW = "s3cr3t-P@ssw0rd"
SECRET_TOKEN = "123456789:AAEhBOweik6ad9r_QXfdvu4ABCDEFGHIJKL"
EMAIL_ENV = {"SMTP_HOST": "smtp.example.test", "SMTP_USER": "alice@example.test", "SMTP_PASSWORD": SECRET_PW,
             "ALERT_EMAIL_FROM": "bot@example.test", "ALERT_EMAIL_TO": "me@example.test, you@example.test"}
TG_ENV = {"TELEGRAM_BOT_TOKEN": SECRET_TOKEN, "TELEGRAM_CHAT_ID": "424242"}
FULL_ENV = {**EMAIL_ENV, **TG_ENV}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any real connection attempt fails the test."""
    def boom(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    for name in ntf.EMAIL_REQUIRED + ntf.EMAIL_OPTIONAL + ntf.TELEGRAM_REQUIRED:
        monkeypatch.delenv(name, raising=False)


def make_report(saved_to=None):
    paths = {"A": ramp(0.05), "B": ramp(0.04), "C": ramp(0.03), "D": ramp(0.02)}
    s = make_strategy(list(paths), n_hold=3, execution={"fill": "next_open"})
    rep = suggest(s, make_data(paths), {}, 1_000_000, today=CAL[N - 1] + pd.Timedelta(days=3))
    if saved_to is not None:
        rep.save(saved_to)
    return rep


class Recorder:
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def email(self, message, config):
        self.calls.append(("email", message, config))
        if self.fail:
            raise self.fail

    def telegram(self, token, chat_id, text):
        self.calls.append(("telegram", token, chat_id, text))
        if self.fail:
            raise self.fail


# ------------------------------------------------------------------- email ---

def test_email_message_headers_body_and_alternative(tmp_path):
    rec = Recorder()
    msg = ntf.send_email("Rebalance\nignored line break", "plain body", "<p>html body</p>", env=EMAIL_ENV, sender=rec.email)
    (kind, sent, config), = rec.calls
    assert sent is msg and isinstance(msg, EmailMessage)
    assert msg["Subject"] == "Rebalance ignored line break" and msg["From"] == "bot@example.test"
    assert msg["To"] == "me@example.test, you@example.test"
    assert config.recipients == ("me@example.test", "you@example.test") and config.port == 587 and not config.use_ssl
    assert msg.get_body(("plain",)).get_content().strip() == "plain body"
    assert msg.get_body(("html",)).get_content().strip() == "<p>html body</p>"
    assert msg.is_multipart() and msg.get_content_type() == "multipart/alternative"
    assert SECRET_PW not in msg.as_string()                       # the password is never part of the message


def test_email_plain_text_only_when_no_html(tmp_path):
    msg = ntf.send_email("s", "only text", env=EMAIL_ENV, sender=Recorder().email)
    assert not msg.is_multipart() and msg.get_content().strip() == "only text"


def test_email_attachments_are_built_with_name_type_and_content(tmp_path):
    html_file = tmp_path / "suggestion.html"
    html_file.write_text("<html>x</html>")
    csv_file = tmp_path / "suggestions.csv"
    csv_file.write_text("a,b\n1,2\n")
    msg = ntf.send_email("s", "body", "<p>b</p>", attachments=[html_file, str(csv_file)], env=EMAIL_ENV, sender=Recorder().email)
    atts = {p.get_filename(): p for p in msg.iter_attachments()}
    assert set(atts) == {"suggestion.html", "suggestions.csv"}
    assert atts["suggestion.html"].get_content_type() == "text/html" and atts["suggestion.html"].get_content() == "<html>x</html>"
    assert atts["suggestions.csv"].get_content_type() == "text/csv" and atts["suggestions.csv"].get_content() == "a,b\n1,2\n"
    assert msg.get_content_type() == "multipart/mixed"


def test_missing_attachment_is_an_error_naming_only_the_file(tmp_path):
    with pytest.raises(NotifyError, match="attachment not found: nope.csv"):
        ntf.send_email("s", "b", attachments=[tmp_path / "nope.csv"], env=EMAIL_ENV, sender=Recorder().email)


@pytest.mark.parametrize("port,ssl", [(None, False), ("587", False), ("465", True), ("25", False), ("2525", False)])
def test_port_chooses_ssl_or_starttls(port, ssl):
    env = dict(EMAIL_ENV)
    if port:
        env["SMTP_PORT"] = port
    cfg = ntf.smtp_config(env)
    assert cfg.use_ssl is ssl and cfg.port == int(port or 587)


def test_default_smtp_transport_uses_smtp_ssl_on_465_and_starttls_otherwise(monkeypatch):
    import smtplib

    events = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=None, context=None):
            events.append(("connect", type(self).__name__, host, port))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def ehlo(self):
            events.append(("ehlo",))

        def starttls(self, context=None):
            events.append(("starttls", context is not None))

        def login(self, user, password):
            events.append(("login",))

        def send_message(self, msg):
            events.append(("send",))

    class FakeSSL(FakeSMTP):
        pass

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSSL)
    ntf.send_email("s", "b", env={**EMAIL_ENV, "SMTP_PORT": "465"})
    assert events == [("connect", "FakeSSL", "smtp.example.test", 465), ("login",), ("send",)]
    events.clear()
    ntf.send_email("s", "b", env=EMAIL_ENV)
    kinds = [e[0] for e in events]
    assert events[0] == ("connect", "FakeSMTP", "smtp.example.test", 587) and ("starttls", True) in events
    assert kinds.index("starttls") < kinds.index("login") < kinds.index("send")      # TLS before the login


def test_bad_port_is_a_clear_error_without_secrets():
    with pytest.raises(NotifyError, match="SMTP_PORT"):
        ntf.smtp_config({**EMAIL_ENV, "SMTP_PORT": "abc"})
    with pytest.raises(NotifyError, match="SMTP_PORT"):
        ntf.smtp_config({**EMAIL_ENV, "SMTP_PORT": "99999"})


def test_missing_email_env_names_only():
    env = {"SMTP_HOST": "h", "SMTP_USER": "u"}
    with pytest.raises(MissingCredentials) as err:
        ntf.send_email("s", "b", env=env, sender=Recorder().email)
    assert err.value.names == ["SMTP_PASSWORD", "ALERT_EMAIL_FROM", "ALERT_EMAIL_TO"]
    assert "SMTP_PASSWORD" in str(err.value) and "u" not in str(err.value).replace("SMTP_USER", "").split("variable(s):")[1].replace(",", "").replace("SMTP_PASSWORD", "").replace("ALERT_EMAIL_FROM", "").replace("ALERT_EMAIL_TO", "").strip()


def test_email_transport_error_is_masked():
    rec = Recorder(fail=RuntimeError(f"login failed for alice@example.test with {SECRET_PW}"))
    with pytest.raises(NotifyError) as err:
        ntf.send_email("s", "b", env=EMAIL_ENV, sender=rec.email)
    text = str(err.value)
    assert SECRET_PW not in text and "alice@example.test" not in text and "***" in text and "RuntimeError" in text


def test_smtp_config_repr_hides_credentials():
    cfg = ntf.smtp_config(EMAIL_ENV)
    assert SECRET_PW not in repr(cfg) and "alice@example.test" not in repr(cfg) and SECRET_PW not in str(cfg)


# ---------------------------------------------------------------- telegram ---

def test_telegram_sends_one_plain_text_message_with_token_and_chat():
    rec = Recorder()
    chunks = ntf.send_telegram("hello <b>& world</b>", env=TG_ENV, sender=rec.telegram)
    assert chunks == ["hello <b>& world</b>"]
    assert rec.calls == [("telegram", SECRET_TOKEN, "424242", "hello <b>& world</b>")]


def test_telegram_chunks_at_4096_characters():
    line = "x" * 99
    text = "\n".join([line] * 100)                    # 9999 characters
    rec = Recorder()
    chunks = ntf.send_telegram(text, env=TG_ENV, sender=rec.telegram)
    assert len(chunks) == 3 and all(len(c) <= 4096 for c in chunks)
    assert "\n".join(chunks) == text                  # split on line boundaries, nothing lost
    assert [c[3] for c in rec.calls] == chunks and len(rec.calls) == 3


def test_chunk_text_edge_cases():
    assert ntf.chunk_text("short") == ["short"]
    assert ntf.chunk_text("a" * 4096) == ["a" * 4096]
    assert [len(c) for c in ntf.chunk_text("a" * 4097)] == [4096, 1]
    long_line = "b" * 9000                            # one line longer than the limit is cut hard
    parts = ntf.chunk_text("head\n" + long_line)
    assert all(len(p) <= 4096 for p in parts) and "".join(parts).replace("head", "") == long_line
    with pytest.raises(ValueError):
        ntf.chunk_text("x", limit=0)


def test_missing_telegram_env_names_only():
    with pytest.raises(MissingCredentials) as err:
        ntf.send_telegram("x", env={"TELEGRAM_CHAT_ID": "1"}, sender=Recorder().telegram)
    assert err.value.names == ["TELEGRAM_BOT_TOKEN"] and "TELEGRAM_BOT_TOKEN" in str(err.value)


def test_telegram_error_masks_token_and_chat_id():
    err_in = RuntimeError(f"HTTP 401 for https://api.telegram.org/bot{SECRET_TOKEN}/sendMessage chat 424242")
    with pytest.raises(NotifyError) as err:
        ntf.send_telegram("x", env=TG_ENV, sender=Recorder(fail=err_in).telegram)
    text = str(err.value)
    assert SECRET_TOKEN not in text and "AAEhBOweik6ad9r" not in text and "424242" not in text
    assert "***" in text and "RuntimeError" in text and "part 1/1" in text


def test_default_telegram_transport_posts_json_to_the_bot_api(monkeypatch):
    import json
    import urllib.request

    seen = {}

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["url"], seen["data"], seen["method"] = req.full_url, json.loads(req.data), req.get_method()
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    ntf.send_telegram("hi", env=TG_ENV)
    assert seen["url"] == f"https://api.telegram.org/bot{SECRET_TOKEN}/sendMessage" and seen["method"] == "POST"
    assert seen["data"] == {"chat_id": "424242", "text": "hi", "disable_web_page_preview": True}
    assert "parse_mode" not in seen["data"]                                  # plain text, nothing to escape


# -------------------------------------------------------------- masking ---

def test_mask_secrets_replaces_env_values_and_token_shapes():
    text = f"pw={SECRET_PW} tok={SECRET_TOKEN} user=alice@example.test url=/bot999999:ZZZZZZZZZZZZZZZZZZZZZZZZZ/send chat=424242"
    out = ntf.mask_secrets(text, FULL_ENV)
    for secret in (SECRET_PW, SECRET_TOKEN, "alice@example.test", "424242", "ZZZZZZZZZZ"):
        assert secret not in out
    assert out.count("***") >= 5


def test_mask_secrets_without_env_still_masks_token_shaped_strings(monkeypatch):
    assert SECRET_TOKEN not in ntf.mask_secrets(f"boom {SECRET_TOKEN}", {})


# ----------------------------------------------------------------- notify ---

def test_notify_sends_to_both_channels_with_report_content_and_attachments(tmp_path):
    rep = make_report(saved_to=tmp_path)
    rec = Recorder()
    out = []
    results = ntf.notify(rep, env=FULL_ENV, email_sender=rec.email, telegram_sender=rec.telegram, out=out.append)
    assert [(r.channel, r.status) for r in results] == [("email", "sent"), ("telegram", "sent")] and all(r.ok for r in results)
    email = next(c for c in rec.calls if c[0] == "email")
    msg = email[1]
    assert msg["Subject"] == "[synthetic] 2024-02-09: 3 BUY, 0 SELL, 0 HOLD"
    assert rep.to_text().splitlines()[0] in msg.get_body(("plain",)).get_content()
    assert "<table>" in msg.get_body(("html",)).get_content()
    assert sorted(p.get_filename() for p in msg.iter_attachments()) == ["suggestion.html", "suggestions.csv"]
    tg = next(c for c in rec.calls if c[0] == "telegram")
    assert tg[3] == rep.to_alert_text() and tg[1] == SECRET_TOKEN
    assert out == []                                                         # nothing printed unless dry-run


def test_notify_without_saved_report_sends_no_attachments():
    rec = Recorder()
    ntf.notify(make_report(), channels=("email",), env=FULL_ENV, email_sender=rec.email, out=lambda s: None)
    assert list(rec.calls[0][1].iter_attachments()) == []


def test_missing_credentials_skip_the_channel_and_name_only_the_variables():
    rec = Recorder()
    results = ntf.notify(make_report(), env={"SMTP_HOST": "h", **TG_ENV}, email_sender=rec.email, telegram_sender=rec.telegram,
                         out=lambda s: None)
    by = {r.channel: r for r in results}
    assert by["email"].status == "skipped" and not by["email"].ok
    for name in ("SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_FROM", "ALERT_EMAIL_TO"):
        assert name in by["email"].detail
    assert "SMTP_HOST" not in by["email"].detail and "h" != by["email"].detail
    assert by["telegram"].status == "sent" and [c[0] for c in rec.calls] == ["telegram"]
    none = ntf.notify(make_report(), env={}, email_sender=rec.email, telegram_sender=rec.telegram, out=lambda s: None)
    assert [r.status for r in none] == ["skipped", "skipped"]
    assert "TELEGRAM_BOT_TOKEN" in none[1].detail and "TELEGRAM_CHAT_ID" in none[1].detail


def test_a_failing_channel_is_reported_and_does_not_stop_the_other():
    rec_fail = Recorder(fail=RuntimeError(f"auth failed {SECRET_PW}"))
    rec_ok = Recorder()
    results = ntf.notify(make_report(), env=FULL_ENV, email_sender=rec_fail.email, telegram_sender=rec_ok.telegram,
                         out=lambda s: None)
    by = {r.channel: r for r in results}
    assert by["email"].status == "failed" and SECRET_PW not in by["email"].detail and "***" in by["email"].detail
    assert by["telegram"].status == "sent" and len(rec_ok.calls) == 1


def test_notify_never_raises_even_for_unexpected_errors():
    class Broken:
        def counts(self):
            raise ZeroDivisionError("kaput")

    results = ntf.notify(Broken(), env=FULL_ENV, email_sender=Recorder().email, telegram_sender=Recorder().telegram,
                         out=lambda s: None)
    assert [r.status for r in results] == ["failed", "failed"]


def test_unknown_channel_is_reported_and_duplicates_are_ignored():
    rec = Recorder()
    results = ntf.notify(make_report(), channels=("telegram", "Telegram", "sms"), env=FULL_ENV,
                         telegram_sender=rec.telegram, out=lambda s: None)
    assert [(r.channel, r.status) for r in results] == [("telegram", "sent"), ("sms", "failed")] and len(rec.calls) == 1


def test_dry_run_never_calls_the_transport_and_prints_what_would_be_sent(tmp_path):
    rep = make_report(saved_to=tmp_path)
    rec = Recorder()
    out = []
    results = ntf.notify(rep, dry_run=True, env=FULL_ENV, email_sender=rec.email, telegram_sender=rec.telegram, out=out.append)
    assert rec.calls == []
    assert [(r.channel, r.status) for r in results] == [("email", "dry-run"), ("telegram", "dry-run")] and all(r.ok for r in results)
    printed = "\n".join(out)
    assert "[dry-run] email: would send '[synthetic] 2024-02-09: 3 BUY, 0 SELL, 0 HOLD'" in printed
    assert "2 recipient(s)" in printed and "smtp.example.test:587 (STARTTLS)" in printed
    assert "suggestion.html, suggestions.csv" in printed and "[dry-run] telegram: would send 1 message(s)" in printed
    assert rep.to_alert_text() in printed
    for secret in (SECRET_PW, SECRET_TOKEN, "alice@example.test", "me@example.test"):
        assert secret not in printed                                          # no credentials, no addresses


def test_dry_run_without_credentials_is_skipped_with_names_and_never_touches_the_transport():
    rec = Recorder()
    results = ntf.notify(make_report(), dry_run=True, env={}, email_sender=rec.email, telegram_sender=rec.telegram,
                         out=lambda s: None)
    assert rec.calls == [] and [r.status for r in results] == ["skipped", "skipped"]


def test_dry_run_uses_no_real_transport_even_when_none_is_injected(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("transport must not run in dry-run")

    monkeypatch.setattr(ntf, "_smtp_send", boom)
    monkeypatch.setattr(ntf, "_telegram_send", boom)
    results = ntf.notify(make_report(), dry_run=True, env=FULL_ENV, out=lambda s: None)
    assert [r.status for r in results] == ["dry-run", "dry-run"]


def test_ssl_port_is_reflected_in_the_dry_run_text():
    out = []
    ntf.notify(make_report(), channels=("email",), dry_run=True, env={**EMAIL_ENV, "SMTP_PORT": "465"}, out=out.append)
    assert "smtp.example.test:465 (SSL)" in "\n".join(out)


def test_results_text_lists_every_channel():
    text = ntf.results_text([ntf.ChannelResult("email", "sent", "2 recipient(s)"), ntf.ChannelResult("telegram", "skipped", "x")])
    assert "email: SENT - 2 recipient(s)" in text and "telegram: SKIPPED - x" in text


def test_importing_notify_loads_no_network_library():
    import subprocess
    import sys

    code = "import sys, core.notify; assert 'smtplib' not in sys.modules and 'urllib.request' not in sys.modules and 'requests' not in sys.modules"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=str(__import__('core.paths', fromlist=['x']).root_dir()))
    assert proc.returncode == 0, proc.stderr
