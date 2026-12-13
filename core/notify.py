"""Alerts by email (SMTP) and Telegram (Bot API). Credentials come from ENVIRONMENT VARIABLES ONLY.

Variables (the same names ``run.py doctor`` checks; only the names are ever printed):

* email:    ``SMTP_HOST``, ``SMTP_USER``, ``SMTP_PASSWORD``, ``ALERT_EMAIL_FROM``, ``ALERT_EMAIL_TO``
            (comma-separated list allowed) and ``SMTP_PORT`` (optional, default 587).
* Telegram: ``TELEGRAM_BOT_TOKEN``, ``TELEGRAM_CHAT_ID``.

There is no secrets file; nothing here writes a credential anywhere (not to reports, journals or
logs). Every error text that is returned or printed goes through ``mask_secrets`` first, which
replaces the values of the secret variables and anything shaped like a Telegram bot token.

SSL vs STARTTLS: ``SMTP_PORT == 465`` uses implicit SSL (``smtplib.SMTP_SSL``); any other port
(587 by default) connects in plain text and upgrades with ``STARTTLS`` before logging in. Plain
unencrypted login is never used.

Telegram messages are sent as PLAIN TEXT (no ``parse_mode``), so nothing needs escaping, and are
split into chunks of at most 4096 characters (on line boundaries where possible).

Transports are injectable for tests: ``send_email(..., sender=fn)`` calls
``fn(message: EmailMessage, config: SmtpConfig)`` and ``send_telegram(..., sender=fn)`` calls
``fn(token, chat_id, text)`` once per chunk. The real transports (``smtplib``, ``urllib``) are
imported lazily inside the default sender functions, so importing this module never touches the
network, and ``notify(..., dry_run=True)`` never calls any transport.
"""

from __future__ import annotations

import mimetypes
import os
import re
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

EMAIL_REQUIRED = ["SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_FROM", "ALERT_EMAIL_TO"]
EMAIL_OPTIONAL = ["SMTP_PORT"]
TELEGRAM_REQUIRED = ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"]
SECRET_VARS = ["SMTP_PASSWORD", "SMTP_USER", "TELEGRAM_BOT_TOKEN"]
DEFAULT_SMTP_PORT = 587
SSL_PORT = 465
TELEGRAM_LIMIT = 4096
TELEGRAM_API = "https://api.telegram.org"
TIMEOUT_SECONDS = 30
MASK = "***"

_TOKEN_RE = re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{20,}\b")
_BOT_URL_RE = re.compile(r"(/bot)[^/\s'\"]+")


class NotifyError(RuntimeError):
    """A send failed. The message is already masked."""


class MissingCredentials(NotifyError):
    """Required environment variables are not set; ``names`` lists them (names only)."""

    def __init__(self, channel: str, names: Sequence[str]):
        self.channel = channel
        self.names = list(names)
        super().__init__(f"{channel}: missing environment variable(s): {', '.join(self.names)}")


@dataclass(frozen=True)
class SmtpConfig:
    host: str
    port: int
    user: str
    password: str
    sender: str
    recipients: tuple

    @property
    def use_ssl(self) -> bool:
        return self.port == SSL_PORT

    def __repr__(self) -> str:  # never expose the password through repr / tracebacks
        return f"SmtpConfig(host={self.host!r}, port={self.port}, user={MASK}, password={MASK})"


@dataclass
class ChannelResult:
    channel: str
    status: str  # "sent" | "skipped" | "failed" | "dry-run"
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("sent", "dry-run")


# ---------------------------------------------------------------- helpers ---

def _environ(env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if env is None else env


def missing_vars(names: Sequence[str], env: Optional[Mapping[str, str]] = None) -> List[str]:
    e = _environ(env)
    return [n for n in names if not str(e.get(n, "")).strip()]


def mask_secrets(text: Any, env: Optional[Mapping[str, str]] = None) -> str:
    """Replace secret values (and token-shaped strings) in ``text`` with ``***``."""
    out = str(text)
    e = _environ(env)
    for name in SECRET_VARS + ["TELEGRAM_CHAT_ID"]:
        val = str(e.get(name, "")).strip()
        if len(val) >= 3:
            out = out.replace(val, MASK)
    out = _BOT_URL_RE.sub(r"\1" + MASK, out)
    return _TOKEN_RE.sub(MASK, out)


def _safe_error(exc: BaseException, env: Optional[Mapping[str, str]]) -> str:
    return f"{type(exc).__name__}: {mask_secrets(exc, env)}"


def smtp_config(env: Optional[Mapping[str, str]] = None) -> SmtpConfig:
    """Read the email settings; ``MissingCredentials`` lists missing names (no values)."""
    e = _environ(env)
    missing = missing_vars(EMAIL_REQUIRED, e)
    if missing:
        raise MissingCredentials("email", missing)
    raw_port = str(e.get("SMTP_PORT", "")).strip()
    try:
        port = int(raw_port) if raw_port else DEFAULT_SMTP_PORT
        if not 0 < port < 65536:
            raise ValueError
    except ValueError:
        raise NotifyError("email: SMTP_PORT must be a port number (587 for STARTTLS, 465 for SSL)") from None
    recipients = tuple(r.strip() for r in str(e["ALERT_EMAIL_TO"]).split(",") if r.strip())
    if not recipients:
        raise MissingCredentials("email", ["ALERT_EMAIL_TO"])
    return SmtpConfig(
        host=str(e["SMTP_HOST"]).strip(), port=port, user=str(e["SMTP_USER"]).strip(),
        password=str(e["SMTP_PASSWORD"]), sender=str(e["ALERT_EMAIL_FROM"]).strip(), recipients=recipients,
    )


def chunk_text(text: str, limit: int = TELEGRAM_LIMIT) -> List[str]:
    """Split ``text`` into pieces of at most ``limit`` characters, preferring line boundaries."""
    if limit < 1:
        raise ValueError("limit must be positive")
    if len(text) <= limit:
        return [text]
    chunks: List[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:  # a single over-long line is cut hard
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        candidate = line if not current else current + "\n" + line
        if len(candidate) > limit:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


# ------------------------------------------------------------------ email ---

def build_email(subject: str, body_text: str, body_html: Optional[str], attachments: Optional[Sequence[Any]],
                config: SmtpConfig) -> EmailMessage:
    """The ``EmailMessage`` that ``send_email`` sends (public so tests can inspect it)."""
    msg = EmailMessage()
    msg["Subject"] = " ".join(str(subject).split())  # no line breaks in headers
    msg["From"] = config.sender
    msg["To"] = ", ".join(config.recipients)
    msg.set_content(body_text)
    if body_html:
        msg.add_alternative(body_html, subtype="html")
    for item in attachments or []:
        path = Path(item)
        if not path.is_file():
            raise NotifyError(f"email: attachment not found: {path.name}")
        ctype, _ = mimetypes.guess_type(path.name)
        maintype, _, subtype = (ctype or "application/octet-stream").partition("/")
        msg.add_attachment(path.read_bytes(), maintype=maintype, subtype=subtype, filename=path.name)
    return msg


def _smtp_send(message: EmailMessage, config: SmtpConfig) -> None:
    """Default transport: smtplib, SSL on 465, STARTTLS otherwise. Never run by the tests."""
    import smtplib  # lazy: no network library is imported until a real send

    if config.use_ssl:
        import ssl

        with smtplib.SMTP_SSL(config.host, config.port, timeout=TIMEOUT_SECONDS,
                              context=ssl.create_default_context()) as smtp:
            smtp.login(config.user, config.password)
            smtp.send_message(message)
    else:
        import ssl

        with smtplib.SMTP(config.host, config.port, timeout=TIMEOUT_SECONDS) as smtp:
            smtp.ehlo()
            smtp.starttls(context=ssl.create_default_context())
            smtp.ehlo()
            smtp.login(config.user, config.password)
            smtp.send_message(message)


def send_email(
    subject: str,
    body_text: str,
    body_html: Optional[str] = None,
    attachments: Optional[Sequence[Any]] = None,
    env: Optional[Mapping[str, str]] = None,
    sender: Optional[Callable[[EmailMessage, SmtpConfig], None]] = None,
) -> EmailMessage:
    """Send one email and return the message. Raises ``MissingCredentials`` / ``NotifyError`` (masked)."""
    config = smtp_config(env)
    message = build_email(subject, body_text, body_html, attachments, config)
    transport = sender or _smtp_send
    try:
        transport(message, config)
    except NotifyError:
        raise
    except Exception as exc:
        raise NotifyError(f"email send failed: {_safe_error(exc, env)}") from None
    return message


# --------------------------------------------------------------- telegram ---

def _telegram_send(token: str, chat_id: str, text: str) -> None:
    """Default transport: Bot API ``sendMessage`` over HTTPS, plain text. Never run by the tests."""
    import json
    import urllib.request

    url = f"{TELEGRAM_API}/bot{token}/sendMessage"
    body = json.dumps({"chat_id": chat_id, "text": text, "disable_web_page_preview": True}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
        if resp.status != 200:
            raise NotifyError(f"telegram: HTTP {resp.status}")


def send_telegram(
    text: str,
    env: Optional[Mapping[str, str]] = None,
    sender: Optional[Callable[[str, str, str], None]] = None,
) -> List[str]:
    """Send ``text`` (plain text, chunked to <= 4096 chars). Returns the chunks sent."""
    e = _environ(env)
    missing = missing_vars(TELEGRAM_REQUIRED, e)
    if missing:
        raise MissingCredentials("telegram", missing)
    token = str(e["TELEGRAM_BOT_TOKEN"]).strip()
    chat_id = str(e["TELEGRAM_CHAT_ID"]).strip()
    transport = sender or _telegram_send
    chunks = chunk_text(text)
    for i, chunk in enumerate(chunks, start=1):
        try:
            transport(token, chat_id, chunk)
        except NotifyError:
            raise
        except Exception as exc:
            raise NotifyError(f"telegram send failed (part {i}/{len(chunks)}): {_safe_error(exc, env)}") from None
    return chunks


# ----------------------------------------------------------------- notify ---

def _report_subject(report: Any) -> str:
    c = report.counts()
    tag = f" [{report.label}]" if getattr(report, "label", "") else ""
    return f"[{report.strategy_name}] {report.as_of:%Y-%m-%d}: {c['BUY']} BUY, {c['SELL']} SELL, {c['HOLD']} HOLD{tag}"


def _report_attachments(report: Any) -> List[Path]:
    folder = getattr(report, "report_dir", None)
    if folder is None:
        return []
    return [p for p in (Path(folder) / "suggestion.html", Path(folder) / "suggestions.csv") if p.is_file()]


def notify(
    report: Any,
    channels: Sequence[str] = ("email", "telegram"),
    dry_run: bool = False,
    env: Optional[Mapping[str, str]] = None,
    email_sender: Optional[Callable[[EmailMessage, SmtpConfig], None]] = None,
    telegram_sender: Optional[Callable[[str, str, str], None]] = None,
    out: Callable[[str], None] = print,
) -> List[ChannelResult]:
    """Alert ``report`` (a ``SuggestionReport``) on the chosen channels; never raises.

    * Missing credentials: that channel is ``skipped`` and the message names the missing variables.
    * ``dry_run``: prints what WOULD be sent; no transport is called, nothing touches the network.
    * Email carries the full text, the HTML version and ``suggestion.html`` / ``suggestions.csv`` as
      attachments (when the report was saved); Telegram carries ``report.to_alert_text()``.
    """
    results: List[ChannelResult] = []
    for name in dict.fromkeys(str(c).strip().lower() for c in channels):
        try:
            if name == "email":
                results.append(_notify_email(report, dry_run, env, email_sender, out))
            elif name == "telegram":
                results.append(_notify_telegram(report, dry_run, env, telegram_sender, out))
            else:
                results.append(ChannelResult(name, "failed", "unknown channel (use email or telegram)"))
        except MissingCredentials as exc:
            results.append(ChannelResult(name, "skipped", str(exc)))
        except Exception as exc:  # a failed alert must never crash the run
            results.append(ChannelResult(name, "failed", mask_secrets(str(exc) or type(exc).__name__, env)))
    return results


def _notify_email(report, dry_run, env, sender, out) -> ChannelResult:
    config = smtp_config(env)  # raises MissingCredentials
    subject = _report_subject(report)
    attachments = _report_attachments(report)
    if dry_run:
        out(f"[dry-run] email: would send '{subject}' to {len(config.recipients)} recipient(s) via "
            f"{config.host}:{config.port} ({'SSL' if config.use_ssl else 'STARTTLS'}); "
            f"attachments: {', '.join(p.name for p in attachments) or 'none'}")
        out("[dry-run] email body:\n" + report.to_text())
        return ChannelResult("email", "dry-run", "not sent")
    send_email(subject, report.to_text(), report.to_html(), attachments, env=env, sender=sender)
    return ChannelResult("email", "sent", f"{len(config.recipients)} recipient(s)")


def _notify_telegram(report, dry_run, env, sender, out) -> ChannelResult:
    missing = missing_vars(TELEGRAM_REQUIRED, env)
    if missing:
        raise MissingCredentials("telegram", missing)
    text = report.to_alert_text()
    if dry_run:
        out(f"[dry-run] telegram: would send {len(chunk_text(text))} message(s):\n{text}")
        return ChannelResult("telegram", "dry-run", "not sent")
    chunks = send_telegram(text, env=env, sender=sender)
    return ChannelResult("telegram", "sent", f"{len(chunks)} message(s)")


def results_text(results: Sequence[ChannelResult]) -> str:
    """One line per channel for the terminal."""
    return "\n".join(f"  {r.channel}: {r.status.upper()}" + (f" - {r.detail}" if r.detail else "") for r in results)
