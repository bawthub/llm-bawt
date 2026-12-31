"""Reports this install's bots wrote, and what became of them.

A bot only ever drafts. ``send`` is reached by the person's own Send (``service/routes/bug_report_drafts.py``)
and passes on the exact text their popup showed.
"""
from __future__ import annotations

import json
import re
import secrets
from difflib import SequenceMatcher
from typing import Any

from sqlalchemy import text

from . import service
from .clean import LIMITS, Cleaner

FIELDS = ("format", "receipt", *LIMITS, "version", "platform", "install")
MAX_BYTES = 8 * 1024
#: An unsent draft goes after this long, everything else a year after it was written.
DRAFT_DAYS, KEPT_DAYS = 30, 365
#: While a send may still be under way, nobody asks whether it arrived.
SENDING_SECONDS = 60
CHECK_HOURS = 24
#: The service's answers that mean it kept nothing. Any other failure may have come after it did,
#: its own ``service_unavailable`` included.
REFUSALS = {(400, "invalid_report"), (400, "invalid_request"), (403, "blocked"), (409, "receipt_taken"),
            (429, "daily_limit"), (429, "try_later"), (503, "closed"), (503, "full")}
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+-]{0,39}")
_WORD = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")


class DraftError(Exception):
    """``code``, and for ``cleaned`` the texts as they should be."""

    def __init__(self, code: str, **more: Any) -> None:
        super().__init__(code)
        self.code, self.more = code, more


# ---- drafting ------------------------------------------------------------------


def _alike(one: str, other: str) -> float:
    return SequenceMatcher(None, one.casefold(), other.casefold(), autojunk=False).ratio()


def earlier(conn, user_id: str, fields: dict[str, str]) -> dict[str, Any] | None:
    """This person's report of the same bug, unless that one has been fixed since."""
    for row in conn.execute(text("""
            SELECT receipt, bot_id, state, title, happened, known_state FROM bug_report_drafts
            WHERE user_id = :user AND known_state IS DISTINCT FROM 'fixed'
            ORDER BY created_at DESC LIMIT 200"""), {"user": user_id}).mappings():
        if _alike(row["title"], fields["title"]) >= 0.8 or _alike(row["happened"], fields["happened"]) >= 0.85:
            return dict(row)
    return None


def draft(conn, clean: Cleaner, *, user_id: str, bot_id: str, texts: dict[str, str]) -> str:
    fields = {name: clean.field(name, texts.get(name, "")) for name in LIMITS}
    if not fields["title"] or not fields["happened"]:
        raise DraftError("missing")
    receipt = f"r_{secrets.token_urlsafe(16)}"
    conn.execute(text("""
        INSERT INTO bug_report_drafts (receipt, user_id, bot_id, title, asked, happened, expected, error)
        VALUES (:receipt, :user, :bot, :title, :asked, :happened, :expected, :error)"""),
        {"receipt": receipt, "user": user_id, "bot": bot_id, **fields})
    return receipt


def listing(conn, user_id: str, bot_id: str, limit: int = 20) -> list[dict[str, Any]]:
    return [dict(row) for row in conn.execute(text("""
        SELECT receipt, title, state, known_state, fixed_in, created_at FROM bug_report_drafts
        WHERE user_id = :user AND bot_id = :bot ORDER BY created_at DESC LIMIT :n"""),
        {"user": user_id, "bot": bot_id, "n": limit}).mappings()]


def read(conn, receipt: str, user_id: str) -> dict[str, Any]:
    row = conn.execute(text("SELECT * FROM bug_report_drafts WHERE receipt = :r AND user_id = :user"),
                       {"r": receipt, "user": user_id}).mappings().first()
    if row is None:
        raise DraftError("not_found")
    return dict(row)


def announce(engine, receipt: str, *, new: bool = False) -> None:
    """Show this person's open windows where the report is now, and the text that went. ``new`` opens its popup."""
    from ..redis_clients import publish_ui_event

    with engine.connect() as conn:
        row = conn.execute(text("SELECT user_id, bot_id, title, state, sent_body FROM bug_report_drafts WHERE receipt = :r"),
                           {"r": receipt}).mappings().first()
    if row:
        publish_ui_event(None, row["user_id"], {"_type": "bug_report_changed", "receipt": receipt, **row, "new": new})


def decline(conn, receipt: str, user_id: str) -> None:
    if not conn.execute(text("""
            UPDATE bug_report_drafts SET state = 'declined' WHERE receipt = :r AND user_id = :user
              AND state IN ('draft', 'declined')"""), {"r": receipt, "user": user_id}).rowcount:
        raise DraftError(f"already_{read(conn, receipt, user_id)['state']}")


# ---- sending -------------------------------------------------------------------


def _checked(body: str, receipt: str, clean: Cleaner) -> None:
    """Refuse a body that isn't this report written plainly, or that still holds something private."""
    try:
        report = json.loads(body)
        # The service stores only text written this one way, and what isn't shown must not leave.
        plain = isinstance(report, dict) and json.dumps(report, indent=2, ensure_ascii=False) == body
        size = len(body.encode())
    except (ValueError, RecursionError):
        raise DraftError("invalid") from None
    if not plain or sorted(report) != sorted(FIELDS) or report["receipt"] != receipt or type(report["format"]) is not int \
            or report["format"] != 1 or not all(isinstance(report[name], str) for name in FIELDS[1:]) \
            or not _VERSION.fullmatch(report["version"]) or not _WORD.fullmatch(report["platform"]) \
            or not _WORD.fullmatch(report["install"]):
        raise DraftError("invalid")
    for name in ("title", "happened"):
        if not report[name].strip():
            raise DraftError("missing", field=name)
    cleaned = {name: clean.text(report[name]) for name in LIMITS}
    if any(cleaned[name] != report[name] for name in LIMITS):
        raise DraftError("cleaned", fields=cleaned)
    for name, limit in LIMITS.items():
        if len(report[name].encode("utf-16-le")) > limit * 2:
            raise DraftError("too_long", field=name)
    if size > MAX_BYTES:
        raise DraftError("too_long")


def send(engine, clean: Cleaner, receipt: str, user_id: str, body: str) -> str:
    """Send exactly ``body``. Returns ``sent`` or ``unsure``; anything else raises and this try brought nothing.

    ``sent_body`` stays set while an earlier try may still arrive. Until that is settled only the same
    text can go again, so the report shown as sent is the one the service has, whichever try it took.
    """
    with engine.begin() as conn:
        conn.execute(text("SELECT 1 FROM bug_report_drafts WHERE receipt = :r FOR UPDATE"), {"r": receipt})
        before = read(conn, receipt, user_id)
        if before["state"] not in ("draft", "declined"):
            raise DraftError(f"already_{before['state']}")
        if before["sent_body"] is None:
            _checked(body, receipt, clean)
        elif body != before["sent_body"]:
            raise DraftError("already_tried", body=before["sent_body"])
        attempt = conn.execute(text("""
            UPDATE bug_report_drafts SET state = 'unsure', sent_body = :body, tried_at = now(), attempt = attempt + 1
            WHERE receipt = :r RETURNING attempt"""), {"r": receipt, "body": body}).scalar_one()
    answer: dict[str, Any] = {}
    code = "unsure"
    try:
        status, answer = service.public(engine, "POST", "/v1/reports", body)
        error = answer.get("error")
        if status in (200, 201) and answer.get("ok") is True:
            code = "sent"
        elif isinstance(error, str) and (status, error) in REFUSALS:
            code = error
    except service.ServiceError as failed:
        code = "unreachable" if failed.code == "not_sent" else "unsure"
    this = {"r": receipt, "n": attempt}
    with engine.begin() as conn:
        if code == "sent":
            # True whatever else happened meanwhile, so this isn't tied to the attempt.
            conn.execute(text("""
                UPDATE bug_report_drafts SET state = 'sent', sent_body = :body, sent_at = COALESCE(sent_at, now()),
                       checked_at = now(), known_state = COALESCE(known_state, 'received'), tried_at = NULL
                WHERE receipt = :r"""), {"r": receipt, "body": body})
        elif code == "unsure":
            conn.execute(text("UPDATE bug_report_drafts SET tried_at = NULL WHERE receipt = :r AND attempt = :n"), this)
        else:
            # An earlier try may still arrive, unless the service refuses the text itself.
            maybe = None if code == "invalid_report" else before["sent_body"]
            conn.execute(text("""
                UPDATE bug_report_drafts SET state = 'draft', sent_body = :body, tried_at = NULL
                WHERE receipt = :r AND attempt = :n AND state = 'unsure'"""), {**this, "body": maybe})
    if code not in ("sent", "unsure"):
        raise DraftError(code, **{key: answer[key] for key in ("field", "problem") if isinstance(answer.get(key), str)})
    return code


def check(engine, receipt: str, attempt: int) -> None:
    """Ask the service about one report: whether an unsettled try arrived, and what became of a sent one.

    ``attempt`` is the latest send when asking: a "not here" says nothing about a later one. Nor does it
    settle this one, which may still arrive: it can be sent again, and is asked about again (``due``).
    """
    status, answer = service.public(engine, "GET", f"/v1/reports/{receipt}")
    now = text("SELECT state FROM bug_report_drafts WHERE receipt = :r FOR UPDATE")
    with engine.begin() as conn:
        before = conn.execute(now, {"r": receipt}).scalar()
        if status == 200 and answer.get("state") in ("received", "reproduced", "planned", "fixed", "closed"):
            fixed_in = answer.get("fixed_in")
            conn.execute(text("""
                UPDATE bug_report_drafts SET state = 'sent', sent_at = COALESCE(sent_at, now()), checked_at = now(),
                       known_state = :state, fixed_in = :fixed_in, tried_at = NULL
                WHERE receipt = :r AND sent_body IS NOT NULL"""),
                {"r": receipt, "state": answer["state"],
                 "fixed_in": fixed_in if isinstance(fixed_in, str) and _VERSION.fullmatch(fixed_in) else None})
        elif status == 404 and answer.get("error") == "not_found":
            conn.execute(text("""
                UPDATE bug_report_drafts SET checked_at = now(), state = CASE state WHEN 'unsure' THEN 'draft' ELSE state END
                WHERE receipt = :r AND attempt = :n"""), {"r": receipt, "n": attempt})
        moved = conn.execute(now, {"r": receipt}).scalar() != before
    if moved:
        announce(engine, receipt)


def settled(engine, receipt: str, user_id: str) -> dict[str, Any]:
    """The report, after finding out about a send nobody heard back from."""
    with engine.connect() as conn:
        row = read(conn, receipt, user_id)
        if row["state"] == "unsure":
            ask = receipt in dict(_unsure(conn))
        else:
            ask = row["state"] != "sent" and row["sent_body"] is not None
    if not ask:
        return row
    try:
        check(engine, receipt, row["attempt"])
    except service.ServiceError:
        return row
    with engine.connect() as conn:
        return read(conn, receipt, user_id)


def _unsure(conn) -> list[tuple[str, int]]:
    return [(row.receipt, row.attempt) for row in conn.execute(text("""
        SELECT receipt, attempt FROM bug_report_drafts WHERE state = 'unsure'
          AND (tried_at IS NULL OR tried_at < now() - make_interval(secs => :s)) ORDER BY created_at"""),
        {"s": SENDING_SECONDS})]


def due(conn) -> list[tuple[str, int]]:
    """Sends nobody heard back from, each with its latest attempt. And, once a day, open reports and those
    back to unsent (or declined since) with a try that may have arrived after all."""
    return _unsure(conn) + [(row.receipt, row.attempt) for row in conn.execute(text("""
        SELECT receipt, attempt FROM bug_report_drafts
        WHERE (state = 'sent' AND known_state NOT IN ('fixed', 'closed')
               OR state IN ('draft', 'declined') AND sent_body IS NOT NULL)
          AND checked_at < now() - make_interval(hours => :h) ORDER BY checked_at"""), {"h": CHECK_HOURS})]


def tidy(conn) -> None:
    conn.execute(text("""
        DELETE FROM bug_report_drafts
        WHERE created_at < now() - make_interval(days => CASE state WHEN 'draft' THEN :draft ELSE :kept END)"""),
        {"draft": DRAFT_DAYS, "kept": KEPT_DAYS})
