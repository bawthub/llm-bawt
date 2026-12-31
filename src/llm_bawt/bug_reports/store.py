"""Collected reports, and the bugs they are about.

``bugs`` has one row per bug and ``bug_reports`` one per report. A new report always starts as a bug of
its own, so one that can't be sorted is still seen. Sorting may then move it to a bug that was already
there, or mark it as junk. Once a person has changed a bug, sorting leaves its reports alone.
"""
from __future__ import annotations

import json
import re
import secrets
from typing import Any

from sqlalchemy import text

STATES = ("new", "reproduced", "planned", "fixed", "closed")
#: Junk goes after this long, and any report a year after it was sent. docs/PRIVACY.md says the same.
JUNK_DAYS, REPORT_DAYS = 30, 365
MAX_TEXT = 8192
#: Tries without a usable answer before a report is left as a bug of its own.
MAX_TRIES = 3
UNREADABLE = "Unreadable report"
_RECEIPT = re.compile(r"r_[A-Za-z0-9_-]{22}")


def fields(raw: str) -> dict[str, str]:
    """A report's own words by field; empty when the text isn't a report."""
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(body, dict):
        return {}
    # An escaped NUL or half a surrogate pair is valid JSON that PostgreSQL can't store.
    return {key: value.replace("\x00", "").encode("utf-8", "replace").decode() for key, value in body.items()
            if isinstance(value, str)}


def _version(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", value.split("-")[0]))


def add(conn, rows: list[dict[str, Any]]) -> list[str]:
    """Keep what the service handed over. Returns the receipts it may now forget."""
    seen = []
    for row in rows:
        receipt, raw = row.get("receipt"), row.get("text")
        if not isinstance(receipt, str) or not _RECEIPT.fullmatch(receipt):
            continue
        seen.append(receipt)
        if not isinstance(raw, str) or len(raw.encode("utf-8", "replace")) > MAX_TEXT or "\x00" in raw:
            continue
        if conn.execute(text("SELECT 1 FROM bug_reports WHERE receipt = :r"), {"r": receipt}).first():
            continue
        told = fields(raw)
        bug = f"b_{secrets.token_hex(6)}"
        conn.execute(text("INSERT INTO bugs (id, title) VALUES (:id, :title)"),
                     {"id": bug, "title": told.get("title", "").strip()[:120] or UNREADABLE})
        conn.execute(text("""
            INSERT INTO bug_reports (receipt, bug_id, sender, version, sent_at, body)
            VALUES (:r, :bug, :sender, :version, to_timestamp(:at / 1000.0), :body)"""),
            {"r": receipt, "bug": bug, "sender": str(row.get("sender"))[:64],
             "version": told.get("version", "")[:40], "at": int(row["at"]), "body": raw})
    return seen


# ---- sorting -------------------------------------------------------------------


def unsorted(conn, limit: int) -> list[dict[str, Any]]:
    """The oldest first, but one that went wrong before waits behind the rest."""
    return [dict(row) for row in conn.execute(text("""
        SELECT receipt, bug_id, version, body FROM bug_reports WHERE sorted_at IS NULL
        ORDER BY tries, sent_at, receipt LIMIT :n"""), {"n": limit}).mappings()]


def candidates(conn, report: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    """The bugs this report could be another report of, latest first.

    A version that already has the fix can't be about the fixed bug: that is a new one.
    """
    rows = conn.execute(text("""
        SELECT b.id, b.title, b.state, b.fixed_in,
               (SELECT body FROM bug_reports WHERE bug_id = b.id ORDER BY sent_at, receipt LIMIT 1) AS body
        FROM bugs b WHERE b.junk_at IS NULL AND b.state <> 'closed' AND b.id <> :own
          AND EXISTS (SELECT 1 FROM bug_reports r WHERE r.bug_id = b.id AND r.sorted_at IS NOT NULL)
        ORDER BY (SELECT max(sent_at) FROM bug_reports WHERE bug_id = b.id) DESC, b.id LIMIT :n"""),
        {"own": report["bug_id"], "n": limit}).mappings()
    return [dict(row) for row in rows
            if row["state"] != "fixed" or not row["fixed_in"] or _version(report["version"]) < _version(row["fixed_in"])]


def settle(conn, report: dict[str, Any], *, same_as: dict[str, Any] | None = None, junk: bool = False) -> bool:
    """Record how a report was sorted. ``same_as`` is one of its ``candidates``.

    False when a person got there first, or changed that bug since: then the report waits for the next pass.
    """
    # Locked before any report is touched, as ``change`` does, so what a person decides is seen or waits.
    now = {row["id"]: row for row in conn.execute(text("""
        SELECT id, state, fixed_in, junk_at FROM bugs WHERE id = ANY(:ids) ORDER BY id FOR UPDATE"""),
        {"ids": [report["bug_id"]] + ([same_as["id"]] if same_as else [])}).mappings()}
    if same_as:
        bug = now.get(same_as["id"])
        if bug is None or bug["junk_at"] or (bug["state"], bug["fixed_in"]) != (same_as["state"], same_as["fixed_in"]):
            return False
    done = conn.execute(text("""
        UPDATE bug_reports SET sorted_at = now(), bug_id = COALESCE(:to, bug_id)
        WHERE receipt = :r AND sorted_at IS NULL"""),
        {"r": report["receipt"], "to": same_as["id"] if same_as else None}).rowcount
    if done and same_as:
        conn.execute(text("""
            DELETE FROM bugs b WHERE b.id = :id
              AND NOT EXISTS (SELECT 1 FROM bug_reports r WHERE r.bug_id = b.id)"""), {"id": report["bug_id"]})
    elif done and junk:
        conn.execute(text("UPDATE bugs SET junk_at = now(), junk_by = 'model' WHERE id = :id"), {"id": report["bug_id"]})
    return bool(done)


def failed(conn, receipt: str) -> None:
    """One more try that led nowhere."""
    conn.execute(text("UPDATE bug_reports SET tries = LEAST(tries + 1, 1000) WHERE receipt = :r AND sorted_at IS NULL"),
                 {"r": receipt})


def give_up(conn, receipts: list[str]) -> None:
    """Leave those that had all their tries as bugs of their own."""
    conn.execute(text("UPDATE bug_reports SET sorted_at = now() WHERE receipt = ANY(:r) AND sorted_at IS NULL AND tries >= :max"),
                 {"r": receipts, "max": MAX_TRIES})


# ---- telling the senders ----------------------------------------------------------


def untold(conn, limit: int = 200) -> list[dict[str, Any]]:
    """Reports whose bug has moved on since the service was last told."""
    return [dict(row) for row in conn.execute(text("""
        SELECT r.receipt, b.state, b.fixed_in FROM bug_reports r JOIN bugs b ON b.id = r.bug_id
        WHERE (r.told_state, r.told_fixed_in) IS DISTINCT FROM (b.state, b.fixed_in)
        ORDER BY r.receipt LIMIT :n"""), {"n": limit}).mappings()]


def told(conn, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        conn.execute(text("UPDATE bug_reports SET told_state = :state, told_fixed_in = :fixed_in WHERE receipt = :receipt"), row)


def tidy(conn) -> None:
    conn.execute(text("DELETE FROM bugs WHERE junk_at < now() - make_interval(days => :d)"), {"d": JUNK_DAYS})
    conn.execute(text("DELETE FROM bug_reports WHERE sent_at < now() - make_interval(days => :d)"), {"d": REPORT_DAYS})
    conn.execute(text("DELETE FROM bugs b WHERE NOT EXISTS (SELECT 1 FROM bug_reports r WHERE r.bug_id = b.id)"))


# ---- reviewing -----------------------------------------------------------------


def listing(conn) -> list[dict[str, Any]]:
    """Every bug, the one reported last first."""
    rows = conn.execute(text("""
        SELECT b.id, b.title, b.state, b.fixed_in, b.note, b.task_ref, b.junk_at, b.junk_by,
               count(*) AS reports, count(DISTINCT r.sender) AS installs,
               array_agg(DISTINCT r.version) AS versions, min(r.sent_at) AS first_at, max(r.sent_at) AS last_at
        FROM bugs b JOIN bug_reports r ON r.bug_id = b.id GROUP BY b.id ORDER BY last_at DESC, b.id""")).mappings()
    return [{**row, "versions": sorted((v for v in row["versions"] if v), key=_version)} for row in rows]


def reports(conn, bug_id: str) -> list[dict[str, Any]]:
    """A bug's reports as they arrived, latest first."""
    return [dict(row) for row in conn.execute(text("""
        SELECT receipt, sender, sent_at, body FROM bug_reports WHERE bug_id = :id
        ORDER BY sent_at DESC, receipt"""), {"id": bug_id}).mappings()]


def change(conn, bug_id: str, values: dict[str, Any]) -> bool:
    """Set ``state``, ``fixed_in``, ``note``, ``task_ref`` or ``junk``. A person decided, so sorting stops."""
    values = dict(values)
    junk = values.pop("junk", None)
    parts = [f"{name} = :{name}" for name in ("state", "fixed_in", "note", "task_ref") if name in values]
    if junk is not None:
        parts += ["junk_at = now()", "junk_by = 'person'"] if junk else ["junk_at = NULL", "junk_by = NULL"]
    if not conn.execute(text(f"UPDATE bugs SET {', '.join(parts)} WHERE id = :id"), {**values, "id": bug_id}).rowcount:
        return False
    conn.execute(text("UPDATE bug_reports SET sorted_at = now() WHERE bug_id = :id AND sorted_at IS NULL"), {"id": bug_id})
    return True
