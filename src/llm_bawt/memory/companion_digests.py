"""Companion memory layer 2: faded weekly and monthly digests (TASK-2725 step 3).

A companion bot's prompt carries its newest ``summary_count`` conversation
summaries. Older summaries used to fall off a hard wall. Here they fold into
one digest per week, and weeks of a month that ended long enough ago fold into
one line per month, so the past compresses instead of disappearing.

Digests are kept per person: only conversations with the same user fold together.
Each digest records a hash of its sources. The rollup rebuilds a digest only
when its sources changed, and deletes one whose sources are gone. Planning and
rendering are pure functions; the store and the LLM call are thin shells.
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy import text
from ..prompt_text import prompt_text

from .companion_moments import person_key

logger = logging.getLogger(__name__)

TABLE = "companion_digests"
WEEK = "week"
MONTH = "month"
# A month folds into one line once this many days have passed since it ended,
# so roughly the last four to eight weeks stay at week detail.
MONTH_FOLD_AFTER_DAYS = 28
# Prompt budget for the whole "story so far" section.
BUDGET_TOKENS = 600
WEEKLY_PROMPT_KEY = "companion.digest.weekly"
MONTHLY_PROMPT_KEY = "companion.digest.monthly"


@dataclass(frozen=True)
class SourceSummary:
    id: str
    timestamp: float
    text: str
    user_id: str


@dataclass(frozen=True)
class Digest:
    period: str
    period_start: date
    content: str
    source_hash: str


@dataclass(frozen=True)
class Build:
    period: str
    period_start: date
    sources: tuple[str, ...]
    source_hash: str


def week_start(ts: float) -> date:
    day = datetime.fromtimestamp(ts, tz=UTC).date()
    return day - timedelta(days=day.weekday())


def month_start(day: date) -> date:
    return day.replace(day=1)


def _next_month(day: date) -> date:
    return date(day.year + (day.month == 12), day.month % 12 + 1, 1)


def _hash(parts: list[str]) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def _plan(wanted: dict[date, Build], existing: dict[date, Digest], period: str
          ) -> tuple[list[Build], list[tuple[str, date]]]:
    builds = [b for start, b in sorted(wanted.items())
              if start not in existing or existing[start].source_hash != b.source_hash]
    deletes = [(period, start) for start in sorted(existing) if start not in wanted]
    return builds, deletes


def plan_weeks(summaries: list[SourceSummary], keep_recent: int,
               existing: list[Digest]) -> tuple[list[Build], list[tuple[str, date]]]:
    """A week's digest covers exactly its summaries that left the prompt window."""
    ordered = sorted(summaries, key=lambda s: s.timestamp)
    faded = ordered[:-keep_recent] if keep_recent > 0 else ordered
    by_week: dict[date, list[SourceSummary]] = {}
    for s in faded:
        by_week.setdefault(week_start(s.timestamp), []).append(s)
    wanted = {
        start: Build(WEEK, start, tuple(s.text for s in rows),
                     _hash(sorted(s.id for s in rows)))
        for start, rows in by_week.items()
    }
    return _plan(wanted, {d.period_start: d for d in existing if d.period == WEEK}, WEEK)


def plan_months(weeks: list[Digest], existing: list[Digest], today: date
                ) -> tuple[list[Build], list[tuple[str, date]]]:
    """Fold the weeks of each month that ended at least MONTH_FOLD_AFTER_DAYS ago."""
    by_month: dict[date, list[Digest]] = {}
    for w in sorted(weeks, key=lambda d: d.period_start):
        if w.period != WEEK:
            continue
        month = month_start(w.period_start)
        if _next_month(month) + timedelta(days=MONTH_FOLD_AFTER_DAYS) <= today:
            by_month.setdefault(month, []).append(w)
    wanted = {
        start: Build(MONTH, start, tuple(w.content for w in rows),
                     _hash([w.content for w in rows]))
        for start, rows in by_month.items()
    }
    return _plan(wanted, {d.period_start: d for d in existing if d.period == MONTH}, MONTH)


def _label(d: Digest) -> str:
    if d.period == MONTH:
        return d.period_start.strftime("%B %Y")
    return f"Week of {d.period_start.day} {d.period_start.strftime('%b %Y')}"


def render(digests: list[Digest], budget_tokens: int = BUDGET_TOKENS,
           estimate: Callable[[str], int] | None = None) -> str:
    """Months, plus weeks of months not yet folded; newest kept first under budget."""
    est = estimate or (lambda s: max(1, len(s) // 4))
    folded = {d.period_start for d in digests if d.period == MONTH}
    shown = [d for d in digests if d.content.strip() and (
        d.period == MONTH or month_start(d.period_start) not in folded)]
    shown.sort(key=lambda d: (d.period_start, d.period == WEEK))
    heading = prompt_text("companion.story_heading")
    used = est(heading)
    lines: list[str] = []
    for d in reversed(shown):
        line = f"- {_label(d)}: {' '.join(d.content.split())}"
        cost = est(line)
        if used + cost > budget_tokens:
            break
        lines.insert(0, line)
        used += cost
    return heading + "\n" + "\n".join(lines) if lines else ""


# --------------------------------------------------------------------------- store

def ensure_schema(conn) -> None:
    if conn.dialect.name == "postgresql" and conn.execute(text(
            "SELECT 1 FROM pg_class c WHERE c.oid = to_regclass(:t) AND NOT EXISTS (SELECT 1 FROM "
            "pg_attribute a WHERE a.attrelid = c.oid AND a.attname = 'user_id' AND NOT a.attisdropped)"),
            {"t": TABLE}).scalar():
        # These digests mixed every person a bot talks to. They are derived
        # from the summaries, so the next roll-up rebuilds them per person.
        conn.execute(text(f"DROP TABLE {TABLE}"))
    conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            bot_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(100) NOT NULL,
            period VARCHAR(8) NOT NULL,
            period_start DATE NOT NULL,
            content TEXT NOT NULL,
            source_hash VARCHAR(64) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (bot_id, user_id, period, period_start)
        )
    """))


def load(conn, bot_id: str, user_id: str) -> list[Digest]:
    rows = conn.execute(text(
        f"SELECT period, period_start, content, source_hash FROM {TABLE} "
        "WHERE bot_id=:b AND user_id=:u ORDER BY period_start"),
        {"b": bot_id, "u": person_key(user_id)}).mappings()
    return [Digest(r["period"], _as_date(r["period_start"]), r["content"], r["source_hash"])
            for r in rows]


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _upsert(conn, bot_id: str, user_id: str, build: Build, content: str) -> None:
    conn.execute(text(f"""
        INSERT INTO {TABLE} (bot_id, user_id, period, period_start, content, source_hash)
        VALUES (:b, :u, :p, :s, :c, :h)
        ON CONFLICT (bot_id, user_id, period, period_start)
        DO UPDATE SET content=EXCLUDED.content, source_hash=EXCLUDED.source_hash,
                      updated_at=CURRENT_TIMESTAMP
    """), {"b": bot_id, "u": user_id, "p": build.period, "s": build.period_start, "c": content,
           "h": build.source_hash})


def _delete(conn, bot_id: str, user_id: str, period: str, start: date) -> None:
    conn.execute(text(f"DELETE FROM {TABLE} WHERE bot_id=:b AND user_id=:u AND period=:p AND period_start=:s"),
                 {"b": bot_id, "u": user_id, "p": period, "s": start})


def _load_summaries(conn, messages_table: str) -> list[SourceSummary]:
    rows = conn.execute(text(
        "SELECT m.id, m.timestamp, m.content, s.user_id "
        f"FROM {messages_table} m JOIN sessions s ON s.id = m.session_id "
        "WHERE m.role='summary' ORDER BY m.timestamp")).mappings()
    return [SourceSummary(str(r["id"]), float(r["timestamp"]), r["content"] or "", person)
            for r in rows if (person := person_key(r["user_id"]))]


# --------------------------------------------------------------------------- LLM

def write_digest(client: Any, config: Any, bot_id: str, build: Build) -> str | None:
    """One LLM call turning a period's sources into its digest text."""
    from ..models.message import Message
    from ..prompt_registry import PromptResolver
    from .summarization import summary_system_prompt

    if build.period == WEEK:
        key, variables = WEEKLY_PROMPT_KEY, {
            "week": f"week of {build.period_start.isoformat()}",
            "summaries": "\n\n".join(build.sources)}
    else:
        key, variables = MONTHLY_PROMPT_KEY, {
            "month": build.period_start.strftime("%B %Y"),
            "weeks": "\n".join(f"- {s}" for s in build.sources)}
    prompt = PromptResolver(config).render(
        key=key, variables=variables, scope_type="bot", scope_id=bot_id)
    try:
        response = client.query(
            messages=[Message(role="system", content=summary_system_prompt(config, bot_id=bot_id)),
                      Message(role="user", content=prompt)],
            max_tokens=200, temperature=0.3, plaintext_output=True, stream=False,
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Companion digest LLM call failed (%s %s): %s", build.period, build.period_start, e)
        return None
    content = " ".join((response or "").split())
    if not content or content.lower().startswith(("error:", "exception occurred")):
        return None
    return content


def roll_up(engine: Any, messages_table: str, bot_id: str, *, keep_recent: int,
            write: Callable[[Build], str | None], today: date | None = None) -> dict[str, int]:
    """Bring a bot's digests in line with its summaries, person by person. Returns counts."""
    today = today or datetime.now(UTC).date()
    stats = {"weeks_written": 0, "months_written": 0, "deleted": 0, "failed": 0}
    with engine.connect() as conn:
        ensure_schema(conn)
        summaries = _load_summaries(conn, messages_table)
        people = sorted({s.user_id for s in summaries} | {row[0] for row in conn.execute(text(
            f"SELECT DISTINCT user_id FROM {TABLE} WHERE bot_id=:b"), {"b": bot_id})})
        conn.commit()

    def apply(user_id: str, builds: list[Build], deletes: list[tuple[str, date]], counter: str) -> None:
        for build in builds:
            content = write(build)
            if not content:
                stats["failed"] += 1
                continue
            with engine.connect() as conn:
                _upsert(conn, bot_id, user_id, build, content)
                conn.commit()
            stats[counter] += 1
        if deletes:
            with engine.connect() as conn:
                for period, start in deletes:
                    _delete(conn, bot_id, user_id, period, start)
                conn.commit()
            stats["deleted"] += len(deletes)

    for user_id in people:
        with engine.connect() as conn:
            existing = load(conn, bot_id, user_id)
        theirs = [s for s in summaries if s.user_id == user_id]
        apply(user_id, *plan_weeks(theirs, keep_recent, existing), "weeks_written")
        with engine.connect() as conn:
            current = load(conn, bot_id, user_id)
        apply(user_id, *plan_months(current, current, today), "months_written")
    return stats


def load_section(engine: Any, bot_id: str, user_id: str, budget_tokens: int = BUDGET_TOKENS) -> str:
    """The rendered prompt section, or "" when the bot has no digests of this person yet."""
    with engine.connect() as conn:
        if conn.execute(text("SELECT to_regclass(:t)"), {"t": TABLE}).scalar() is None:
            return ""
        return render(load(conn, bot_id, user_id), budget_tokens)
