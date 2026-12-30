"""What this BawtHub spent over a period: chat and background together (TASK-4436).

``api_balance_ledger`` is the record: one row per pay-per-use charge, whether a
chat reply, a background call, a picture or a live call, kept even after the
chat is deleted. Subscriptions and local models never enter it, so no dollars
are invented for them. The per-job split comes from ``utility_usage``.

Aggregates only: no bot and no content.
"""
from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import text

from .balance import SOURCE_MAINTENANCE

logger = logging.getLogger(__name__)

MAX_DAYS = 90
BALANCE_WAIT_SECONDS = 6
DELETED_CHAT_MODEL = "not kept (the chat was deleted)"
#: What a second or later API key adds to its provider and access path.
NUMBERED_KEY = r"-[0-9]+$"
OTHER_JOBS = "other background work"
TEST_SCRIPTS = "bot test scripts"
#: A script a bot wrote for a task names itself after it: "task-3470-check", "robin-4435-trial".
_SCRIPT = re.compile(r"[a-z][-_]?\d{3,}")
#: BawtHub's own jobs in plain words. ``caller`` is free text on /v1/llm/complete
#: and may name a bot or a project, so any other value is only ever "other".
JOB_NAMES = {
    "bot_prompt": "writing a bot's instructions",
    "consolidation": "memory upkeep",
    "dreams": "dreams",
    "guidance-run": "guidance",
    "history_summarization": "chat summaries",
    "history_summary_rebuild": "chat summaries",
    "image": "pictures",
    "image_captions": "image descriptions",
    "live_voice": "live calls",
    "memory_update": "memory upkeep",
    "profile_maintenance": "profile upkeep",
    "profile_summary": "profile upkeep",
    "prompt_expansion": "picture prompts",
    "recall": "looking up past chats",
    "refine": "polishing messages",
    "session_seed_summary": "chat summaries",
    "stt-cleanup": "speech cleanup",
    "task_regenerate": "task writing",
    "title": "chat titles",
    "topic_reports": "news reports",
    "video": "videos",
    "web_search": "web search",
}


def job_name(caller: str | None) -> str | None:
    """A recorded job in plain words; None when the call named none."""
    if caller is None or caller == "llm_complete":  # what a call that names no job is stored under
        return None
    return JOB_NAMES.get(caller) or (TEST_SCRIPTS if _SCRIPT.search(caller) else OTHER_JOBS)


def _moment(raw: str, zone: ZoneInfo, *, end: bool) -> datetime:
    """A date or date-time as the user means it; an end date includes that day."""
    raw = raw.strip()
    try:
        day = date.fromisoformat(raw)
    except ValueError:
        when = datetime.fromisoformat(raw)
        return (when if when.tzinfo else when.replace(tzinfo=zone)).astimezone(timezone.utc)
    day += timedelta(days=int(end))
    return datetime(day.year, day.month, day.day, tzinfo=zone).astimezone(timezone.utc)


def period(*, days: int, since: str | None, until: str | None, zone: ZoneInfo,
           now: datetime | None = None) -> tuple[datetime, datetime]:
    """UTC [start, end) of the asked period. ``days`` are the user's own days, today included."""
    now = now or datetime.now(timezone.utc)
    try:
        end = min(_moment(until, zone, end=True), now) if until else now
        if since:
            start = _moment(since, zone, end=False)
        else:
            last_day = (end - timedelta(microseconds=1)).astimezone(zone).date()  # midnight ends the day before
            start = _moment((last_day - timedelta(days=days - 1)).isoformat(), zone, end=False)
    except ValueError:
        raise ValueError("since and until must look like 2026-05-31 or 2026-05-31T21:00") from None
    if start >= end:
        raise ValueError("since must be in the past and before until")
    if end - start > timedelta(days=MAX_DAYS + 1):
        raise ValueError(f"The period can be at most {MAX_DAYS} days")
    return start, end


def unmetered_unknown_refs(catalog: Any) -> list[str]:
    """Catalog models whose billing nobody knows (a custom endpoint): never in the ledger."""
    from ..turn_usage import access_path_snapshot, classify_turn_cost
    from .balance import balance_adapter_for_path

    return [e.ref for e in (catalog.endpoints() if catalog is not None else ())
            if balance_adapter_for_path(e.access_path.key) is None
            and classify_turn_cost({"access_path": access_path_snapshot(catalog, e.ref)})["cost_kind"] == "unknown"]


def spending(conn, *, start: datetime, end: datetime, unknown_refs: list[str],
             paths: list[str]) -> dict[str, Any]:
    """Recorded dollars in [start, end): totals, by provider and model, and by background job.

    ``paths`` is :func:`ledgered_paths`, read before ``conn`` is taken: it can
    need a connection of its own.
    """
    from ...providers.key_accounts import names
    from . import get_adapter, list_providers

    # Every key of a provider counts, one removed since then too (TASK-4548).
    span = {"start": start, "end": end, "maint": SOURCE_MAINTENANCE, "numbered": NUMBERED_KEY}
    rows = conn.execute(text("""
        SELECT l.provider, l.source = :maint AS background,
               CASE WHEN l.source = :maint THEN l.usage_json::jsonb ->> 'model'
                    WHEN t.id IS NULL THEN :deleted
                    ELSE COALESCE(l.usage_json::jsonb ->> 'model', split_part(t.model, '@', 1)) END AS model,
               COUNT(*) AS calls, COALESCE(SUM(l.cost_usd), 0) AS cost,
               COUNT(*) FILTER (WHERE l.cost_usd IS NULL) AS unpriced,
               -- A reply that moved between two paid routes has two charges and is one reply.
               COUNT(*) FILTER (WHERE split_part(l.turn_id, '#', 1) <> l.turn_id AND EXISTS (
                   SELECT 1 FROM api_balance_ledger o WHERE o.turn_id = split_part(l.turn_id, '#', 1))) AS repeats,
               COUNT(*) FILTER (WHERE l.cost_usd IS NULL AND split_part(l.turn_id, '#', 1) <> l.turn_id AND EXISTS (
                   SELECT 1 FROM api_balance_ledger o WHERE o.turn_id = split_part(l.turn_id, '#', 1)
                      AND o.cost_usd IS NULL)) AS unpriced_repeats
        FROM api_balance_ledger l
        LEFT JOIN turn_logs t ON t.id = split_part(l.turn_id, '#', 1) AND l.source <> :maint
        WHERE regexp_replace(l.provider, :numbered, '') = ANY(:providers) AND l.turn_created_at >= :start AND l.turn_created_at < :end
        GROUP BY 1, 2, 3 ORDER BY cost DESC, calls DESC
    """), {**span, "deleted": DELETED_CHAT_MODEL, "providers": list_providers()}).mappings().all()
    unknown = {
        table: conn.execute(text(f"""
            SELECT COUNT(*) FROM {table} WHERE model = ANY(:refs) AND created_at >= :start AND created_at < :end
        """), {**span, "refs": unknown_refs}).scalar_one() if unknown_refs else 0
        for table in ("turn_logs", "utility_usage")
    }
    # Stopped waiting before the provider answered: it may have billed the call, and nothing says how much.
    unknown["utility_usage"] += conn.execute(text("""
        SELECT COUNT(*) FROM utility_usage WHERE created_at >= :start AND created_at < :end
          AND outcome = 'timeout' AND cost_usd IS NULL AND regexp_replace(split_part(model, '@', 2), :numbered, '') = ANY(:paths)
    """), {**span, "paths": paths}).scalar_one()
    jobs = conn.execute(text("""
        SELECT u.caller AS job, COUNT(*) AS calls, SUM(u.cost_usd) AS cost FROM utility_usage u
        WHERE u.created_at >= :start AND u.created_at < :end AND u.cost_usd > 0
          AND regexp_replace(split_part(u.model, '@', 2), :numbered, '') = ANY(:paths)
        GROUP BY 1
    """), {**span, "paths": paths}).mappings().all()

    by_job: dict[str, list] = {}
    for row in jobs:
        total = by_job.setdefault(job_name(row["job"]) or OTHER_JOBS, [0, 0])
        total[0] += row["calls"]
        total[1] += row["cost"]

    def part(background: bool, count: str, table: str) -> dict[str, Any]:
        mine = [r for r in rows if r["background"] is background]
        return {"cost_usd": _usd(sum(r["cost"] for r in mine)),
                count: sum(r["calls"] - r["repeats"] for r in mine) + unknown[table],
                "without_a_known_price": sum(r["unpriced"] - r["unpriced_repeats"] for r in mine) + unknown[table]}

    by_provider: dict[str, Any] = {}
    for row in rows:
        by_provider[row["provider"]] = by_provider.get(row["provider"], 0) + row["cost"]
    key_names = names(conn)
    by_key = [{"key_id": key_id, "provider": provider, "name": key_names[key_id], "cost_usd": _usd(cost)}
              for provider, cost in by_provider.items()
              if (key_id := get_adapter(provider).connection_id) in key_names]
    return {
        "recorded_total_usd": _usd(sum(r["cost"] for r in rows)),
        "chat": part(False, "replies", "turn_logs"),
        "background": part(True, "calls", "utility_usage"),
        "by_provider": {provider: _usd(cost) for provider, cost in by_provider.items()},
        "by_key": by_key,
        "by_model": [{"model": r["model"], "provider": r["provider"],
                      "kind": "background" if r["background"] else "chat", "calls": r["calls"],
                      "cost_usd": _usd(r["cost"]), "without_a_known_price": r["unpriced"]} for r in rows[:15]],
        "background_jobs": [{"job": job, "calls": calls, "cost_usd": _usd(cost)}
                            for job, (calls, cost) in sorted(by_job.items(), key=lambda item: -item[1][1])],
    }


def _usd(amount: Any) -> float:
    return round(float(amount), 6)


def ledgered_paths() -> list[str]:
    """Access paths whose charges enter the ledger. May read the database."""
    from . import get_adapter, list_providers

    return [path for provider in list_providers() if (adapter := get_adapter(provider)).balance_mode
            for path in adapter.access_path_keys]


async def balances(providers: list[str]) -> list[dict[str, Any]]:
    """What is left at each paid provider now. One that can't be read in time is left out."""
    from . import get_usage

    async def read(provider: str) -> dict[str, Any] | None:
        try:
            report = await asyncio.wait_for(get_usage(provider), BALANCE_WAIT_SECONDS)
        except Exception as error:  # noqa: BLE001 — a balance is extra; the totals still answer
            logger.warning("Balance of %s not read for the spending report: %s", provider, type(error).__name__)
            return None
        if report is None or report.balance is None:
            return None
        whole_account = report.balance.source == "provider_reported"
        return {"provider": provider, "name": report.display_name,
                "left_now_usd": round(report.balance.remaining_usd, 2),
                "covers": (f"The whole {report.display_name} account. Anything else using that account or its "
                           "keys, on any app or computer, lowers it too." if whole_account else
                           "An estimate: the amount entered by hand, less what BawtHub recorded since.")}

    return [found for found in await asyncio.gather(*map(read, providers)) if found]


NOTES = (
    "These are the pay-per-use model charges BawtHub recorded in the period: chat, background work, pictures and "
    "live calls. Paid web and X searches are not included. The reply being written now is not in it yet.",
    "A drop in a provider's balance beyond this total is not explained by BawtHub's records: those calls "
    "without a price, or something else using the account, may be the reason, and "
    "BawtHub can't tell which. The rest is only on the provider's own website, which the user can open themselves: "
    "say so and stop there. Don't use or ask for access to their computer, or look for their keys, to find it.",
    "Calls without a known price, or cut off before the provider gave one, are counted but add no dollars, so with "
    "any of those BawtHub's real spending may be higher than the total.",
    "background_jobs is a separate estimate that leaves out pictures and live calls, so it need not add up to the "
    "background total.",
    "Subscriptions and models on this computer have no charge per call and are left out.",
)
