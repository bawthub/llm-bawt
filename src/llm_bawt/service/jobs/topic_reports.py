"""Running topic reports (TASK-4073, TASK-4786): ask the bot, then keep what its turn told.

A report is an ordinary turn of the bot. The app queues the request like any other automatic message; the
bot looks for the stories with ``topic_report`` and answers in the chat. What the report says, costs and
used is read from that turn. The app never writes words for the bot: a turn that failed is a failed
report, which is asked for again a few times.

The scheduler looks when work commits, and every :data:`CHECK_SECONDS`, without a ``scheduled_jobs`` row
(``jobs.dreams`` says why).
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from ...bot_types import NATIVE_TURN, durable_agent_backend
from ...delivery.notice import announcer, send_system_notice
from ...statuses import TURN_STOPPED, TURN_SUCCEEDED
from ...topic_reports import history, reply, sources, store
from ...topic_reports.gather import FEED_WINDOW, MAX_OFFERED, Gathered, gather
from ...topic_reports.match import Event
from ...topic_reports.packet import link_key, same_story
from ...topic_reports.titles import is_cut
from ...utils.usage_call import collected
from .. import coming_up
from ..delivery_wait_reason import GATE_USER_STOP, reason_for, waiting_gate

log = logging.getLogger(__name__)

CHECK_SECONDS = 60
KIND = "TOPIC_REPORT"
REQUEST_KEY = "reports.request"
#: How many stories a report asks for at most, and how many earlier ones a quiet day offers.
MAX_ITEMS, MAX_EARLIER = 8, 3
#: Links kept for one story, to know it again in the bot's words.
MAX_LINKS = 12
#: How long stories may be collected, or a handed-over request may lack its turn, before the report counts as lost.
STALLED = timedelta(minutes=10)
NAMES_TOKENS = 1200


def view(conn, bot_id: str, user_id: str) -> dict[str, Any] | None:
    """The watch as the page shows it, with why its request hasn't started yet, if it hasn't."""
    shown = store.view(conn, bot_id, user_id)
    if shown and shown["report"]:
        shown["report"]["waiting"] = _waiting(conn, shown["report"], bot_id)
    return shown


def _waiting(conn, report: dict[str, Any], bot_id: str) -> dict[str, Any] | None:
    """What a report's request waits for in the bot's queue; None once it is being worked on.

    ``until`` is when a Stop's hold ends. Other holds end when their work is done, so they give no time.
    """
    if report["status"] not in store.OPEN or store.request_status(conn, report["id"]) != "QUEUED":
        return None
    gate = waiting_gate(conn, bot_id, own_chat=False)
    # Queued with nothing in its way, it starts at once.
    if gate is None and not store.is_working(conn, bot_id):
        return None
    reason = reason_for(gate)
    return {**reason, "until": gate.expires_at.astimezone(UTC).isoformat() if reason["gate"] == GATE_USER_STOP else None}


def request_moved(service: Any, delivery_id: str) -> None:
    """A report's request was queued, held, started or cancelled: finish the report or show where it stands."""
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    with engine.connect() as conn:
        row = next((row for row in store.open_reports(conn) if delivery_id in (row["delivery_id"], row["sent_id"])), None)
    if row is not None and not _settle(engine, row):
        publish(engine, row["bot_id"], row["user_id"])


def publish(engine, bot_id: str, user_id: str):
    """Send every open window the report as it now is."""
    from ...sessions.session_events import publish_topic_report

    with engine.connect() as conn:
        shown = view(conn, bot_id, user_id)
    if shown is not None:
        publish_topic_report(bot_id, user_id, shown)
    if shown is not None and shown["report"]:
        publish_saved(engine, user_id, shown["report"]["id"])
    else:
        coming_up.publish(engine, user_id.lower())
    return shown


def publish_saved(engine, user_id: str, report_id: str) -> None:
    """Send open pages a finished report as the week of reports lists it, and what the homepage says of it."""
    from ...redis_clients import publish_ui_event

    with engine.connect() as conn:
        saved = history.week(conn, user_id, now=datetime.now(UTC), report_id=report_id)
    if saved:
        publish_ui_event(None, user_id.lower(), {"_type": "topic_report_saved", "user_id": user_id.lower(), "report": saved[0]})
    coming_up.publish(engine, user_id.lower())


# ---- the stories ---------------------------------------------------------------


def _naming_model(service: Any, bot: Any):
    """``ask(prompt)`` on the bot's own model, with no tools and no conversation. A model on a subscription
    only works in the bot's own turns, so for that bot it is the model set for background jobs."""
    from ...model_catalog import bot_model_ref
    from ...models.message import Message
    from ..background_clients import resolve_background_model

    def ask(prompt: str) -> str:
        ref = bot_model_ref(service.config, bot) or service._resolve_request_model(None, bot.slug, False)[0]
        try:
            usable = resolve_background_model(service.config, ref) is not None
        except ValueError:
            usable = False
        if not usable:
            ref = None
        client, _ = service._get_background_client(model_override=ref, job="topic_reports", bot_id=bot.slug)
        if client is None:
            raise RuntimeError("no model can name what to look for")
        return client.query(messages=[Message(role="user", content=prompt)], plaintext_output=True, stream=False,
                            max_tokens=NAMES_TOKENS, temperature=0.3)
    return ask


def _story(number: int, event: Event, *, update: bool = False) -> dict[str, Any]:
    first = event.story
    return {"n": number, "title": first.title, "source": first.source, "url": first.url, "summary": first.summary,
            "published": first.published.isoformat() if first.published else None, "update": update,
            "earlier": False, "outlets": event.outlets, "also": [story.url for story in event.others][:MAX_LINKS]}


def _earlier(conn, watch, seen: list[tuple[str, str]], reported: list[str], now: datetime) -> list[dict[str, Any]]:
    """For a day with nothing new: a few stories an earlier report was offered and left out."""
    left = store.unshown(conn, watch, since=now - FEED_WINDOW[watch["cadence"]])
    left.sort(key=lambda row: is_cut(row[1]))
    waiting = {key for key, _, _ in left}
    known = [*reported, *(title for key, title in seen if key not in waiting)]
    stories: list[dict[str, Any]] = []
    for _, title, item in left:
        # A later report may have told the event in other words. Losing one too many here costs little.
        if len(stories) < MAX_EARLIER and not any(same_story(title, other, shared=0.5) for other in known):
            known.append(title)
            stories.append({"n": len(stories) + 1, "title": title, "source": item["source"], "url": item["url"],
                            "summary": "", "published": item.get("published"), "update": False, "earlier": True,
                            "outlets": [item["source"]], "also": []})
    return stories


def _reported(conn, watch) -> list[str]:
    return [item["text"] for told in store.recent_told(conn, watch["id"]) for item in told["items"]]


def _look(service, engine, bot, watch, look_for: Iterable[str] = ()) -> tuple[dict[str, Any], list[dict], list[str]]:
    """``(stories and whether the sources answered, what each source did, headlines reported before)``."""
    now = datetime.now(UTC)
    with engine.connect() as conn:
        seen = store.seen_stories(conn, watch["id"])
        reported = _reported(conn, watch)
    with collected() as calls:
        found: Gathered = asyncio.run(gather(
            service.config, sources.resolve(watch["topic"]), now=now, cadence=watch["cadence"],
            ask=_naming_model(service, bot), look_for=look_for, seen_keys={key for key, _ in seen}, seen_titles=[title for _, title in seen]))
    # News on a story already told comes first: the reader is following it.
    offered = [*((event, True) for event in found.told), *((event, False) for event in found.events)][:MAX_OFFERED]
    stories = [_story(number, event, update=update) for number, (event, update) in enumerate(offered, start=1)]
    if not stories and found.answered:
        with engine.connect() as conn:
            stories = _earlier(conn, watch, seen, reported, now)
    return {"answered": found.answered, "stories": stories, "calls": _cost(calls)}, found.used(), reported


def _cost(calls: list[dict[str, Any]]) -> dict[str, Any] | None:
    """What the bot's model used while the stories were collected; ``cost_usd`` is None when it isn't known."""
    if not calls:
        return None
    costs = [call["cost_usd"] for call in calls]
    return {"input_tokens": sum(call[key] for call in calls for key in ("input_tokens", "cache_read_tokens", "cache_write_tokens")),
            "output_tokens": sum(call["output_tokens"] for call in calls),
            "cost_usd": None if None in costs else float(sum(costs))}


def _given(gathered: dict[str, Any], used: list[dict], reported: list[str]) -> dict[str, Any]:
    """The stories as the bot reads them."""
    return {
        "stories": [{key: story[key] for key in ("n", "title", "source", "url", "published", "summary")}
                    | {"outlets": len(story["outlets"])}
                    | {mark: True for mark in ("update", "earlier") if story[mark]} for story in gathered["stories"]],
        "already_reported": reported,
        "sources": {"used": [source["label"] for source in used if source["found"]],
                    "failed": {source["label"]: source["error"] for source in used if source["error"]}},
        **({} if gathered["answered"] else {"problem": "The news search isn't working right now, so nobody knows whether there is news."}),
    }


def find_stories(service: Any, bot_id: str, user_id: str, turn_id: str | None,
                 look_for: Iterable[str] = ()) -> dict[str, Any] | None:
    """What is new on a watch's topic since its last report, or None without a watch.

    For the turn a report was asked of, this is its report's record. For someone who asks in between,
    nothing is remembered as told, so the next report is still complete. ``look_for`` are names the bot gave.
    """
    from ...bots import BotManager
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    with engine.connect() as conn:
        making = store.being_made(conn, bot_id, user_id, turn_id) if turn_id else None
        watch = making[0] if making else store.get(conn, bot_id, user_id)
    if watch is None:
        return None
    report = making[1] if making else None
    if report:
        watch = {**watch, "topic": report["topic"]}  # it may have been changed since the request
        if report["gathered"]:  # it looked before in this turn
            with engine.connect() as conn:
                reported = _reported(conn, watch)
            return {"topic": sources.resolve(watch["topic"]).label, **_given(report["gathered"], report["sources"], reported)}
    gathered, used, reported = _look(service, engine, BotManager(service.config).get_bot(bot_id), watch, look_for)
    if report:
        with engine.begin() as conn:
            store.set_gathered(conn, report["id"], gathered=gathered, sources=used)
        publish(engine, bot_id, user_id)
    return {"topic": sources.resolve(watch["topic"]).label, **_given(gathered, used, reported)}


# ---- asking --------------------------------------------------------------------


def _calls_tools(service, bot) -> bool:
    from ...model_catalog import bot_model_ref

    if durable_agent_backend(bot):
        return True
    ref = bot_model_ref(service.config, bot) or service._resolve_request_model(None, bot.slug, False)[0]
    return bool(bot.uses_tools) and service.config.get_tool_format(model_alias=ref) != "none"


def _request(engine, service, watch, report, *, stories: dict[str, Any] | None) -> tuple[str, dict[str, str]]:
    """The request the bot gets, and the person sees, in its chat; and what else to send with it."""
    from ...prompts.text import prompt_text
    from .. import first_run

    topic = sources.resolve(report["topic"])
    zone = ZoneInfo(watch["timezone"])
    facts = [f"Next report: {store.when(watch['due_at'], watch['timezone'], datetime.now(UTC))}."]
    hello = first_run.owes_hello(service.config, watch["bot_id"], watch["user_id"])
    with engine.begin() as conn:
        weekly = not hello and store.offer_weekly(conn, watch)
    more: dict[str, str] = {}
    if hello:
        ask, more = first_run.hello(service.config, watch["bot_id"], watch["user_id"], report=True)
        facts.append(ask)
    elif weekly:
        facts.append("They haven't opened the last three reports. Offer, in one sentence at the end, to send"
                     " these once a week instead.")
    if stories is None:
        how = ("First call the topic_report tool once with find_stories=true and look_for. It searches every source"
               " connected here. look_for is up to 12 short searches that cover every part of the topic: the names its"
               " headlines use, such as companies, products, people or teams, or a subject in two or three words.")
    else:
        how = "The app searched every source connected here for you and found this:\n" + json.dumps(stories, ensure_ascii=False)
    local = report["slot"].astimezone(zone)
    return prompt_text(REQUEST_KEY, watch["bot_id"], {
        "topic": topic.label, "cadence": watch["cadence"].capitalize(), "date": f"{local:%A}, {local:%B} {local.day}",
        "span": "the last week" if watch["cadence"] == "weekly" else "the last 24 hours",
        "max_items": str(MAX_ITEMS), "stories": how, "facts": "\n".join(f"- {fact}" for fact in facts)}), more


def _ask(engine, service, bot, watch, report, *, stories: dict[str, Any] | None = None) -> None:
    request, more = _request(engine, service, watch, report, stories=stories)
    with engine.begin() as conn:
        sent = send_system_notice(
            service.dispatcher.store, bot.slug, request,
            key=f"topic-report:{report['id']}:{report['attempt']}", kind=KIND, user=watch["user_id"],
            metadata={"topic_report": {"report_id": report["id"]}, **more,
                      **({} if durable_agent_backend(bot) else {NATIVE_TURN: True})},
            connection=conn)
        store.set_asked(conn, report["id"], sent[0].id)
    announcer(service.dispatcher)(*sent)


def ask_for_report(service: Any, bot_id: str, user_id: str) -> bool:
    """Ask for one due report. False when there was nothing to do."""
    from ...bots import BotManager
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    with engine.begin() as conn:
        opened = store.begin(conn, bot_id, user_id, now=datetime.now(UTC))
    if opened is None:
        return False
    watch, report = opened
    try:
        bot = BotManager(service.config).get_bot(bot_id)
        if bot is None:
            raise LookupError(f"bot {bot_id} is gone")
        if _calls_tools(service, bot):
            _ask(engine, service, bot, watch, report)
        else:
            publish(engine, bot_id, user_id)
            gathered, used, reported = _look(service, engine, bot, watch)
            with engine.begin() as conn:
                still_open = store.set_gathered(conn, report["id"], gathered=gathered, sources=used)
            if still_open:
                _ask(engine, service, bot, watch, report, stories=_given(gathered, used, reported))
    except Exception:
        with engine.begin() as conn:
            store.finish(conn, report["id"], status="failed", now=datetime.now(UTC), again=True)
        raise
    finally:
        publish(engine, bot_id, user_id)
    return True


# ---- keeping what it told ------------------------------------------------------


def _outcome(row: dict[str, Any], now: datetime) -> dict[str, Any] | None:
    """How a report ended, for ``store.finish``, or None while it is still being made."""
    try:
        return _ending(row, now)
    except Exception:  # noqa: BLE001 - one report that can't be read must not hold up the others
        log.exception("Topic report %s could not be read", row["id"])
        return {"turn_id": row["turn_id"], "message_id": None, "status": "failed", "again": True}


def _ending(row: dict[str, Any], now: datetime) -> dict[str, Any] | None:
    turn = {"turn_id": row["turn_id"], "message_id": None}
    if row["delivery_id"] is None:
        # Its stories are still being collected, unless the app was restarted meanwhile.
        return {**turn, "status": "failed", "again": True} if now - row["updated_at"] > STALLED else None
    if row["resend"]:
        return None
    if row["delivery_status"] in (None, "CANCELLED"):
        return {**turn, "status": "failed"}
    if row["ended_at"] is None:
        # A request that was handed over but never became a turn has nothing left to end it.
        lost = row["delivery_status"] == "FAILED" or (
            row["delivery_status"] == "DELIVERED" and row["turn_id"] is None and now - row["updated_at"] > STALLED)
        return {**turn, "status": "failed", "again": True} if lost else None
    if row["turn_status"] in TURN_STOPPED:
        return {**turn, "status": "failed"}
    if row["turn_status"] not in TURN_SUCCEEDED or row["error_text"] or not (row["response_text"] or "").strip():
        return {**turn, "status": "failed", "again": True}
    turn["message_id"] = row["assistant_message_id"]
    given = row["gathered"].get("stories", [])
    items, used = reply.told(row["response_text"], given)
    if not items and not row["gathered"]:  # it never looked
        return {**turn, "status": "failed", "again": True}
    status = "written" if items else "nothing_new" if row["gathered"]["answered"] else "no_sources"
    seen = [(link_key(url), story["title"], None if story["n"] in used or url != story["url"] else reply.item(story))
            for story in given for url in (story["url"], *story["also"])]
    seen += [(link_key(item["url"]), item["text"], None) for item in items]
    return {**turn, "status": status, "items": items, "again": status == "no_sources",
            "seen": list({key: (key, title, item) for key, title, item in seen}.values())}


def _settle(engine, row: dict[str, Any]) -> bool:
    """Finish one report if its turn has ended. False if it hadn't, or was finished already."""
    now = datetime.now(UTC)
    if (outcome := _outcome(row, now)) is None:
        return False
    with engine.begin() as conn:
        done = store.finish(conn, row["id"], now=now, **outcome)
    if done:
        publish(engine, row["bot_id"], row["user_id"])
    return done


def settle(service: Any) -> int:
    """Finish every report whose turn has ended. Returns how many."""
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    with engine.connect() as conn:
        rows = store.open_reports(conn)
    return sum(_settle(engine, row) for row in rows)


# ---- when ----------------------------------------------------------------------


def any_due(service: Any) -> bool:
    from ...utils.db import get_shared_engine

    now = datetime.now(UTC)
    with get_shared_engine(service.config).connect() as conn:
        return bool(store.due_watches(conn, now)) or any(_outcome(row, now) for row in store.open_reports(conn))


def run_due(service: Any) -> dict[str, Any]:
    """Settle what ended and ask for what is due. The result names no story."""
    from ...utils.db import get_shared_engine
    from ..health.maintenance import safe_detail

    result: dict[str, Any] = {"settled": settle(service), "reports": 0, "failed": []}
    with get_shared_engine(service.config).connect() as conn:
        due = store.due_watches(conn, datetime.now(UTC))
    for bot_id, user_id in due:
        try:
            result["reports"] += ask_for_report(service, bot_id, user_id)
        except Exception as error:  # noqa: BLE001 - tried again later; the next one still runs
            log.exception("Topic report for bot %s failed", bot_id)
            result["failed"].append(f"{type(error).__name__}: {safe_detail(error)}")
    if not (due or result["settled"]):
        return {"skipped": True, "reason": "No report is due"}
    if result["failed"] and not result["reports"]:
        result["error"] = result["failed"][0]
    return result


def run_soon(service: Any, bot_id: str, user_id: str) -> None:
    """Ask for this user's due report now, on its own thread."""
    def run() -> None:
        try:
            ask_for_report(service, bot_id, user_id)
        except Exception:  # noqa: BLE001 - kept as failed above; the scheduler tries again
            log.exception("Topic report for bot %s failed", bot_id)

    threading.Thread(target=run, name="topic-report", daemon=True).start()
