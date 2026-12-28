"""Running topic reports (TASK-4073): collect, write, post.

The scheduler looks every :data:`CHECK_SECONDS`, without a ``scheduled_jobs``
row (``jobs.dreams`` says why). Setup, Start reports and Try now call
:func:`run_soon` so nobody waits for its next look.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import text

from ...topic_reports import news, packet, sources, store, titles, writer
from ...utils.bot_partition import sanitize_table_name
from .. import coming_up

log = logging.getLogger(__name__)

#: How old a typed topic's story may be: since the last report, and a little for a run that starts late.
WINDOW = {"daily": timedelta(hours=26), "weekly": timedelta(days=7, hours=2)}
#: The ready-made topics' feeds are quieter, so a story missed on one day still comes later.
FEED_WINDOW = {"daily": timedelta(days=3), "weekly": timedelta(days=8)}
CHECK_SECONDS = 60


def _own_model(service: Any, bot: Any):
    """``ask(prompt)`` on the bot's own model, with no tools and no conversation."""
    from ...model_catalog import bot_model_ref
    from ...models.message import Message

    ref = bot_model_ref(service.config, bot) or service._resolve_request_model(None, bot.slug, False)[0]
    client, _ = service._get_background_client(model_override=ref, job="topic_reports", bot_id=bot.slug)
    if client is None:
        raise writer.ReportFailed("the bot's model can't be called outside a conversation")
    return lambda prompt: client.query(
        messages=[Message(role="user", content=prompt)], plaintext_output=True, stream=False,
        max_tokens=writer.MAX_TOKENS, temperature=0.3)


def publish(engine, bot_id: str, user_id: str, message: dict[str, Any] | None = None):
    """Send every open window the report as it now is, and its new chat message."""
    from ...sessions.session_events import publish_topic_report

    with engine.connect() as conn:
        shown = store.view(conn, bot_id, user_id)
    if shown is not None:
        publish_topic_report(bot_id, user_id, shown, message)
    coming_up.publish(engine, user_id.lower())
    return shown


def post_message(conn, *, bot_id: str, session_id: str, content: str) -> dict[str, Any]:
    """Add a message in the bot's name to the user's chat."""
    from ...memory.postgresql import ensure_bot_partitions

    ensure_bot_partitions(conn, bot_id)  # this can be the first message the bot ever has
    row = {"id": str(uuid.uuid4()), "content": content, "timestamp": time.time(), "session_id": session_id}
    conn.execute(text(
        "INSERT INTO messages (bot_id, id, role, content, timestamp, session_id, author_entity_type, author_entity_id)"
        " VALUES (:bot, :id, 'assistant', :content, :timestamp, :session_id, 'bot', :author)"),
        {**row, "bot": sanitize_table_name(bot_id), "author": bot_id})
    return {**row, "role": "assistant", "replaced": False}


def _still_last(conn, bot_id: str, message_id: str | None) -> bool:
    """Whether a retried report can replace its own message: nothing was said since."""
    return message_id is not None and conn.execute(text(
        "SELECT 1 FROM messages m WHERE bot_id = :bot AND id = :id AND NOT EXISTS ("
        " SELECT 1 FROM messages later WHERE later.bot_id = :bot AND later.session_id = m.session_id"
        " AND later.timestamp > m.timestamp)"),
        {"bot": sanitize_table_name(bot_id), "id": message_id}).first() is not None


def _post(conn, *, bot_id: str, session_id: str, report: dict, words) -> dict[str, Any]:
    """Put the report in the user's chat. ``words(first, own)`` writes it; ``own`` is the message it replaces."""
    partition, replace = sanitize_table_name(bot_id), _still_last(conn, bot_id, report["message_id"])
    own = report["message_id"] if replace else ""
    first = conn.execute(text("SELECT 1 FROM messages WHERE bot_id = :bot AND id <> :own LIMIT 1"),
                         {"bot": partition, "own": own}).first() is None
    content = words(first, own)
    if replace:
        conn.execute(text("UPDATE messages SET content = :content WHERE bot_id = :bot AND id = :id"),
                     {"content": content, "bot": partition, "id": report["message_id"]})
        return {"id": report["message_id"], "content": content, "replaced": True}
    row = post_message(conn, bot_id=bot_id, session_id=session_id, content=content)
    conn.execute(text("UPDATE topic_reports SET message_id = :message WHERE id = :id"),
                 {"message": row["id"], "id": report["id"]})
    return row


def _earlier(conn, watch, seen: list[tuple[str, str]], reported: list[str], now: datetime):
    """``(items, stories to remember)`` for a day with nothing new: a few that a report had no room for."""
    left = store.unshown(conn, watch, since=now - FEED_WINDOW[watch["cadence"]])
    # Whole headlines first, then the ones the model chose to keep.
    left.sort(key=lambda row: (titles.is_cut(row[2]["text"]), bool(row[2].get("unmentioned"))))
    waiting = {key for key, _, _ in left}
    known = [*reported, *(title for key, title in seen if key not in waiting)]
    items, shown = [], []
    for key, title, item in left:
        # A later report may have told the event in other words. Losing one too many here costs little.
        if len(items) < writer.MAX_EARLIER and not any(
                packet.same_story(title, other, shared=0.5) for other in known):
            known.append(title)
            items.append({**{name: item[name] for name in ("text", "source", "url")}, "update": False, "earlier": True})
            shown.append((key, title, None))
    return items, shown


@dataclass(frozen=True)
class _Look:
    """What a watch's sources have now. ``complete`` is False when the search may have missed some."""
    topic: sources.Topic
    answered: int
    missing: list[str]
    complete: bool = True
    fresh: list[sources.Story] = field(default_factory=list)  #: not in any report yet
    earlier: list[dict] = field(default_factory=list)  #: items an earlier report had no room for
    shown: list = field(default_factory=list)  #: what to remember once ``earlier`` is shown
    reported: list[str] = field(default_factory=list)


def _look(config, engine, watch, ask) -> _Look:
    topic, now = sources.resolve(watch["topic"]), datetime.now(UTC)
    window = (FEED_WINDOW if topic.sources else WINDOW)[watch["cadence"]]
    complete = True
    if topic.sources:
        found, missing = sources.collect(topic)
    else:
        searched, missing = news.check(config, topic, now=now, window=window, ask=ask), []
        found = {topic.id: searched.stories} if searched.answered else {}
        complete = searched.searched
    if not found:
        return _Look(topic, 0, missing, complete=False)
    with engine.connect() as conn:
        seen = store.seen_stories(conn, watch["id"])
        reported = [item["text"] for told in store.recent_told(conn, watch["id"]) for item in told["items"]]
        earlier, shown = _earlier(conn, watch, seen, reported, now)
    fresh = packet.fresh(found, seen_keys={key for key, _ in seen}, seen_titles=[title for _, title in seen],
                         now=now, window=window)
    fresh = titles.whole_first(fresh[:packet.MAX_OFFERED]) + fresh[packet.MAX_OFFERED:]
    return _Look(topic, len(found), missing, complete, fresh, earlier, shown, reported)


def headlines_now(service: Any, bot_id: str, user_id: str) -> dict[str, Any] | None:
    """The newest headlines for someone who asks between reports, or None without a watch.

    Nothing is remembered as told, so the next report is still complete.
    """
    from ...bots import BotManager
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    with engine.connect() as conn:
        watch = store.get(conn, bot_id, user_id)
    if watch is None:
        return None
    look = _look(service.config, engine, watch,
                 lambda prompt: _own_model(service, BotManager(service.config).get_bot(bot_id))(prompt))
    now = datetime.now(UTC)
    due = store.next_at(watch, now)
    return {
        "topic": look.topic.label, "answered": bool(look.answered), "complete": look.complete,
        "new": writer.headlines(look.fresh), "earlier": [] if look.fresh else look.earlier,
        "next_report": writer.when(due, watch["timezone"], now) if due else None,
    }


def _collect_and_write(service, engine, bot, watch, report) -> tuple[str, list[dict], list[str], list, int]:
    """``(status, items, missing sources, stories to remember, sources that answered)``."""
    look = _look(service.config, engine, watch, lambda prompt: _own_model(service, bot)(prompt))
    topic, missing, fresh, reported = look.topic, look.missing, look.fresh, look.reported
    if not fresh:
        if not look.complete:  # it is tried again, so this isn't a quiet day yet
            return "no_sources", [], missing, [], look.answered
        return "nothing_new", look.earlier, missing, look.shown, look.answered
    offered = fresh[:packet.MAX_OFFERED]
    with engine.begin() as conn:
        store.set_writing(conn, watch, report["id"], items=writer.headlines(offered), missing=missing)
    publish(engine, watch["bot_id"], watch["user_id"])
    status, items, left_out, unmentioned, told = "nothing_new", [], [], [], fresh
    try:
        items, left_out, unmentioned = writer.write(_own_model(service, bot), topic=topic, stories=offered, reported=reported)
    except Exception as error:  # noqa: BLE001 - the reader gets the headlines instead
        log.warning("Topic report for bot %s was not written: %s", bot.slug,
                    error if isinstance(error, writer.ReportFailed) else type(error).__name__)
        status = "headlines"
    if items:
        status = "written"
        unmentioned += fresh[packet.MAX_OFFERED:]  # nor did the model see these
    else:
        # The reader already saw these, so they stay, also when the model picked none.
        items, told, left_out, unmentioned = writer.headlines(offered), offered[:writer.MAX_ITEMS], [], []
    later = {packet.story_key(story): {
        **writer.headline(story), "published": story.published.isoformat() if story.published else None, **mark}
        for stories, mark in ((left_out, {}), (unmentioned, {"unmentioned": True})) for story in stories}
    remember = [(key, story.title, later.get(key)) for story in told for key in [packet.story_key(story)]]
    return status, items, missing, remember, look.answered


def run_watch(service: Any, bot_id: str, user_id: str) -> str | None:
    """Make one due report. Returns its status, or None when there was nothing to do."""
    from ...bots import BotManager
    from ...memory.postgresql_short_term import PostgreSQLShortTermManager
    from ...utils.db import get_shared_engine
    from .. import first_run

    engine = get_shared_engine(service.config)
    with engine.begin() as conn:
        held = store.claim(conn, bot_id, user_id, now=datetime.now(UTC))
    if held is None:
        return None
    watch, report = held
    try:
        publish(engine, bot_id, user_id)
        bot = BotManager(service.config).get_bot(bot_id)
        if bot is None:
            raise LookupError(f"bot {bot_id} is gone")
        status, items, missing, seen, answered = _collect_and_write(service, engine, bot, watch, report)
        session_id = PostgreSQLShortTermManager(
            service.config, bot_id, user_id, provision_schema=False).get_or_create_active_session()
        offer = first_run.offer(service.config, bot_id, user_id)  # reads on its own connection
        now = datetime.now(UTC)
        message = None
        with engine.begin() as conn:
            current = store.finish(conn, watch, report["id"], status=status, items=items, missing=missing,
                                   seen=seen, now=now)
            if current is None:
                return None
            # Paused or stopped meanwhile: the page has the report, the chat stays quiet.
            if current["state"] == "on" and not (status == "no_sources" and report["message_id"]):
                def words(first: bool, own: str) -> str:
                    # Someone who wrote before the first report still gets the offer, once.
                    ending = None if first_run.offered(conn, bot_id, besides=own) else offer
                    if first:
                        return _hello(current, report, bot.name, status, items, now, ending)
                    said = _words(conn, current, report, status, items, missing, answered, now)
                    return f"{said}\n\n{ending}" if ending else said

                message = _post(conn, bot_id=bot_id, session_id=session_id, report=report, words=words)
        publish(engine, bot_id, user_id, message)
        return status
    except Exception:
        with engine.begin() as conn:
            store.release(conn, watch, now=datetime.now(UTC))
        publish(engine, bot_id, user_id)
        raise


def _hello(watch, report, bot_name, status, items, now, offer) -> str:
    """The bot's first message ever, about its first report."""
    return writer.hello(name=bot_name, topic=sources.resolve(report["topic"]), status=status,
                        next_at=writer.when(watch["due_at"], watch["timezone"], now), offer=offer, found=len(items),
                        earlier=writer.is_earlier(items))


def _words(conn, watch, report, status, items, missing, answered, now) -> str:
    return writer.message(topic=sources.resolve(report["topic"]), status=status, items=items, missing=missing,
                          answered=answered, slot=report["slot"], zone=watch["timezone"],
                          next_at=writer.when(watch["due_at"], watch["timezone"], now),
                          weekly=watch["cadence"] == "weekly", told=bool(store.recent_told(conn, watch["id"], 1)),
                          offer_weekly=bool(items) and store.offer_weekly(conn, watch))


def any_due(service: Any) -> bool:
    from ...utils.db import get_shared_engine

    with get_shared_engine(service.config).connect() as conn:
        return bool(store.due_watches(conn, datetime.now(UTC)))


def run_due(service: Any) -> dict[str, Any]:
    """Every report due now. The result names no story."""
    from ...utils.db import get_shared_engine
    from ..health.maintenance import safe_detail

    with get_shared_engine(service.config).connect() as conn:
        due = store.due_watches(conn, datetime.now(UTC))
    if not due:
        return {"skipped": True, "reason": "No report is due"}
    result: dict[str, Any] = {"reports": 0, "failed": []}
    for bot_id, user_id in due:
        try:
            result["reports"] += run_watch(service, bot_id, user_id) is not None
        except Exception as error:  # noqa: BLE001 - tried again later; the next one still runs
            log.exception("Topic report for bot %s failed", bot_id)
            result["failed"].append(f"{type(error).__name__}: {safe_detail(error)}")
    if result["failed"] and not result["reports"]:
        result["error"] = result["failed"][0]
    return result


def run_soon(service: Any, bot_id: str, user_id: str) -> None:
    """Make this user's due report now, on its own thread."""
    def run() -> None:
        try:
            run_watch(service, bot_id, user_id)
        except Exception:  # noqa: BLE001 - released above; the scheduler tries again
            log.exception("Topic report for bot %s failed", bot_id)

    threading.Thread(target=run, name="topic-report", daemon=True).start()
