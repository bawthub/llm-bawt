"""Capture the already-selected seed after the destination thread is resolved."""
from __future__ import annotations

import logging
from ..memory.session_continuity import SessionContinuity
from ..memory.storage import get_storage
from ..user_time_zone import user_time_zone

log = logging.getLogger(__name__)


def record_session_continuity(llm_bawt, binding, messages, *, bot_id, user_id, history_scope=None,
                              report_empty=True, seed_size=None, delivered=False):
    """Record the seed a new session starts from on its session row.

    ``seed_size`` (TASK-3395) is the ``/new`` size it was built with, stored
    in the settings; a chat bot's later turns read it back from here.
    ``delivered`` marks a seed the app itself puts in context (a chat bot's),
    which no bridge acknowledges: it is restored as recorded.
    """
    # None is no assembly decision (including a warm resume), not an empty seed.
    session_id = (binding or {}).get("thread_session_id")
    if messages is None or not session_id:
        return
    try:
        settings = {}
        for key in ("history_scope", "history_tokens", "history_max_age_hours", "summary_count",
                    "seed_message_max_chars", "compact_context"):
            value = llm_bawt.config_resolver.resolve_scalar(key)
            settings[key] = value.value
        if history_scope is not None:
            # Record the scope the seed was actually built with, not a re-read.
            settings["history_scope"] = history_scope
        if seed_size:
            settings["seed_size"] = seed_size
        # A clean reset (typed or legacy policy) chose to carry nothing.
        report_empty = report_empty and (binding or {}).get("session_policy") != "reset_without_history"
        manifest = SessionContinuity.manifest(messages, settings=settings,
                                              model=llm_bawt.resolved_model_alias,
                                              report_empty=report_empty,
                                              time_zone=user_time_zone(llm_bawt.config, user_id))
        if delivered and manifest["status"] == "prepared":
            manifest["status"] = "restored"
        if manifest.get("empty_reason"):
            # TASK-851: continuity was on but nothing carried over; never silent.
            log.warning("Continuity seed for %s/%s carries no prior context: %s",
                        bot_id, session_id, manifest["empty_reason"])
        from ..sessions.persistence import persistence_for_session

        persistence_for_session(session_id).record(
            SessionContinuity(get_storage().engine).record, session_id, bot_id, user_id, manifest)
    except Exception:
        # Observability must not turn a valid reset into a failed conversation.
        log.warning("Unable to record continuity for %s/%s", bot_id, session_id, exc_info=True)
