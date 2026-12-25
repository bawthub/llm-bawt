"""Audit and alert for provider credential changes (TASK-2974).

Every change to an app-owned provider credential (connected, refreshed,
refresh failed, expired) becomes a ``provider_credential`` system event, so it
shows in Events history and bots can see it. The event never carries a token
or upstream error text: only the provider, the change and who made it.

A failing credential (``refresh_failed`` or ``expired``) also pushes one
notice to the user with the Reconnect page, once per failure: later failures
stay quiet until the credential works again. The notify ledger's dedupe key
covers app restarts within its window. Everything here is best effort and
never blocks the credential path that called it.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time

logger = logging.getLogger(__name__)

KIND = "provider_credential"
CONNECTED = "connected"
REFRESHED = "refreshed"
REFRESH_FAILED = "refresh_failed"
EXPIRED = "expired"
FAILING = frozenset({REFRESH_FAILED, EXPIRED})
RECONNECT_LINK = "/ops/usage"

_LABELS = {"claude": "Claude", "codex": "Codex (ChatGPT)", "openai_chatgpt": "Codex (ChatGPT)"}
_SUMMARIES = {
    CONNECTED: ("success", "{label} sign-in connected"),
    REFRESHED: ("info", "{label} sign-in renewed"),
    REFRESH_FAILED: ("error", "{label} sign-in could not be renewed"),
    EXPIRED: ("error", "{label} sign-in expired"),
}

_alerted: set[str] = set()
#: Failures already written since each provider last worked.
_written: dict[str, set[str]] = {}
_alert_lock = threading.Lock()


def _provider_key(provider: str) -> str:
    return "codex" if provider == "openai_chatgpt" else provider


def record(provider: str, change: str, *, actor_type: str = "system",
           actor_id: str | None = "app", bot_id: str | None = None) -> None:
    """Write the audit event and, for a new failure, alert the user once.

    A failure repeated before the credential works again writes nothing more;
    it only retries an alert that never got through.

    Only the alert decision runs inline; the database write and the push run
    on a background thread, so a slow or unreachable database or notifier can
    never stall the credential path (or its caller's locks) that called it.
    """
    provider = _provider_key(provider)
    with _alert_lock:
        if change not in FAILING:
            _alerted.discard(provider)
            _written.pop(provider, None)
            alert = False
        elif provider in _alerted:
            alert = False
        else:
            _alerted.add(provider)
            alert = True
        seen = _written.setdefault(provider, set()) if change in FAILING else set()
        write = change not in seen
        seen.add(change)
    if not (write or alert):
        return
    _dispatch(provider, change, write, alert,
              {"actor_type": actor_type, "actor_id": actor_id, "bot_id": bot_id})


def _dispatch(provider: str, change: str, write: bool, alert: bool, actor: dict) -> None:
    threading.Thread(target=_deliver, args=(provider, change, write, alert, actor), daemon=True,
                     name=f"credential-event-{provider}").start()


def _deliver(provider: str, change: str, write: bool, alert: bool, actor: dict) -> None:
    try:
        if write:
            _write_event(provider, change, **actor)
    except Exception:  # noqa: BLE001 - audit never blocks a credential path
        logger.warning("provider credential event not written (%s %s)", provider, change)
        with _alert_lock:
            _written.get(provider, set()).discard(change)
    if alert:
        _alert(provider, change)


def _write_event(provider: str, change: str, *, actor_type: str, actor_id: str | None,
                 bot_id: str | None) -> None:
    from sqlmodel import select

    from ...profiles import EntityProfile, EntityType
    from ...system_events import SystemEventEmitter
    from ...utils.config import Config
    from ...utils.db import get_shared_engine

    tone, template = _SUMMARIES[change]
    summary = template.format(label=_LABELS.get(provider, provider))
    engine = get_shared_engine(Config())
    emitter = SystemEventEmitter(engine)
    stamp = time.time_ns()
    with engine.begin() as conn:
        # Credentials are shared by the installation, so every user sees the change.
        users = list(conn.execute(select(EntityProfile.entity_id).where(
            EntityProfile.entity_type == EntityType.USER)).scalars())
        for user_id in users:
            emitter.append_at_commit(
                conn, event_key=f"{KIND}:{provider}:{change}:{stamp}:{user_id}",
                kind=KIND, source="providers", user_id=user_id, tone=tone, summary=summary,
                bot_id=bot_id, actor_type=actor_type, actor_id=actor_id,
                subject_type="provider", subject_id=provider, payload={"phase": change})


def _alert(provider: str, change: str) -> None:
    from ...house_fallback import push_system_notice
    from ...integrations import notify_bell

    label = _LABELS.get(provider, provider)
    what = "expired" if change == EXPIRED else "could not be renewed"
    try:
        receipt = asyncio.run(push_system_notice(
            bot_id="system", user_id=None, title=f"{label} needs reconnecting",
            message=(f"The {label} sign-in {what}, so bots using it will fail until you "
                     "reconnect it on the Usage page."),
            dedupe_key=f"{KIND}:{provider}:failing", link=RECONNECT_LINK))
        result = str(receipt.get("result", ""))
        logger.warning("%s credential %s: user alert %s", provider, change, result)
    except Exception:  # noqa: BLE001
        logger.exception("%s credential %s: user alert failed", provider, change)
        result = "error"
    if not notify_bell.delivered(result):
        # Latch only on confirmed delivery. A dedupe hit may be an abandoned
        # reservation; the ledger's window still keeps retries from spamming.
        with _alert_lock:
            _alerted.discard(provider)
