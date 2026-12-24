"""The first run: what setup chose, and how the coordinator spends its first week (TASK-4073).

The transaction that creates an install's first bot also locks the computer.
Setup then records its choice once and starts the first job. For a week the
coordinator's prompt carries ``setup.first_week``, with what the installer's
own checks found, so it never has to look at the computer to talk about it.
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from .. import computer_access
from ..prompt_text import prompt_text
from ..topic_reports import store as reports
from ..topic_reports.writer import MORE
from ..user_time_zone import save_user_time_zone
from ..utils.bot_partition import sanitize_table_name
from .dependencies import get_runtime_settings_store

SETTING_KEY = "setup.first_run"
FACTS_KEY = "tenant.install_facts"
WEEK_PROMPT_KEY = "setup.first_week"
WEEK = timedelta(days=7)
log = logging.getLogger(__name__)


class FirstJob(BaseModel):
    """The last setup step. ``topic`` is null for "Nothing yet"."""
    model_config = ConfigDict(extra="forbid")
    topic: str | None = Field(default=None, max_length=16)
    local_time: str = Field(default="07:00", max_length=5)
    #: The browser's own; a report needs one, and it is kept as the user's zone.
    timezone: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def valid(self) -> FirstJob:
        if self.topic is not None:
            reports.check_choice(self.topic, self.local_time, self.timezone or "")
        return self


Line = Field(default=None, max_length=120, pattern=r"^[^\x00-\x1f\x7f<>`{}]+$")


class InstallFacts(BaseModel):
    """What the installer's requirement check already read. Nothing here is looked up later."""
    model_config = ConfigDict(extra="forbid")
    system: str | None = Line
    processor: str | None = Line
    memory_gb: int | None = Field(default=None, ge=0, le=1_000_000)
    disk_free_gb: int | None = Field(default=None, ge=0, le=100_000_000)
    graphics: str | None = Line
    graphics_memory_gb: int | None = Field(default=None, ge=0, le=100_000)
    #: Whether BawtHub's containers can use that card.
    graphics_usable: bool = False
    #: The account bots would use when allowed on the computer.
    account: str | None = Field(default=None, max_length=64, pattern=r"^[\w.@-]+$")


def lock_if_new(conn, slug: str) -> None:
    """Start locked when ``slug`` is the first bot this install has ever had."""
    if conn.dialect.name != "postgresql":
        return
    first = conn.execute(text(
        "SELECT NOT EXISTS (SELECT 1 FROM bot_profiles WHERE slug <> :slug)"
        " AND NOT EXISTS (SELECT 1 FROM messages)"), {"slug": slug}).scalar_one()
    if first:
        computer_access.lock_new_install(conn)


def record(conn, bot_id: str, *, user_id: str, job: FirstJob, now: datetime) -> bool:
    """Keep setup's choice once. False when this install already made it."""
    saved = conn.execute(text("""
        INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)
        VALUES ('global', '*', :key, :value, CURRENT_TIMESTAMP)
        ON CONFLICT (scope_type, scope_id, key) DO NOTHING
    """), {"key": SETTING_KEY, "value": json.dumps({
        "bot_id": bot_id, "user_id": user_id, "topic": job.topic, "at": now.isoformat()})})
    if not saved.rowcount:
        return False
    if job.topic is not None:
        reports.start(conn, bot_id=bot_id, user_id=user_id, topic=job.topic, local_time=job.local_time,
                      timezone=job.timezone, now=now)
        reports.wake_scheduler(conn)
    return True


def start(service, bot_id: str, *, user_id: str, job: FirstJob) -> None:
    """Begin the first job for the bot setup opens. Safe to repeat: only the first call acts."""
    from ..utils.db import get_shared_engine
    from .jobs.topic_reports import run_soon

    with get_shared_engine(service.config).begin() as conn:
        if not record(conn, bot_id, user_id=user_id, job=job, now=datetime.now(UTC)):
            return
    save_user_time_zone(service.config, user_id, job.timezone)
    if job.topic is not None:
        run_soon(service, bot_id, user_id)
    else:
        say_hello(service.config, bot_id, user_id)


def first_task(facts: dict[str, Any], *, local_model: bool) -> dict[str, str]:
    """The coordinator's own first task; it needs no permission and spends nothing."""
    if local_model:
        kind, title = "faster", "Find a faster free model for this computer"
    elif facts.get("graphics_usable"):
        kind, title = "graphics", "Find a free model that fits this graphics card"
    else:
        kind, title = "computer", "Find a free model this computer can run"
    return {"kind": kind, "title": title}


def runs_locally(conn, bot_id: str) -> bool:
    """Whether the bot's own model runs on this computer."""
    return bool(conn.execute(text(
        "SELECT a.vendor = 'local' FROM bot_profiles b JOIN model_endpoints e ON e.id = b.endpoint_id"
        " JOIN access_paths a ON a.id = e.access_path_id WHERE b.slug = :bot"), {"bot": bot_id}).scalar())


def say_hello(config, bot_id: str, user_id: str) -> None:
    """The coordinator's greeting when no report was picked."""
    from ..memory.postgresql_short_term import PostgreSQLShortTermManager
    from ..utils.db import get_shared_engine
    from .dependencies import get_bot_profile_store
    from .jobs.topic_reports import post_message

    session_id = PostgreSQLShortTermManager(
        config, bot_id, user_id, provision_schema=False).get_or_create_active_session()
    profile = get_bot_profile_store(config).get(bot_id)
    with get_shared_engine(config).begin() as conn:
        spoken = conn.execute(text("SELECT 1 FROM messages WHERE bot_id = :bot LIMIT 1"),
                              {"bot": sanitize_table_name(bot_id)}).first()
        if spoken is None:
            task = first_task(install_facts(config), local_model=runs_locally(conn, bot_id))["title"]
            doing = task.replace("Find", "finding").replace("this graphics card", "your graphics card")
            post_message(conn, bot_id=bot_id, session_id=session_id, content=(
                f"Hi, I'm {profile.name if profile else bot_id}. I've read what the installer found here and given"
                f" myself a first task: {doing}. The answer goes on this page and in this chat.\n\n"
                f"{MORE.replace('more than news', 'more than that')}"))


def view(config) -> dict[str, Any]:
    """What the start page needs besides the report, which has its own route."""
    from ..utils.db import get_shared_engine

    chosen = get_runtime_settings_store(config).get_value("global", "*", SETTING_KEY)
    facts = install_facts(config)
    if not isinstance(chosen, dict):
        return {"started": None, "facts": facts, "first_task": None}
    with get_shared_engine(config).connect() as conn:
        task = first_task(facts, local_model=runs_locally(conn, chosen["bot_id"]))
    return {"started": {key: chosen.get(key) for key in ("bot_id", "user_id", "topic", "at")},
            "facts": facts, "first_task": task}


def install_facts(config) -> dict[str, Any]:
    try:
        value = get_runtime_settings_store(config).get_value("global", "*", FACTS_KEY)
    except (SQLAlchemyError, RuntimeError):
        return {}
    return value if isinstance(value, dict) else {}


def _facts_lines(facts: dict[str, Any]) -> str:
    names = {"system": "System", "processor": "Processor", "memory_gb": "Memory (GB)",
             "disk_free_gb": "Free disk (GB)", "graphics": "Graphics card",
             "graphics_memory_gb": "Graphics memory (GB)"}
    lines = [f"- {label}: {facts[key]}" for key, label in names.items() if facts.get(key) is not None]
    if facts and not facts.get("graphics_usable"):
        lines.append("- No graphics card BawtHub can use")
    return "\n".join(lines) or "- Nothing was recorded"


def week_prompt(config, *, bot_id: str, user_id: str) -> str | None:
    """The first week's guidance, for the bot and person setup introduced to each other."""
    try:
        settings = get_runtime_settings_store(config)
        if settings.engine is None:
            return None
        chosen = settings.get_value("global", "*", SETTING_KEY)
        if (not isinstance(chosen, dict) or chosen.get("bot_id") != bot_id or chosen.get("user_id") != user_id
                or datetime.now(UTC) - datetime.fromisoformat(chosen["at"]) > WEEK):
            return None
        voice = settings.get_value("global", "*", "tenant.voice_enabled") is True
        return prompt_text(WEEK_PROMPT_KEY, bot_id, {
            "facts": _facts_lines(install_facts(config)),
            "voice": ("Voice is on here, so the phone button calls you and they can talk instead."
                      if voice else "Voice is off here, so don't mention it."),
        }, config=config)
    except (SQLAlchemyError, KeyError, ValueError, TypeError) as exc:
        # Guidance is optional; a missing or unreadable store must not block chat.
        log.warning("Could not read the first week's guidance (%s)", type(exc).__name__)
        return None
