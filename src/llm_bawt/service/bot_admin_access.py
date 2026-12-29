"""Which admin and signed-in-only routes a bot may call (TASK-3840).

Those routes take BawtHub's service bearer, which no bot holds. With the
``bot_admin_access`` setting on, a bot may also call the ones in ``RULES``,
identified by its signed turn capability. ``RULES`` is the whole list: a route
that isn't in it stays closed. Deliberately absent, and to be kept so:

* approvals: requests, policies, catalog and guidance proposals, dispatch;
* sign-in: login providers, home network, accounts, personal tokens, apps;
* writing or deleting saved credentials: providers, integration credentials,
  tool-server sign-in, bot secrets (their names are readable;
  the reveal route is for a person's browser only), GitHub app. A bot changes a
  provider's API key only through the ``provider_key`` tool (TASK-4695), which
  needs an admin's own request or tap;
* access paths: they decide which host a provider's saved key is sent to;
* the setting itself.

``/v1`` rules are applied by ``routes/service_auth.py``; ``/api`` rules by the
BawtHub relay (``routes/bawthub_relay.py``), which then vouches for the turn's
user. The setting is off by default. Off, every route answers as it always has.

A bot acts only for its turn's user, never names another actor, and can't
touch a private bot's history or memory other than its own. Every write is
recorded before it runs; the record holds no query string or body.
"""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from fastapi import HTTPException
from sqlalchemy import Column, DateTime, text
from sqlmodel import Field, Session, SQLModel, select

from ..task_turn_context import TaskTurnContext

SETTING_KEY = "bot_admin_access"
NO_STORE = {"Cache-Control": "no-store"}
SAFE_METHODS = frozenset({"GET", "HEAD"})
USER_FIELDS = frozenset({"user", "user_id", "userId"})
ACTOR_FIELDS = frozenset({"actor", "updated_by"})
#: Catalog fields that decide whether, how or by whom a job is approved.
APPROVAL_FIELDS = frozenset({
    "approval_required", "approval_prompt_prefix", "execution_tag", "risk_level"})

SEG = "[^/]+"


@dataclass(frozen=True)
class Rule:
    methods: tuple[str, ...]
    pattern: re.Pattern[str]
    #: Body fields a bot may not set on this route.
    closed_fields: frozenset[str] = frozenset()
    #: The only body fields a bot may set on this route, when given.
    only_fields: frozenset[str] | None = None
    #: "bot": names one bot (``bot_id``).
    #: "turn": the path names a turn log. "job": the path names a catalog job.
    scope: str | None = None
    #: Where this route reads ``user_id``. Without it the route would act on every
    #: user's records, so a bot must send it.
    user_in: str | None = None
    #: The body is a file upload, so its fields aren't checked.
    upload: bool = False


def _rule(methods: str, path: str, **options) -> Rule:
    return Rule(tuple(methods.split()), re.compile(path), **options)


RULES: tuple[Rule, ...] = (
    # Models, endpoints and Ollama.
    _rule("PUT DELETE", f"/v1/models/catalog/models/{SEG}"),
    _rule("PUT PATCH", f"/v1/models/catalog/endpoints/{SEG}/{SEG}"),
    _rule("DELETE", f"/v1/models/catalog/endpoints/{SEG}"),
    _rule("GET", "/v1/media/models/available"),
    _rule("POST", "/v1/media/models(?:/test)?"),
    _rule("PATCH DELETE", f"/v1/media/models/{SEG}"),
    _rule("POST", "/v1/models/ollama/pulls"),
    _rule("DELETE", f"/v1/models/ollama/pulls/{SEG}"),
    _rule("POST", "/v1/models/ollama/context(?:/try)?"),
    # Integration and tool-server settings that hold no credential.
    _rule("PUT", "/v1/integrations/home-assistant/speakers"),
    _rule("PUT", "/v1/search/settings"),
    _rule("POST", f"/v1/search/providers/{SEG}/test"),
    _rule("POST", "/v1/integrations/email/test"),
    _rule("POST", "/v1/integrations/mcp-servers", closed_fields=frozenset({"bearer_token"})),
    _rule("PATCH", f"/v1/integrations/mcp-servers/{SEG}"),
    _rule("PUT", f"/v1/integrations/mcp-servers/{SEG}/grants"),
    _rule("POST", f"/v1/integrations/mcp-servers/{SEG}/tools"),
    # Skill sources.
    _rule("POST", "/v1/skills/sources"),
    _rule("POST", f"/v1/skills/sources/{SEG}/(?:check|update|rollback)"),
    _rule("DELETE", f"/v1/skills/sources/{SEG}"),
    # Job list, job cancel and server access.
    _rule("POST", "/v1/ops/operations", closed_fields=APPROVAL_FIELDS),
    _rule("PATCH", f"/v1/ops/operations/(?P<job>{SEG})",
          closed_fields=APPROVAL_FIELDS | {"slug"}, scope="job"),
    _rule("POST", f"/v1/ops/operations/(?P<job>{SEG})/(?:soft-delete|enable)", scope="job"),
    _rule("POST", f"/v1/ops/jobs/{SEG}/cancel"),
    _rule("POST", "/v1/ops/host-access"),
    _rule("PATCH DELETE", f"/v1/ops/host-access/{SEG}"),
    _rule("POST", f"/v1/ops/host-access/{SEG}/confirm-host-key"),
    # Messages, memory, summaries and turn wipe.
    _rule("DELETE", f"/v1/history(?:/{SEG})?", scope="bot", user_in="query"),
    _rule("POST", "/v1/memory/forget", scope="bot", user_in="body"),
    _rule("POST", "/v1/memory/restore", scope="bot", user_in="query"),
    _rule("PATCH DELETE", f"/v1/memory/companion/moments/{SEG}", scope="bot", user_in="query"),
    _rule("POST", f"/v1/memory/companion/(?:update(?:/{SEG}/(?:apply|discard))?|moments/{SEG}/(?:restore|revert))",
          scope="bot", user_in="query"),
    # Deleting a memory for good stays with the person.
    _rule("PUT", "/v1/memory/companion/switch", scope="bot", user_in="query"),
    _rule("POST", "/v1/history/summarize(?:/rebuild)?", scope="bot"),
    _rule("DELETE", f"/v1/history/summary/{SEG}", scope="bot"),
    _rule("POST", f"/v1/turn-logs/(?P<turn>{SEG})/wipe", scope="turn"),
    # Names of bot secrets, never their values.
    _rule("GET", "/v1/internal/bot-secrets"),
    # The user's own preferences, per-chat voice picks included.
    _rule("GET PUT DELETE", "/api/preferences"),
    _rule("PATCH", "/api/preferences/entry"),
    _rule("GET PUT", "/api/preferences/(?:tool-chip-colors|tool-header-outline)"),
    _rule("GET", "/api/preferences/navigation(?:/revisions)?"),
    _rule("PUT", f"/api/preferences/navigation/(?:menus/{SEG}|favorites|shortcuts)"),
    _rule("POST", f"/api/preferences/navigation/(?:reset|revisions/{SEG}/restore)"),
    _rule("GET", "/api/preferences/look-at"),
    _rule("POST", f"/api/preferences/look-at/{SEG}/dismiss"),
    _rule("GET POST", "/api/preferences/slash-commands"),
    _rule("PUT DELETE", f"/api/preferences/slash-commands/{SEG}"),
    # What a saved avatar outfit is described as. Bots choose outfits by it
    # (TASK-3891); how the outfit looks stays with a person.
    _rule("GET", "/api/avatar/presets"),
    _rule("PUT", f"/api/avatar/presets/{SEG}", only_fields=frozenset({"description"})),
    # Voice server settings and the voice list.
    _rule("GET", "/api/v1/tts/admin/(?:capabilities|config)"),
    _rule("PATCH", f"/api/v1/tts/admin/settings/{SEG}"),
    _rule("PUT DELETE", f"/api/v1/tts/admin/voices/{SEG}/{SEG}"),
    _rule("GET", "/api/v1/tts/admin/pocket/voices"),
    _rule("POST", "/api/v1/tts/admin/pocket/voices", upload=True),
    _rule("POST", "/api/v1/tts/admin/pocket/standins"),
    # Updates and channel, this install's address, the address service.
    _rule("GET", "/api/system/updates"),
    _rule("POST", "/api/system/updates/(?:check|upgrade)"),
    _rule("PUT", "/api/system/updates/channel"),
    _rule("GET", "/api/system/address/name"),
    _rule("POST", "/api/system/address/rename"),
    _rule("GET", "/api/system/name-service"),
    _rule("PUT", "/api/system/name-service/policy"),
    _rule("POST", f"/api/system/name-service/names/{SEG}/(?:suspend|restore|release)"),
    _rule("DELETE", f"/api/system/name-service/names/{SEG}"),
    # Browser logs, house previews and the freeze.
    _rule("GET DELETE", "/api/clog"),
    _rule("GET", f"/api/campus/houses/{SEG}/preview"),
    _rule("GET POST", "/api/system/freeze"),
    _rule("POST", f"/api/system/freeze/{SEG}/thaw"),
)


class BotAdminCall(SQLModel, table=True):
    """One write made by a bot, or by a person in a form a bot asked for, recorded before it ran."""
    __tablename__ = "bot_admin_calls"
    id: str = Field(default_factory=lambda: uuid.uuid4().hex, primary_key=True)
    bot_id: str = Field(index=True)
    user_id: str
    turn_id: str
    method: str
    path: str
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True))


def _store():
    from .dependencies import get_runtime_settings_store, get_service

    return get_runtime_settings_store(get_service().config)


def is_enabled() -> bool:
    return _store().get_value("global", "*", SETTING_KEY) is True


def set_enabled(enabled: bool) -> None:
    _store().set_value("global", "*", SETTING_KEY, enabled)


def recent_calls(limit: int = 50) -> list[dict[str, str]]:
    engine = _store().engine
    if engine is None:
        return []
    with Session(engine) as session:
        rows = session.exec(
            select(BotAdminCall).order_by(BotAdminCall.created_at.desc()).limit(limit)).all()
        return [{"bot_id": r.bot_id, "user_id": r.user_id, "turn_id": r.turn_id, "method": r.method,
                 "path": r.path, "created_at": r.created_at.isoformat()} for r in rows]


def record_call(*, bot_id: str, user_id: str, turn_id: str, method: str, path: str) -> None:
    engine = _store().engine
    if engine is None:
        raise _refuse("storage unavailable", 503)
    with Session(engine) as session:
        session.add(BotAdminCall(bot_id=bot_id, user_id=user_id, turn_id=turn_id,
                                 method=method.upper(), path=path[:500]))
        session.commit()


def find_rule(method: str, path: str) -> tuple[Rule, re.Match[str]] | None:
    for rule in RULES:
        match = rule.pattern.fullmatch(path)
        if match and method.upper() in rule.methods:
            return rule, match
    return None


def _refuse(message: str, status: int = 403) -> HTTPException:
    return HTTPException(status, message, headers=NO_STORE)


def _body_fields(rule: Rule, body: bytes) -> dict:
    if rule.upload or not body.strip():
        return {}
    try:
        parsed = json.loads(body)
    except ValueError:
        raise _refuse("the request body must be JSON", 422) from None
    if not isinstance(parsed, dict):
        raise _refuse("the request body must be a JSON object", 422)
    return parsed


def _refuse_private(bot_id: str, caller: str, engine) -> None:
    from ..working_memory.policy import is_protected

    # An unknown bot counts as private, so a misspelled id is refused too.
    if bot_id != caller and is_protected(bot_id, engine):
        raise _refuse("that bot is private or doesn't exist")


def _check_scope(rule: Rule, match: re.Match[str], turn: TaskTurnContext,
                 query: Sequence[tuple[str, str]], engine) -> None:
    if rule.scope == "bot":
        named = [value for key, value in query if key == "bot_id"]
        if len(named) != 1 or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}", named[0]):
            raise _refuse("name exactly one bot with ?bot_id=<slug>", 422)
        _refuse_private(named[0], turn.bot_id, engine)
    elif rule.scope == "turn":
        with engine.connect() as conn:
            row = conn.execute(text("SELECT bot_id, user_id FROM turn_logs WHERE id = :id"),
                               {"id": match["turn"]}).first()
        if row is None:
            raise _refuse("turn not found", 404)
        _refuse_private(row.bot_id or "", turn.bot_id, engine)
        if row.user_id != turn.user_id:
            raise _refuse("that turn belongs to another user")
    elif rule.scope == "job":
        with engine.connect() as conn:
            row = conn.execute(text("SELECT approval_required FROM ops_operations "
                                    "WHERE slug = :job OR id = :job ORDER BY approval_required"),
                               {"job": match["job"]}).first()
        # Editing a job that needs no approval would run a new script unapproved.
        if row is not None and not row.approval_required:
            raise _refuse("this job runs without approval, so a person must change it; "
                          "propose the edit with ops_catalog_edit")


def authorize(turn: TaskTurnContext, method: str, path: str,
              query: Sequence[tuple[str, str]], body: bytes) -> None:
    """Allow and record this call, or raise. The caller has checked ``is_enabled``."""
    found = find_rule(method, path)
    if found is None:
        raise _refuse("bots can't use this route; a person must do this in BawtHub")
    rule, match = found
    writes = method.upper() not in SAFE_METHODS
    fields = _body_fields(rule, body) if writes else {}

    closed = sorted(rule.closed_fields & fields.keys() if rule.only_fields is None
                    else fields.keys() - rule.only_fields)
    if closed:
        raise _refuse(f"bots can't set {', '.join(closed)}; a person must do this in BawtHub")
    named = [*query, *fields.items()]
    if any(value != turn.user_id for key, value in named if key in USER_FIELDS):
        raise _refuse("a bot acts only for the user of its turn")
    if rule.user_in and "user_id" not in (fields if rule.user_in == "body" else dict(query)):
        raise _refuse(f"name the user you act for: user_id={turn.user_id} in the {rule.user_in}", 422)
    if any(value != turn.bot_id for key, value in named if key in ACTOR_FIELDS and value is not None):
        raise _refuse(f"actor must be your own bot id ({turn.bot_id})")

    engine = _store().engine
    if engine is None:
        raise _refuse("storage unavailable", 503)
    _check_scope(rule, match, turn, query, engine)
    if writes:
        record_call(bot_id=turn.bot_id, user_id=turn.user_id, turn_id=turn.turn_id, method=method, path=path)


__all__ = ["RULES", "SETTING_KEY", "authorize", "find_rule", "is_enabled", "recent_calls", "record_call",
           "set_enabled"]
