"""First-run tenant setup surface (TASK-355, agent-first since TASK-1293/1297).

The wizard uses the same code paths admins do; these routes only add what
the admin surface has no equivalent for. Flow the wizard drives:

1. ``POST /v1/setup/seed``: idempotent infrastructure seed (catalog schema,
   standard access paths, prompt defaults). Must run before anything that
   reads the catalog on a fresh tenant. Also the operator fallback.
2. ``GET  /v1/models/catalog/access-paths?agent_backend=claude-code``: the
   admin list of routes a ``claude-code`` agent can run on, each with its
   provider ``connection``.
3. The admin Add Model flow (catalog ``PUT`` routes) adds the chosen model and
   endpoint. It is the only writer of model rows.
4. ``GET  /v1/setup/agent-runtime``: whether the ``claude-code`` bridge's
   command consumer answers a strict ping right now (:mod:`agent_bridge.ping`).
5. ``GET  /v1/setup/first-bot``: wizard defaults, including the starting
   prompt from the registry (``setup.first_agent_prompt``).
6. ``POST /v1/setup/first-bot``: refuse unless the runtime is ready, then
   create a ``claude-code`` agent on the chosen endpoint through the admin
   bot-profile writer, which resolves the endpoint and derives the harness.

Chat bots stay creatable from Settings; the wizard creates agents only.
"""

from __future__ import annotations

import json
import logging
import re
from functools import partial

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text

from ...prompt_text import prompt_text
from ...seeding import FIRST_BOT_AGENT_BACKEND, seed_tenant
from ..agent_runtime import check_agent_runtime
from ...seeding.setup_role_dependencies import install_missing_roles
from ..setup_coordinator import read_coordinators
from ..setup_orientation import prepare_first_chat, record_choice
from ...utils.bot_identity import optional_default_bot_id
from ...utils.bot_partition import NEW_BOT_SLUG_PATTERN
from ..dependencies import get_bot_profile_store, get_runtime_settings_store, get_service
from ... import bot_profile_changes as profile_changes
from .settings import _USER_ID_QUERY, _persist_bot_profile, profile_actor

log = logging.getLogger(__name__)
router = APIRouter()

FIRST_AGENT_PROMPT_KEY = "setup.first_agent_prompt"

_DOMAIN_RE = re.compile(r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


class TenantPreferences(BaseModel):
    exposure: str | None = Field(default=None, pattern=r"^(private|public)$")
    domains: list[str] | None = Field(default=None, max_length=10)
    voice_enabled: bool | None = None

    @field_validator("domains")
    @classmethod
    def validate_domains(cls, domains: list[str] | None) -> list[str] | None:
        if domains is None:
            return None
        normalized = [domain.strip().lower() for domain in domains if domain.strip()]
        invalid = [domain for domain in normalized if not _DOMAIN_RE.fullmatch(domain)]
        if invalid:
            raise ValueError("Invalid domains: " + ", ".join(invalid))
        return list(dict.fromkeys(normalized))


class TenantSeedRequest(TenantPreferences):
    """Infrastructure-only seed (installer / operator fallback)."""


class FirstBotRequest(TenantPreferences):
    """Create the tenant's first agent on an existing catalog endpoint.

    The harness is never accepted from the client: the bot-profile writer
    derives it from the endpoint's access path.
    """

    endpoint_id: int = Field(gt=0)
    slug: str = Field(pattern=NEW_BOT_SLUG_PATTERN)
    name: str = Field(min_length=1, max_length=255)
    description: str = Field(default="", max_length=2000)
    system_prompt: str = Field(min_length=1)
    # Optional identity chosen in the wizard; omitted keeps the automatic look.
    # Same shape as the admin bot-profile create (palette key / avatar ref).
    color: str | None = Field(default=None, max_length=64)
    avatar: str | None = Field(default=None, max_length=2048)
    guide_me: bool | None = None  # Omitted by older clients; never infer consent server-side.


def _setup_preferences(body: TenantPreferences | None) -> dict[str, object]:
    if body is None:
        return {}
    values = {
        "tenant.exposure": body.exposure,
        "tenant.domains": body.domains,
        "tenant.voice_enabled": body.voice_enabled,
    }
    return {key: value for key, value in values.items() if value is not None}


def _store_setup_preferences(service, body: TenantPreferences | None) -> dict[str, object]:
    selected = _setup_preferences(body)
    if not selected:
        return {}
    store = get_runtime_settings_store(service.config)
    if store.engine is None:
        raise RuntimeError("Runtime settings DB unavailable")
    for key, value in selected.items():
        store.set_value("global", "*", key, value)
    return selected


def _write_first_bot_settings(conn, config, slug: str, preferences: dict[str, object]) -> None:
    """Stage the default and preferences under the create's settings-table lock.

    An existing default is kept only while it names a saved bot (TASK-4069).
    """
    settings = dict(preferences)
    default = config.DEFAULT_BOT
    if not (default or "").strip():
        encoded = conn.execute(text("""
            SELECT value_json FROM runtime_settings
            WHERE scope_type='global' AND scope_id='*' AND key='default_bot'
        """)).scalar_one_or_none()
        try:
            default = json.loads(encoded) if encoded is not None else None
        except ValueError:
            default = None  # An unreadable setting is not a configured default.
    if conn.execute(text("SELECT 1 FROM bot_profiles WHERE slug = :slug"),
                    {"slug": str(default or "").strip().lower()}).first() is None:
        settings["default_bot"] = slug
    if settings:
        conn.execute(text("""
            INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)
            VALUES ('global', '*', :key, :value, CURRENT_TIMESTAMP)
            ON CONFLICT (scope_type, scope_id, key) DO UPDATE
            SET value_json=excluded.value_json, updated_at=excluded.updated_at
        """), [{"key": key, "value": json.dumps(value)} for key, value in settings.items()])


def _record_first_default_bot(service, slug: str) -> None:
    """Recover the default for a profile saved by an earlier partial Setup."""
    profiles = get_bot_profile_store(service.config)
    default = optional_default_bot_id(service.config)
    if default and profiles.get(default) is not None:
        return
    slug = slug.strip().lower()
    # A 409 can come from a refused identity with no saved profile (retired or
    # retained data, busy admission); only a real profile may become the default.
    if profiles.get(slug) is None:
        return
    store = get_runtime_settings_store(service.config)
    if store.engine is None:
        raise RuntimeError("Runtime settings DB unavailable")
    store.set_value("global", "*", "default_bot", slug)


def _first_agent_prompt(service) -> str:
    return prompt_text(FIRST_AGENT_PROMPT_KEY, config=service.config)


def _http_error(exc: Exception, *, what: str) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, RuntimeError):
        log.warning("%s unavailable: %s", what, exc)
        return HTTPException(status_code=503, detail=str(exc))
    log.exception("%s failed", what)
    return HTTPException(status_code=500, detail=f"{what} failed")


@router.post("/v1/setup/seed", tags=["Setup"])
async def apply_tenant_seed(body: TenantSeedRequest | None = None):
    """Apply the idempotent infrastructure seed and return the report."""
    service = get_service()
    try:
        report = await run_in_threadpool(seed_tenant, service.config)
        preferences = await run_in_threadpool(_store_setup_preferences, service, body)
    except Exception as exc:  # noqa: BLE001 — mapped to HTTP below
        raise _http_error(exc, what="Tenant seed") from exc
    return {"ok": True, "report": report, "preferences": preferences}


@router.get("/v1/setup/agent-runtime", tags=["Setup"])
async def get_agent_runtime():
    """Whether the agent bridge answers a strict ping now. Always 200; see ``ready``."""
    service = get_service()
    return (await check_agent_runtime(service.config)).to_dict()


@router.get("/v1/setup/first-bot", tags=["Setup"])
async def get_first_bot_defaults():
    """What the wizard pre-fills for the first agent."""
    service = get_service()
    try:
        prompt = await run_in_threadpool(_first_agent_prompt, service)
    except Exception as exc:  # noqa: BLE001 — mapped to HTTP below
        raise _http_error(exc, what="First bot defaults") from exc
    return {
        "default_system_prompt": prompt,
        "supports_orientation": True,
        "bot_type": "agent",
        "agent_backend": FIRST_BOT_AGENT_BACKEND,
    }


@router.post("/v1/setup/first-bot", tags=["Setup"])
async def create_first_bot(body: FirstBotRequest, http_request: Request,
                           user_id: str | None = _USER_ID_QUERY):
    """Create the tenant's first agent.

    Refuses with 503 unless the agent runtime answers a ping. Then the admin
    bot-profile writer validates and creates the bot: 409 if the slug exists,
    422 if the endpoint is unknown or can't run a ``claude-code`` agent.
    Preferences and the default are committed with the profile and welcome.
    """
    service = get_service()
    try:
        runtime = await check_agent_runtime(service.config)
        if not runtime.ready:
            raise HTTPException(status_code=503, detail=f"Agent runtime not ready: {runtime.detail}")
        actor = profile_actor(http_request, user_id)
        audience = user_id.strip() if user_id and actor == user_id.strip() else None
        if body.guide_me and (not audience or actor.startswith("bot:")):
            raise HTTPException(status_code=403, detail="Choose an administrator before starting the introduction")
        dispatcher = getattr(service, "_inter_bot_dispatcher", None)
        prompt = await run_in_threadpool(prepare_first_chat, service.config) if body.guide_me else None
        delivery = None
        preferences = _setup_preferences(body)
        # A new install's only bot is its coordinator (TASK-4069).
        team = await run_in_threadpool(read_coordinators, service.config)
        role, missing_roles = team.custom_bot_role() if team.required else (None, ())

        def finish_create(conn, profile):
            nonlocal delivery
            # A recovery sweep can claim the row at commit, before announcement.
            _write_first_bot_settings(conn, service.config, profile.slug, preferences)
            if body.guide_me is not None:
                delivery = record_choice(
                    conn, profile, opted_in=body.guide_me, user_id=audience,
                    prompt=prompt, store=dispatcher.store if dispatcher is not None else None,
                )

        try:
            bot = await _persist_bot_profile({
                    "slug": body.slug,
                    "name": body.name,
                    "description": body.description,
                    "system_prompt": body.system_prompt,
                    "requires_memory": True,
                    "voice_optimized": False,
                    # Speech installed: the first bot speaks its replies (TASK-3012).
                    "tts_mode": bool(body.voice_enabled),
                    "include_summaries": True,
                    "include_in_global_search": True,
                    "uses_tools": True,
                    "uses_search": True,
                    "uses_home_assistant": False,
                    "bot_type": "agent",
                    "agent_backend": FIRST_BOT_AGENT_BACKEND,
                    # The writer heals this to ``claude-proxy`` for non-Anthropic endpoints.
                    "harness": FIRST_BOT_AGENT_BACKEND,
                    "endpoint_id": body.endpoint_id,
                    **{key: value for key, value in (("color", body.color), ("avatar", body.avatar))
                       if value},
                    **({"tags": [role], "tags_assigned_by": actor} if role else {}),
                    profile_changes.CHANGED_BY: actor,
                }, create_only=True, on_create=finish_create,
                **({"before_create": partial(install_missing_roles, roles=missing_roles)}
                   if missing_roles else {}))
        except HTTPException as exc:
            # Retry after a partial setup (bot saved, default write failed):
            # the wizard resumes on this 409, so finish the default here first.
            # Never overwrites a default that names a saved bot (TASK-2404).
            if exc.status_code == 409:
                await run_in_threadpool(_record_first_default_bot, service, body.slug)
            raise
        if delivery is not None:
            try:
                dispatcher.announce_admitted(delivery)
            except Exception:
                log.exception("First chat announcement failed; dispatcher will recover the durable row")
    except Exception as exc:  # noqa: BLE001 — mapped to HTTP below
        raise _http_error(exc, what="First bot setup") from exc

    return {
        "ok": True,
        "bot": bot,
        "runtime": runtime.to_dict(),
        "preferences": preferences,
    }
