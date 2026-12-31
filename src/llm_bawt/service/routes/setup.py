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

With ``companion`` step 6 makes someone to talk to instead (TASK-4498): a chat
bot where the connection can run one, and the same bot on the agent runtime
where it can't, as on a plan sign-in. Neither gets a role.
"""

from __future__ import annotations

import json
import logging
import re
from functools import partial

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import text

from ...prompts.text import prompt_text
from ...seeding import FIRST_BOT_AGENT_BACKEND, seed_tenant
from ..agent_runtime import check_agent_runtime
from ...seeding.setup_role_dependencies import install_missing_roles
from .. import first_run, setup_connection
from ..setup_coordinator import read_coordinators
from ...utils.bot_identity import optional_default_bot_id
from ...utils.bot_partition import NEW_BOT_SLUG_PATTERN
from ..dependencies import get_bot_profile_store, get_runtime_settings_store, get_service
from ... import bot_profile_changes as profile_changes
from .settings import _USER_ID_QUERY, _persist_bot_profile, profile_actor

log = logging.getLogger(__name__)
router = APIRouter()

FIRST_AGENT_PROMPT_KEY = "setup.first_agent_prompt"
COMPANION_PROMPT_KEY = "setup.companion_prompt"

_DOMAIN_RE = re.compile(r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


class TenantPreferences(BaseModel):
    exposure: str | None = Field(default=None, pattern=r"^(private|public)$")
    domains: list[str] | None = Field(default=None, max_length=10)
    install_facts: first_run.InstallFacts | None = None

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


class Companion(BaseModel):
    """Someone to talk to. ``about`` is what the person wrote about them."""

    about: str = Field(default="", max_length=280)


class FirstBotRequest(TenantPreferences):
    """Create the tenant's first agent on an existing catalog endpoint.

    The harness is never accepted from the client: the bot-profile writer
    derives it from the endpoint's access path.
    """

    endpoint_id: int = Field(gt=0)
    slug: str = Field(pattern=NEW_BOT_SLUG_PATTERN)
    name: str = Field(min_length=1, max_length=255)
    description: str = Field(default="", max_length=2000)
    system_prompt: str = ""  # a companion's is written here
    companion: Companion | None = None
    # Optional identity chosen in the wizard; omitted keeps the automatic look.
    # Same shape as the admin bot-profile create (palette key / avatar ref).
    color: str | None = Field(default=None, max_length=64)
    avatar: str | None = Field(default=None, max_length=2048)
    voice_enabled: bool = False  # this bot speaks its replies
    first_job: first_run.FirstJob | None = None

    @model_validator(mode="after")
    def has_a_prompt(self) -> "FirstBotRequest":
        if self.companion is None and not self.system_prompt:
            raise ValueError("system_prompt is required")
        return self


def _setup_preferences(body: TenantPreferences | None) -> dict[str, object]:
    if body is None:
        return {}
    values = {
        "tenant.exposure": body.exposure,
        "tenant.domains": body.domains,
        first_run.FACTS_KEY: (body.install_facts.model_dump(exclude_none=True)
                              if body.install_facts is not None else None),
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
    encoded = conn.execute(text("""
        SELECT value_json FROM runtime_settings
        WHERE scope_type='global' AND scope_id='*' AND key='default_bot'
    """)).scalar_one_or_none()
    try:
        default = json.loads(encoded) if encoded is not None else None
    except ValueError:
        default = None  # An unreadable setting is not a configured default.
    if default is None:
        default = config.DEFAULT_BOT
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


def _bot_kind(config, body: FirstBotRequest) -> tuple[bool, dict[str, object]]:
    """Whether this bot needs the agent runtime, and the profile fields that follow from it."""
    agent = {
        "bot_type": "agent",
        "agent_backend": FIRST_BOT_AGENT_BACKEND,
        # The writer heals this to ``claude-proxy`` for non-Anthropic endpoints.
        "harness": FIRST_BOT_AGENT_BACKEND,
        "endpoint_id": body.endpoint_id,
        "system_prompt": body.system_prompt,
    }
    if body.companion is None:
        return True, agent
    prompt = prompt_text(COMPANION_PROMPT_KEY, variables={
        "name": body.name, "about": body.companion.about.strip() or "Good company."}, config=config)
    chat = setup_connection.chat_endpoint(config, body.endpoint_id)
    if chat is not None:
        return False, {"bot_type": "chat", "harness": "chat", "endpoint_id": chat, "system_prompt": prompt}
    # Only a chat bot gets the companion style with each message, so an agent keeps it in its own prompt.
    return True, {**agent, "system_prompt": f"{prompt}\n\n{prompt_text('companion.base', config=config)}"}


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


@router.get("/v1/setup/first-run", tags=["Setup"])
def get_first_run():
    """What setup chose and what the installer found."""
    return first_run.view(get_service().config)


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
        "bot_type": "agent",
        "agent_backend": FIRST_BOT_AGENT_BACKEND,
    }


@router.post("/v1/setup/first-bot", tags=["Setup"])
async def create_first_bot(body: FirstBotRequest, http_request: Request,
                           user_id: str | None = _USER_ID_QUERY):
    """Create the tenant's first bot.

    Refuses an agent with 503 unless the agent runtime answers a ping. Then the admin
    bot-profile writer validates and creates the bot: 409 if the slug exists,
    422 if the endpoint is unknown or can't run a ``claude-code`` agent.
    Preferences and the default are committed with the profile and welcome.
    """
    service = get_service()
    try:
        on_agent_runtime, kind = await run_in_threadpool(_bot_kind, service.config, body)
        runtime = await check_agent_runtime(service.config) if on_agent_runtime else None
        if runtime and not runtime.ready:
            raise HTTPException(status_code=503, detail=f"Agent runtime not ready: {runtime.detail}")
        companion = body.companion is not None
        actor = profile_actor(http_request, user_id)
        audience = user_id.strip() if user_id and actor == user_id.strip() else None
        job = body.first_job
        if job and (not audience or actor.startswith("bot:")):
            raise HTTPException(status_code=403, detail="Choose an administrator before the first job")
        preferences = _setup_preferences(body)
        # A new install's only bot is its coordinator (TASK-4069), unless it's someone to talk to.
        team = None if companion else await run_in_threadpool(read_coordinators, service.config)
        role, missing_roles = team.custom_bot_role() if team and team.required else (None, ())

        def finish_create(conn, profile):
            _write_first_bot_settings(conn, service.config, profile.slug, preferences)

        try:
            bot = await _persist_bot_profile({
                    "slug": body.slug,
                    "name": body.name,
                    "description": body.description,
                    "requires_memory": True,
                    "voice_optimized": False,
                    # Speech installed: the first bot speaks its replies (TASK-3012).
                    "tts_mode": body.voice_enabled,
                    "include_summaries": True,
                    "include_in_global_search": True,
                    "uses_tools": True,
                    "uses_search": True,
                    "uses_home_assistant": False,
                    **kind,
                    **{key: value for key, value in (("color", body.color), ("avatar", body.avatar))
                       if value},
                    **({"tags": [role], "tags_assigned_by": actor} if role else {}),
                    profile_changes.CHANGED_BY: actor,
                }, create_only=True, on_create=finish_create,
                **({"before_create": partial(install_missing_roles, roles=missing_roles)}
                   if missing_roles else {}),
                **({"runtime_settings": {"companion_style": True}} if not on_agent_runtime else {}))
        except HTTPException as exc:
            # Retry after a partial setup (bot saved, default write failed):
            # the wizard resumes on this 409, so finish the default here first.
            # Never overwrites a default that names a saved bot (TASK-2404).
            if exc.status_code == 409:
                await run_in_threadpool(_record_first_default_bot, service, body.slug)
                if job and await run_in_threadpool(get_bot_profile_store(service.config).get, body.slug):
                    await run_in_threadpool(first_run.start, service, body.slug, user_id=audience, job=job, companion=companion)
            raise
        if job:
            await run_in_threadpool(first_run.start, service, body.slug, user_id=audience, job=job, companion=companion)
    except Exception as exc:  # noqa: BLE001 — mapped to HTTP below
        raise _http_error(exc, what="First bot setup") from exc

    return {
        "ok": True,
        "bot": bot,
        "runtime": runtime.to_dict() if runtime else None,
        "preferences": preferences,
    }
