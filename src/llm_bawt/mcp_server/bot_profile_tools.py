"""``bots_profile_patch``: one bot edits another bot's profile (TASK-1521).

The write goes through the app's ``PATCH /v1/bots/{slug}/profile``. That route
owns the reload, cache invalidation and SOUL push, and its store write takes
the bot lock. What this tool adds:

- The caller comes only from the signed turn capability; ``updated_by`` is
  stamped from it, never from an argument. A caller can't change its own tags
  (``self_tag_edit_refused``): another bot or a person does that.
- Private bots and unknown bots get the same ``access_denied``. The private
  tag can't be added or removed here, nor can a role carrying the
  grant-manager capability (a global runtime setting): a person assigns those.
- Any bot may switch another bot's model (TASK-1818, TASK-3746). The caller names an endpoint; the tool looks it up in the same catalog list the
  UI model picker shows for the bot's runtime and writes what a pick writes
  (``default_model``, ``endpoint_id`` and the runtime's ``harness``), so the
  app route applies the same session and prompt handling as a UI switch.
- The agent runtime (TASK-1581): ``agent_backend`` (null is the chat runtime)
  is a model switch too, and names the endpoint from the
  new runtime's picker. ``agent_backend_config`` is a full replace (null
  clears). A caller may change its own runtime like its own model: the route
  reloads the profile and rotates threads on a runtime switch, so the change
  applies from the bot's next turn; the turn that made it finishes as is.
- House tenancy (TASK-2175): ``house`` and ``house_pinned`` of another bot
  need a role with the ``bots_house_assign_capability`` capability (unset:
  ``coordinate``). The app route's house lock and validation apply as for any
  profile write. A bot never edits its own house here; it uses ``self_house``.
- A new ``default_voice`` is saved only if the voice server would speak it now
  (TASK-5156); ``find_voice`` lists what it can speak. Other fields of a bot
  whose voice is already broken stay editable.
- Every write is a compare-and-set. The tool sends ``expected_tags`` (the tag
  set it read) and ``expected_fields`` (the caller's ``expected`` or the values
  it read) for each changed field, so a concurrent write makes this one 409
  instead of being clobbered. If the bot turned private in between, that 409
  answers ``access_denied``.
- The result holds before/after for each changed field and a ready rollback
  call. The app writes the audit row (``bot_profile_changes``) with the reason.

Capability escalation through another bot's tags is out of scope: llm-bawt
is open by design and BawtHub is the auth layer.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from llm_bawt.service_urls import app_url
from llm_bawt.renaming.bot_renames import slug_after
from llm_bawt.setting_definitions import SETTING_DEFINITIONS
from llm_bawt.bot_access import BotAccessError, BotPolicyResolver
from llm_bawt.bot_tags import BehaviorTag
from llm_bawt.task_turn_context import TaskTurnContextError

from .bot_profile_api import request_profile
from .registry import mcp
from .tool_access import Access
from .task_association import current_task_turn_context
from .voices import VoicesUnreadable, find_voices, voice_problem

logger = logging.getLogger(__name__)

_APP_BASE_URL = app_url()
_TIMEOUT_S = 30.0
_REASON_MAX = 1000

TAGS = "tags"
MODEL = "default_model"
ENDPOINT = "endpoint_id"
HARNESS = "harness"
VOICE = "default_voice"
#: The model switch: an endpoint (and optionally the model it must serve).
MODEL_FIELDS = frozenset({MODEL, ENDPOINT})
#: The agent runtime (TASK-1581). A backend change is a runtime switch: it
#: names the new runtime's endpoint.
BACKEND = "agent_backend"
#: The runtime's settings object, a full replace validated by the app route.
BACKEND_CONFIG = "agent_backend_config"
#: Persona, presentation and capability-flag fields, the model switch and the
#: agent runtime. harness is derived from the endpoint, never set; bot_type
#: (derived from the backend) and the legacy privacy flag are not editable here.
ALLOWED_FIELDS = frozenset({
    TAGS, "name", "description", "color", "cli_color", "avatar", VOICE, "system_prompt",
    "prompt_override_id", "requires_memory", "voice_optimized", "tts_mode", "uses_tools",
    "uses_search", "uses_home_assistant", *MODEL_FIELDS, BACKEND, BACKEND_CONFIG,
    "house", "house_pinned",
})
#: Another bot's house tenancy: coordinators only (TASK-2175). A bot moves
#: itself with ``self_house``, never through this tool.
HOUSE_FIELDS = frozenset({"house", "house_pinned"})
#: Global runtime setting naming the role capability whose holders assign or
#: pin another bot's house (TASK-2175).
HOUSE_ASSIGN_CAPABILITY_SETTING = "bots_house_assign_capability"
#: Agent backends whose picker scope is the chat harness (endpointScopeFor in BawtHub).
_CHAT_BACKENDS = frozenset({"", "default", "chat"})
CHAT_HARNESS = "chat"


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _error(error: str, message: str, **extra: Any) -> str:
    return _dump({"error": error, "message": message, **extra})


def _denied() -> str:
    # Unknown and private are intentionally indistinguishable.
    return _error("access_denied", "no such editable bot")


async def _held_avatar(avatar: Any) -> str | None:
    """Refuse an avatar the app would fetch while computer access is off (TASK-4073).

    The app requests it from the home network, so a locked bot could reach a
    device through it. Refused before saving: a stored one is fetched later.
    """
    from llm_bawt.computer_access import tools_held
    from llm_bawt.media.avatar import is_fetched

    if isinstance(avatar, str) and is_fetched(avatar) and await asyncio.to_thread(tools_held):
        return _error("computer_access_off", "computer access is off, so an avatar can't be a web "
                      "address; nothing was saved. Use an emoji.")
    return None


async def _unspeakable(voice: str) -> str | None:
    """Refuse a voice that would leave the bot silent (TASK-5156)."""
    try:
        problem = await voice_problem(voice)
    except VoicesUnreadable as error:
        return _error("voice_unchecked", f"{error} Nothing was saved.")
    if problem is None:
        return None
    return _error("voice_unavailable", f"{problem.rstrip('.')}. Nothing was saved.", voice=voice,
                  next="find_voice, e.g. 'British man', lists voices that can speak now")


def _same(field: str, left: Any, right: Any) -> bool:
    if field == TAGS:
        return sorted(left or []) == sorted(right or [])
    return left == right


def _current(profile: dict[str, Any], field: str) -> Any:
    value = profile.get(field)
    return sorted(value or []) if field == TAGS else value


async def _resolve_access():
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine
    return await BotPolicyResolver(get_shared_engine(Config())).resolve()


def _global_settings() -> dict[str, Any]:
    from llm_bawt.service.dependencies import get_runtime_settings_store
    from llm_bawt.utils.config import Config
    return get_runtime_settings_store(Config()).get_scope_settings("global", "*")


def _setting(settings: dict[str, Any], key: str) -> str | None:
    value = settings.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _protected_roles() -> frozenset[str]:
    """Roles carrying the grant manager's capability (TASK-1609: a bot that could
    hand those out could ordain a peer that ordains it). Grant tags themselves are
    refused downstream (grant_locked). Every other role, coordinator included,
    is editable here (TASK-3353).
    """
    from llm_bawt.bot_tags import grants
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    capability = grants.manager_capability(_global_settings())
    if capability is None:
        return frozenset()
    with get_shared_engine(Config()).connect() as conn:
        return frozenset(grants.manager_roles(conn, capability))


def _may_assign_houses(bot_slug: str) -> bool:
    """Whether ``bot_slug`` holds a role carrying the house-assign capability."""
    from llm_bawt.bot_tags import grants
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    capability = (_setting(_global_settings(), HOUSE_ASSIGN_CAPABILITY_SETTING)
                  or SETTING_DEFINITIONS[HOUSE_ASSIGN_CAPABILITY_SETTING].default)
    with get_shared_engine(Config()).connect() as conn:
        return grants.holds_capability(conn, bot_slug, capability)


#: Profile fields a read returns besides tags (TASK-2910). system_prompt is
#: reported by length only; the rest are short.
_READ_FIELDS = ("name", "description", "default_voice", "default_model", ENDPOINT, HARNESS, BACKEND,
                "house", "house_pinned", "prompt_override_id", "uses_tools", "uses_search")


def _tag_catalog() -> dict[str, dict[str, Any]]:
    """Every tag the install defines: kind, description and capabilities."""
    from sqlalchemy import text

    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    with get_shared_engine(Config()).connect() as conn:
        rows = conn.execute(text(
            "SELECT slug, kind, description, capabilities FROM bot_tag_catalog ORDER BY kind, slug"
        )).all()
    return {slug: {k: v for k, v in (("kind", kind), ("description", description or None),
                                      ("capabilities", list(caps or []) or None)) if v is not None}
            for slug, kind, description, caps in rows}


def _endpoint_option(row: dict[str, Any]) -> dict[str, Any]:
    option = {"id": row.get("id"), "model": row.get("model_key"),
              "access": row.get("access_path_key")}
    eligibility = row.get("eligibility") or {}
    if eligibility.get("eligible") is False:
        option["unusable"] = str(eligibility.get("reason") or "route not usable")
    return option


async def _read(slug: str) -> str:
    """bots_profile_patch without ``changes``: what a patch needs to know."""
    try:
        access = await _resolve_access()
    except BotAccessError as error:
        return _error(error.code, "bot policy unavailable")
    if slug not in access.partitions or slug in access.private_bots:
        return _denied()
    try:
        read = await request_profile("GET", slug)
    except Exception:
        logger.exception("bots_profile_patch: profile read failed for %s", slug)
        return _error("unavailable", "could not read the profile")
    if read.status_code == 404:
        return _denied()
    if read.status_code >= 400:
        return _error("unavailable", f"profile read failed ({read.status_code})")
    profile = read.json()
    if BehaviorTag.PRIVATE in (profile.get(TAGS) or []):
        return _denied()
    result: dict[str, Any] = {
        "profile": {**{field: profile.get(field) for field in _READ_FIELDS},
                    TAGS: sorted(profile.get(TAGS) or []),
                    "system_prompt_chars": len(profile.get("system_prompt") or "")},
    }
    try:
        endpoints = await _picker_endpoints(profile.get(BACKEND))
        result["endpoints"] = [_endpoint_option(row) for row in endpoints]
    except Exception:
        logger.exception("bots_profile_patch: model catalog read failed")
        result["endpoints_error"] = "could not read the model catalog"
    try:
        result["tag_catalog"] = await asyncio.to_thread(_tag_catalog)
    except Exception:
        logger.exception("bots_profile_patch: tag catalog read failed")
        result["tag_catalog_error"] = "could not read the tag catalog"
    return _dump(result)


async def _picker_endpoints(agent_backend: str | None) -> list[dict[str, Any]]:
    """The endpoints the UI model picker lists for a bot on ``agent_backend``."""
    import httpx
    from agent_bridge.shared_tls import shared_tls

    backend = (agent_backend or "").strip().lower()
    params = ({"harness": CHAT_HARNESS} if backend in _CHAT_BACKENDS
              else {"agent_backend": backend})
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        response = await client.get(f"{_APP_BASE_URL}/v1/models/catalog/endpoints",
                                    params=params, timeout=_TIMEOUT_S)
    response.raise_for_status()
    return list(response.json().get("endpoints") or [])


def _registered_backends() -> frozenset[str]:
    from llm_bawt.agent_backends import list_backends
    return frozenset(list_backends())


async def _model_assignment(changes: dict[str, Any], profile: dict[str, Any]
                            ) -> tuple[dict[str, Any] | None, str | None]:
    """The profile fields a picker pick of ``changes[endpoint_id]`` writes, or an error.

    The picker is the one for the bot's runtime after this write, so a backend
    switch picks from the new backend's list.
    """
    endpoint_id = changes[ENDPOINT]
    backend = (changes.get(BACKEND, profile.get(BACKEND)) or "").strip().lower()
    try:
        endpoints = await _picker_endpoints(backend)
    except Exception:
        logger.exception("bots_profile_patch: model catalog read failed")
        return None, _error("unavailable", "could not read the model catalog")
    endpoint = next((row for row in endpoints if row.get("id") == endpoint_id), None)
    if endpoint is None:
        return None, _error("unknown_endpoint",
                            f"endpoint {endpoint_id} is not in this bot's model catalog")
    if MODEL in changes and changes[MODEL] != endpoint.get("model_key"):
        return None, _error("model_endpoint_mismatch",
                            f"endpoint {endpoint_id} serves {endpoint.get('model_key')!r}, "
                            f"not {changes[MODEL]!r}", endpoint_model=endpoint.get("model_key"))
    eligibility = endpoint.get("eligibility") or {}
    if eligibility.get("eligible") is False:
        return None, _error("endpoint_ineligible", str(eligibility.get("reason")
                                                       or "this endpoint's route isn't usable"))
    harness = endpoint.get(HARNESS) or (CHAT_HARNESS if backend in _CHAT_BACKENDS else backend)
    return {MODEL: endpoint.get("model_key"), ENDPOINT: endpoint_id, HARNESS: harness}, None


def _validate(changes: Any, reason: Any, expected: Any) -> str | None:
    if not isinstance(changes, dict) or not changes:
        return _error("invalid_request", "changes must be a non-empty object of field: value")
    refused = sorted(set(changes) - ALLOWED_FIELDS)
    if refused:
        return _error("field_not_allowed", f"not editable here: {refused}",
                      allowed=sorted(ALLOWED_FIELDS))
    if MODEL in changes and ENDPOINT not in changes:
        return _error("invalid_request", "a model switch names endpoint_id (the model it serves "
                      "is written with it); default_model alone is refused")
    # No null: the profile route requires an endpoint for every harness
    # (bot_profile_validation._validate_model_endpoint), so there is no clear.
    if ENDPOINT in changes and not (
            isinstance(changes[ENDPOINT], int) and not isinstance(changes[ENDPOINT], bool)):
        return _error("invalid_request", "endpoint_id must be an integer catalog endpoint id; "
                      "a bot's model can be switched, not cleared")
    if MODEL in changes and not isinstance(changes[MODEL], str):
        return _error("invalid_request", "default_model must be a model key")
    if BACKEND in changes:
        # null is the chat runtime (no agent backend): a supported state, and
        # what a rollback of a chat -> agent switch names.
        if changes[BACKEND] is not None and (
                not isinstance(changes[BACKEND], str) or not changes[BACKEND].strip()):
            return _error("invalid_request", "agent_backend must be a backend name, "
                          "or null for the chat runtime")
        if ENDPOINT not in changes:
            return _error("invalid_request", "an agent_backend switch names endpoint_id from the "
                          "new runtime's model catalog")
    if BACKEND_CONFIG in changes and not (
            changes[BACKEND_CONFIG] is None or isinstance(changes[BACKEND_CONFIG], dict)):
        return _error("invalid_request",
                      "agent_backend_config must be an object (a full replace) or null to clear it")
    if VOICE in changes and not isinstance(changes[VOICE], str | None):
        return _error("invalid_request", "default_voice must be a voice id, or null for the default voice")
    if TAGS in changes and (not isinstance(changes[TAGS], list)
                            or not all(isinstance(tag, str) for tag in changes[TAGS])):
        return _error("invalid_request", "tags must be a list of tag slugs (a full-set replace)")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > _REASON_MAX:
        return _error("invalid_request", f"reason is required (1-{_REASON_MAX} characters)")
    if expected is not None:
        if not isinstance(expected, dict):
            return _error("invalid_request", "expected must be an object of field: value")
        stray = sorted(set(expected) - set(changes))
        if stray:
            return _error("invalid_request", f"expected names fields not in changes: {stray}")
    return None


@mcp.tool(
    name="bots_profile_patch",
    # Resolves the policy itself; refuses private and unknown targets alike, for every caller.
    access=Access.ACTS_ON_BOT,
    description=(
        "Edit a bot's profile/tags (full set)/model/backend/house; "
        "compare-and-set, 409 writes nothing. Name sets ID, yours too. "
        "Private bots and own tags refused. Returns rollback. "
        "Omit changes to read profile, endpoints, tag catalog. "
        "find_voice ('British man', '' for all) lists default_voice ids that can speak now."
    ),
)
async def bots_profile_patch(
    bot_id: str,
    changes: dict[str, Any] | None = None,
    reason: str | None = None,
    expected: dict[str, Any] | None = None,
    find_voice: str | None = None,
) -> str:
    """Edit another bot's profile fields or tags as a compare-and-set.

    Args:
        bot_id: The bot to edit. A private bot is refused, except for its own ``name``.
        changes: Omit to read instead: the profile, the endpoints its runtime
            can switch to (id, model, access; ``unusable`` with a reason) and
            the tag catalog with descriptions (TASK-2910).
            Field -> new value. ``name`` also changes the bot's ID to match
            (``new_bot_id`` in the reply), once it is idle. ``tags`` is a full-set replace; the
            private tag and protected roles can't be added or removed.
            ``endpoint_id`` (with optional ``default_model`` it must serve)
            switches the model.
            ``agent_backend`` switches the runtime and must come with an
            ``endpoint_id`` from that runtime's catalog.
            ``agent_backend_config`` replaces the runtime settings object.
            ``house``/``house_pinned``: coordinators only.
        reason: Why; stored on the audit row.
        expected: Optional field -> value you read. Fields you change but leave
            out here are pinned to the value read just before the write.
        find_voice: Lists voices instead of editing: the closest that can speak
            now, and ``need_connection`` for those whose engine isn't set up.
    """
    try:
        turn = current_task_turn_context()
    except TaskTurnContextError:
        return _error("unauthorized", "a trusted turn capability is required")
    if find_voice is not None:
        if changes is not None:
            return _error("invalid_request", "find_voice only lists; send changes in another call")
        try:
            return _dump(await find_voices(find_voice))
        except VoicesUnreadable as error:
            return _error("voice_unchecked", str(error))
    if changes is None and expected is None:
        slug = bot_id.strip().lower() if isinstance(bot_id, str) else ""
        return await _read(slug)
    invalid = _validate(changes, reason, expected)
    if invalid is not None:
        return invalid
    held = await _held_avatar(changes.get("avatar"))
    if held is not None:
        return held
    if BACKEND in changes and changes[BACKEND] is not None:
        changes = {**changes, BACKEND: changes[BACKEND].strip().lower()}
        try:
            known = _registered_backends()
        except Exception:
            logger.exception("bots_profile_patch: backend registry unreadable")
            return _error("unavailable", "agent backend registry unavailable")
        if changes[BACKEND] not in known:
            return _error("unknown_backend", f"no agent backend named {changes[BACKEND]!r}",
                          backends=sorted(known))
    if changes.get(VOICE):
        changes = {**changes, VOICE: changes[VOICE].strip()}
    expected = dict(expected or {})
    slug = bot_id.strip().lower() if isinstance(bot_id, str) else ""
    if TAGS in changes and slug == turn.bot_id.strip().lower():
        return _error("self_tag_edit_refused", "a bot can't change its own tags")
    if HOUSE_FIELDS & set(changes):
        if slug == turn.bot_id.strip().lower():
            return _error("self_house_refused", "move yourself with self_house, not this tool")
        try:
            allowed = await asyncio.to_thread(_may_assign_houses, turn.bot_id.strip().lower())
        except Exception:
            logger.exception("bots_profile_patch: house-assign capability unreadable")
            return _error("unavailable", "bot tag policy unavailable")
        if not allowed:
            return _error("capability_required",
                          "assigning or pinning another bot's house needs a coordinator role")
        if changes.get("house") or changes.get("house_pinned"):
            from llm_bawt.computer_access import tools_held

            if await asyncio.to_thread(tools_held):  # TASK-5091: its turns run in the workspace
                return _error("computer_access_off", "Houses need computer access, which is off; "
                              "that bot already has its own space in the workspace.")

    try:
        access = await _resolve_access()
    except BotAccessError as error:
        return _error(error.code, "bot policy unavailable")
    # A private bot can still take a new name its user gives it.
    renames_itself = slug == turn.bot_id.strip().lower() and set(changes) == {"name"}
    if slug not in access.partitions or (slug in access.private_bots and not renames_itself):
        return _denied()

    try:
        read = await request_profile("GET", slug)
    except Exception:
        logger.exception("bots_profile_patch: profile read failed for %s", slug)
        return _error("unavailable", "could not read the profile")
    if read.status_code == 404:
        return _denied()
    if read.status_code >= 400:
        return _error("unavailable", f"profile read failed ({read.status_code})")
    profile = read.json()
    current_tags = sorted(profile.get(TAGS) or [])
    if BehaviorTag.PRIVATE in current_tags and not renames_itself:
        return _denied()
    if TAGS in changes and BehaviorTag.PRIVATE in changes[TAGS]:
        return _error("private_tag_locked", "the private tag can't be changed with this tool")
    if TAGS in changes:
        try:
            locked = await asyncio.to_thread(_protected_roles)
        except Exception:
            logger.exception("bots_profile_patch: protected roles unreadable")
            return _error("unavailable", "bot tag policy unavailable")
        moved = sorted(locked & (set(changes[TAGS]) ^ set(current_tags)))
        if moved:
            return _error("tag_locked", "grant-manager roles can't be changed with this "
                          f"tool: {moved}", tags=moved)
    if ENDPOINT in changes:
        assignment, refused = await _model_assignment(changes, profile)
        if refused is not None:
            return refused
        changes = {**{k: v for k, v in changes.items() if k not in MODEL_FIELDS}, **assignment}

    stale = {field: _current(profile, field) for field, value in expected.items()
             if not _same(field, value, _current(profile, field))}
    if stale:
        return _error("conflict", "fields changed since you read them; nothing was saved",
                      code="fields_changed", current=stale)
    changed = {field: value for field, value in changes.items()
               if not _same(field, value, _current(profile, field))
               # A bot can have its name already and still be on an older ID.
               or (field == "name" and slug_after(slug, str(value)))}
    if not changed:
        return _error("no_change", "every field already has the requested value")
    if changed.get(VOICE) and (refused := await _unspeakable(changed[VOICE])) is not None:
        return refused

    body: dict[str, Any] = dict(changed)
    body.update({
        "updated_by": f"bot:{turn.bot_id}",
        "change_note": reason.strip(),
        "expected_tags": current_tags,
    })
    pinned = {field: expected.get(field, profile.get(field)) for field in changed if field != TAGS}
    if pinned:
        body["expected_fields"] = pinned

    try:
        written = await request_profile("PATCH", slug, body)
    except Exception:
        logger.exception("bots_profile_patch: profile write failed for %s", slug)
        return _error("unavailable", "the write's outcome is unknown; read the profile before retrying")
    detail = _detail(written)
    if written.status_code == 409:
        if (isinstance(detail, dict) and detail.get("code") == "tags_changed"
                and BehaviorTag.PRIVATE in (detail.get("current_tags") or [])):
            return _denied()
        if isinstance(detail, dict):
            return _error("conflict", str(detail.get("message") or "the profile changed; nothing was saved"),
                          code=detail.get("code"),
                          current=detail.get("current") or detail.get("current_tags"))
        return _error("conflict", str(detail))
    if written.status_code == 404:
        return _denied()
    if written.status_code >= 400:
        return _error("rejected", f"the app refused the write ({written.status_code})", detail=detail)

    after = written.json()
    diff = {field: {"before": _current(profile, field), "after": _current(after, field)}
            for field in changed}
    return _dump({
        "bot_id": slug,
        "updated_by": body["updated_by"],
        "reason": body["change_note"],
        "changed": diff,
        **({"new_bot_id": after["renaming_to"], "new_bot_id_note": (
            "The bot's ID changes to this, with everything it has, once it finishes what it is doing. "
            "The old ID keeps working.")} if after.get("renaming_to") else {}),
        "rollback": _rollback(diff, profile, after),
    })


def _rollback(diff: dict[str, dict[str, Any]], before: dict[str, Any],
              after: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The call that undoes this write.

    harness follows the endpoint, so it is never named; a model switch is
    undone as a whole (endpoint and model) even if only one of them changed.
    """
    fields = [field for field in diff if field != HARNESS]
    if (MODEL_FIELDS | {BACKEND}) & set(fields):
        fields = [field for field in fields if field not in MODEL_FIELDS] + [MODEL, ENDPOINT]
    return {"changes": {field: _current(before, field) for field in fields},
            "expected": {field: _current(after, field) for field in fields}}


def _detail(response) -> Any:
    try:
        return response.json().get("detail")
    except Exception:
        return response.text
