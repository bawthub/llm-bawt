"""Service-token-gated named secrets for BawtHub auth (TASK-1467 §10, TASK-1472).

``GET/PUT /v1/internal/secrets/bawthub-auth/{name}`` where ``name`` is
``session-secret`` or ``oidc/<providerId>``. The bearer is checked before
anything else, so an unauthenticated caller learns nothing about which names
exist. A PUT never echoes the value.

TASK-2942: ``bot/<name>`` secrets (the in-chat secret form) may also carry
an expiry, can be deleted, and are listed by name and dates only through
``GET /v1/internal/bot-secrets``. Bot scripts read one value through
``GET /v1/bot-secrets/{name}``, which the bridge ``vault`` gate opens instead
of the service token.

TASK-3871: ``POST /v1/internal/bot-secrets/{name}/reveal`` returns one value for
a signed-in person's browser. It needs the service bearer and is not in
``bot_admin_access.RULES``, so no bot turn can call it. Bot scripts store a
short-lived copy to show with ``POST /v1/bot-secrets`` (same gate as the read).

TASK-3928: ``POST /v1/bot-secrets/{name}/show`` gives a script the receipt the
``secret_show`` tool returns, after the same checks. It carries no value. When an
approval policy covers ``secret_show``, the script is refused and the bot has to
call the tool, where the approval happens.

TASK-4735: a save may say what a bot secret is for and which bot asked, and
``create_only`` refuses a name in use instead of replacing it.
``PATCH /v1/internal/bot-secrets/{name}`` changes only the fields it is given.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from agent_bridge.approval import evaluate
from llm_bawt.bawthub_auth.secret_store import (
    BOT_PREFIX,
    MAX_PURPOSE_CHARS,
    MAX_VALUE_CHARS,
    BawtHubAuthSecretStore,
    BotSecretInfo,
    SecretNote,
    SecretUnreadable,
    is_bot_secret,
    is_create_only,
    valid_secret_name,
)
from llm_bawt.service import bridge_gate
from llm_bawt.service.dependencies import get_service, get_tool_approval_policy_store
from llm_bawt.task_turn_context import (
    TASK_TURN_CONTEXT_HEADER,
    TaskTurnContextError,
    open_task_turn_context,
)
from llm_bawt.utils.db import get_shared_engine

from .service_auth import NO_STORE, require_service_token

logger = logging.getLogger(__name__)
PREFIX = "/v1/internal/secrets/bawthub-auth"
# A bot secret lives at most a year; "never" is no expiry at all.
MAX_EXPIRES_IN_SECONDS = 366 * 24 * 3600
MAX_SHARE_SECONDS = 24 * 3600


def get_secret_store() -> BawtHubAuthSecretStore:
    engine = get_shared_engine(get_service().config)
    if engine is None:
        raise HTTPException(503, "secret_store_unavailable", headers=NO_STORE)
    return BawtHubAuthSecretStore(engine)


router = APIRouter(prefix=PREFIX, dependencies=[Depends(require_service_token)],
                   tags=["Internal"])


class SecretWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str = Field(min_length=1, max_length=MAX_VALUE_CHARS)
    # TASK-2942: bot secrets only; omitted or null keeps it until deleted.
    expires_in_seconds: int | None = Field(default=None, ge=60, le=MAX_EXPIRES_IN_SECONDS)
    # TASK-4735: bot secrets only.
    purpose: str | None = Field(default=None, max_length=MAX_PURPOSE_CHARS)
    asked_by: str | None = Field(default=None, max_length=255)
    create_only: bool = False


class SecretEdit(BaseModel):
    """An omitted field stays as it is; a null expiry means never."""
    model_config = ConfigDict(extra="forbid")
    value: str = Field(default="", min_length=1, max_length=MAX_VALUE_CHARS)
    purpose: str | None = Field(default=None, max_length=MAX_PURPOSE_CHARS)
    expires_in_seconds: int | None = Field(default=None, ge=60, le=MAX_EXPIRES_IN_SECONDS)


class SecretShare(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str = Field(min_length=1, max_length=MAX_VALUE_CHARS)
    expires_in_seconds: int = Field(default=3600, ge=60, le=MAX_SHARE_SECONDS)


class SecretCard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1, max_length=500)
    username: str = Field(default="", max_length=500)


def _card_allowed(arguments: dict) -> bool:
    """Whether the bot's own ``secret_show`` call would run without an approval.

    The signed turn doesn't name its backend, so a rule for any backend holds
    the card; the tool call the bot is sent to then applies the exact rule.
    """
    policies = get_tool_approval_policy_store(get_service().config).compile_bundle().policies
    return all(evaluate(policies, backend, "mcp__bawthub__secret_show", arguments).is_allowed
               for backend in {"*", *(policy.backend_scope for policy in policies)})


def _known(name: str) -> str:
    if not valid_secret_name(name):
        raise HTTPException(404, "not_found", headers=NO_STORE)
    return name


@router.get("/{name:path}")
async def get_secret(name: str, store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    name = _known(name)
    try:
        value = await run_in_threadpool(store.get, name)
    except SecretUnreadable:
        logger.error("bawthub-auth secret %s is stored but can't be decrypted", name)
        raise HTTPException(503, "secret_unreadable", headers=NO_STORE) from None
    if value is None:
        raise HTTPException(404, "not_found", headers=NO_STORE)
    return JSONResponse({"name": name, "value": value}, headers=NO_STORE)


def _expiry(seconds: int | None) -> datetime | None:
    return datetime.now(UTC) + timedelta(seconds=seconds) if seconds is not None else None


async def _read_body(request: Request, model: type[BaseModel]):
    # Parsed here, not as a declared body parameter: FastAPI decodes a declared
    # body before router dependencies run, so malformed JSON would answer 422
    # ahead of the bearer check. Errors never echo the submitted value.
    try:
        return model.model_validate_json(await request.body())
    except ValidationError as error:
        detail = error.errors(include_url=False, include_input=False, include_context=False)
        raise HTTPException(422, detail, headers=NO_STORE) from None


@router.put("/{name:path}")
async def put_secret(name: str, request: Request,
                     store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    return await _save(_known(name), request, store)


async def _save(name: str, request: Request, store: BawtHubAuthSecretStore, user_id: str | None = None):
    body = await _read_body(request, SecretWrite)
    if body.model_fields_set - {"value"} and not is_bot_secret(name):
        raise HTTPException(422, "only bot secrets expire or carry a purpose", headers=NO_STORE)
    if is_create_only(name):
        if not await run_in_threadpool(store.create_if_absent, name, body.value):
            raise HTTPException(409, "exists", headers=NO_STORE)
        logger.info("bawthub-auth secret %s created", name)
        return JSONResponse({"name": name, "created": True}, status_code=201, headers=NO_STORE)
    expires_at = _expiry(body.expires_in_seconds)
    note = SecretNote(purpose=(body.purpose or "").strip(), asked_by=body.asked_by, added_by=user_id)
    save = store.create_if_absent if body.create_only else store.put
    created = await run_in_threadpool(save, name, body.value, expires_at, note)
    if body.create_only and not created:
        raise HTTPException(409, "exists", headers=NO_STORE)
    logger.info("bawthub-auth secret %s %s", name, "created" if created else "replaced")
    result: dict = {"name": name, "created": created}
    if is_bot_secret(name):
        result["expires_at"] = expires_at.isoformat() if expires_at else None
    return JSONResponse(result, headers=NO_STORE)


@router.delete("/{name:path}")
async def delete_secret(name: str, store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    """Delete a bot secret. Auth secrets can't be deleted through the API."""
    if not is_bot_secret(name):
        raise HTTPException(404, "not_found", headers=NO_STORE)
    if not await run_in_threadpool(store.delete, name):
        raise HTTPException(404, "not_found", headers=NO_STORE)
    logger.info("bawthub-auth secret %s deleted", name)
    return JSONResponse({"name": name, "deleted": True}, headers=NO_STORE)


def secret_info_json(info: BotSecretInfo) -> dict:
    return {
        "name": info.name,
        "created_at": info.created_at.isoformat(),
        "updated_at": info.updated_at.isoformat(),
        "expires_at": info.expires_at.isoformat() if info.expires_at else None,
        "purpose": info.purpose,
        "asked_by": info.asked_by,
        "added_by": info.added_by,
    }


# TASK-2942: names and dates of the bot secrets, for BawtHub's Settings and
# the in-chat form. Values never leave through this route.
list_router = APIRouter(dependencies=[Depends(require_service_token)], tags=["Internal"])


@list_router.get("/v1/internal/bot-secrets")
async def list_bot_secrets(store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    infos = await run_in_threadpool(store.list_bot)
    return JSONResponse({"secrets": [secret_info_json(info) for info in infos]}, headers=NO_STORE)


# Single-segment save/delete for BawtHub's user-bound proxy: OpenAPI publishes
# ``{name:path}`` as ``{name}``, so its route contract can't match ``bot/<name>``.
@list_router.put("/v1/internal/bot-secrets/{short_name}")
async def put_bot_secret(short_name: str, request: Request,
                         user_id: str | None = Query(default=None, min_length=1, max_length=255),
                         store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    """Save one. BawtHub's proxy fills in ``user_id`` with the person it signed in."""
    return await _save(_known(BOT_PREFIX + short_name), request, store, user_id)


@list_router.patch("/v1/internal/bot-secrets/{short_name}")
async def edit_bot_secret(short_name: str, request: Request,
                          store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    """Change only the given fields. Answers with names and dates, never the value."""
    name = BOT_PREFIX + short_name
    if not is_bot_secret(name):
        raise HTTPException(404, "not_found", headers=NO_STORE)
    body = await _read_body(request, SecretEdit)
    changes: dict = {}
    if "value" in body.model_fields_set:
        changes["value"] = body.value
    if "purpose" in body.model_fields_set:
        changes["purpose"] = (body.purpose or "").strip() or None
    if "expires_in_seconds" in body.model_fields_set:
        changes["expires_at"] = _expiry(body.expires_in_seconds)
    info = await run_in_threadpool(store.edit, name, changes)
    if info is None:
        raise HTTPException(404, "not_found", headers=NO_STORE)
    logger.info("bot secret %s edited (%s)", short_name, ", ".join(sorted(changes)) or "nothing")
    return JSONResponse(secret_info_json(info), headers=NO_STORE)


@list_router.delete("/v1/internal/bot-secrets/{short_name}")
async def delete_bot_secret(short_name: str, store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    return await delete_secret(BOT_PREFIX + short_name, store)


@list_router.post("/v1/internal/bot-secrets/{short_name}/reveal")
async def reveal_bot_secret(short_name: str, user_id: str = Query(min_length=1, max_length=255),
                            store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    """One value for the person BawtHub signed in as ``user_id``; each view is recorded."""
    name = BOT_PREFIX + short_name
    if not is_bot_secret(name):
        raise HTTPException(404, "not_found", headers=NO_STORE)
    try:
        value = await run_in_threadpool(store.reveal, name, user_id)
    except SecretUnreadable:
        logger.error("bot secret %s is stored but can't be decrypted", short_name)
        raise HTTPException(503, "secret_unreadable", headers=NO_STORE) from None
    if value is None:
        raise HTTPException(404, "not_found", headers=NO_STORE)
    logger.info("bot secret %s revealed to %s", short_name, user_id)
    return JSONResponse({"name": short_name, "value": value}, headers=NO_STORE)


# TASK-2942: a bot script reads one bot secret by its short name. The bridge
# ``bot_secrets`` gate (always enforced; not the ``vault`` gate) opens it;
# the value goes to the script's stdout, never into a tool result.
def _bot_secrets_gate(request: Request) -> None:
    bridge_gate.check(request, bridge_gate.BOT_SECRETS)


read_router = APIRouter(dependencies=[Depends(_bot_secrets_gate)], tags=["Internal"])


@read_router.get("/v1/bot-secrets/{short_name}")
async def read_bot_secret(short_name: str, store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    name = BOT_PREFIX + short_name
    if not is_bot_secret(name):
        raise HTTPException(404, "not_found", headers=NO_STORE)
    try:
        value = await run_in_threadpool(store.get, name)
    except SecretUnreadable:
        logger.error("bot secret %s is stored but can't be decrypted", short_name)
        raise HTTPException(503, "secret_unreadable", headers=NO_STORE) from None
    if value is None:
        raise HTTPException(404, "not_found", headers=NO_STORE)
    return JSONResponse({"name": short_name, "value": value}, headers=NO_STORE)


@read_router.post("/v1/bot-secrets")
async def share_bot_secret(request: Request, store: BawtHubAuthSecretStore = Depends(get_secret_store)):
    """Store a short-lived copy under a new name for ``secret_show``. Never overwrites."""
    try:
        body = SecretShare.model_validate_json(await request.body())
    except ValidationError as error:
        detail = error.errors(include_url=False, include_input=False, include_context=False)
        raise HTTPException(422, detail, headers=NO_STORE) from None
    expires_at = datetime.now(UTC) + timedelta(seconds=body.expires_in_seconds)
    short_name = await run_in_threadpool(store.share, body.value, expires_at)
    logger.info("bot secret %s stored to show the user", short_name)
    return JSONResponse({"name": short_name, "expires_at": expires_at.isoformat()},
                        status_code=201, headers=NO_STORE)


@read_router.post("/v1/bot-secrets/{short_name}/show")
async def show_bot_secret(short_name: str, request: Request):
    """The ``secret_show`` receipt for a bot script, which must carry its own turn."""
    from llm_bawt.mcp_server.secret_tools import show_receipt

    try:
        open_task_turn_context(request.headers.get(TASK_TURN_CONTEXT_HEADER))
    except TaskTurnContextError:
        raise HTTPException(403, "turn_required", headers=NO_STORE) from None
    try:
        card = SecretCard.model_validate_json(await request.body())
    except ValidationError as error:
        detail = error.errors(include_url=False, include_input=False, include_context=False)
        raise HTTPException(422, detail, headers=NO_STORE) from None
    # An unreadable policy store raises here, so the card is never shown unchecked.
    if not await run_in_threadpool(_card_allowed, {"name": short_name, **card.model_dump()}):
        return JSONResponse({"status": "approval_required", "name": short_name}, headers=NO_STORE)
    receipt = await show_receipt(short_name)
    return JSONResponse(receipt.model_dump(), headers=NO_STORE)
