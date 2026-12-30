"""Several named API keys per provider: add, rename and remove (TASK-4548).

A second key is its own connection with its own access paths, so a bot picks it
like any other endpoint and nothing moves to it by itself. Key names, numbers
and rows live in ``providers.key_accounts``.

``/v1/internal/provider-keys`` makes the change a bot asked for with the
``provider_key`` tool (TASK-4695), through the same functions.
"""

from __future__ import annotations

import logging
import os
from decimal import Decimal
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy import text

from ...providers import key_accounts, key_changes
from ...providers.account_numbers import access_paths, api_key_provider
from ...providers.api_key import ApiKeyAdapter, numbered_key_adapter
from ...providers.base import STATUS_CONNECTED, ConnectionRecord
from ...utils.health_changes import publish
from ...bot_admin_access import record_call
from ..dependencies import get_model_catalog_engine, get_service
from .model_catalog import _clear_quota_fallback, _setting_using
from .providers import (
    _SERVICE,
    _adapter_or_404,
    _background_model_after_connect,
    _reload_catalog_after_endpoint_change,
    disconnect,
    log_for_bot,
    save_api_key,
)

logger = logging.getLogger(__name__)
_CHANGED = "The key changed since this was asked for, so nothing was done. Ask again"

router = APIRouter()
_NO_STORE = {"Cache-Control": "no-store"}


class AddKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    api_key: SecretStr
    credits: Any = None  # [{amount_usd, expires_at}], as PUT /v1/usage/{provider}/balance takes


class RenameKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str


def _refuse(status: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail=detail, headers=_NO_STORE)


async def _body(request: Request, model: type[BaseModel]) -> Any:
    """The parsed body. FastAPI's own error would echo the input, a key included."""
    try:
        return model.model_validate(await request.json())
    except (ValueError, TypeError):
        raise _refuse(400, "Invalid key details") from None


def _catalog_engine():
    engine = get_model_catalog_engine(get_service().config)
    if engine is None:
        raise _refuse(503, "Model catalog database unavailable")
    return engine


def _key_adapter_or_404(provider_id: str) -> ApiKeyAdapter:
    adapter = _adapter_or_404(provider_id)
    if api_key_provider(provider_id) is None:
        raise _refuse(404, f"{provider_id} has no API keys to name")
    return adapter


def _checked_credits(first: ApiKeyAdapter, raw: Any) -> tuple[list[Decimal], list[int | None]] | None:
    """The credits to save with a new key, checked before anything is stored."""
    from ..usage import _connection_adapters
    from .usage import balance_credits, balance_total

    if raw is None:
        return None
    amounts, ends = balance_credits(raw)
    if amounts is None:
        raise _refuse(400, "Enter the credit left with its expiry date")
    balance_total(amounts)
    # A further key may count its balance where the first one's provider reports it.
    if not any(type(a)(2).capabilities()["manual_balance_supported"] for a in _connection_adapters(first.id)):
        raise _refuse(409, "This provider reports its own balance")
    return amounts, ends


def _on_environment_key(conn, first: ApiKeyAdapter, key: str) -> bool:
    """Whether the first account, with nothing stored, runs on another key from the environment.

    A bridge can hold one this app can't see, so a bot already on the account counts too.
    """
    names = getattr(first, "env_vars", ())
    held = next((value for var in names if (value := (os.getenv(var) or "").strip())), None)
    return held != key if held else bool(names) and _in_use(conn, list(access_paths(first.id))) is not None


def _save_credits(conn, provider_id: str, credits: tuple[list[Decimal], list[int | None]] | None) -> None:
    """The new key's balance, replacing whatever its place held for an earlier key."""
    from ..usage import _balance_store, _connection_adapters
    from ..usage.credits import Credit

    store = _balance_store()
    for usage in _connection_adapters(provider_id):
        if credits is None:
            store.clear(usage.provider, connection=conn)
        else:
            amounts, ends = credits
            store.set_anchor(usage.provider, sum(amounts),
                             [Credit(a, e) for a, e in zip(amounts, ends, strict=True)], connection=conn)


def _add(first: ApiKeyAdapter, name: str, key: str,
         credits: tuple[list[Decimal], list[int | None]] | None) -> tuple[ApiKeyAdapter, ConnectionRecord]:
    """Check the key with its provider, then save it, its name, paths and credit together."""
    engine, base, store = _catalog_engine(), first.id, first.store

    def target(conn) -> ApiKeyAdapter:
        held = store.load(base, connection=conn)
        if held is None and _on_environment_key(conn, first, key.strip()):
            pass  # its bots must not move to the new key
        elif held is None or held.status != STATUS_CONNECTED:
            return first  # the provider's own slot is free
        number = key_accounts.next_number(conn, base)
        return numbered_key_adapter(type(first), number)(first.config)

    def named(conn, provider_id: str) -> str:
        return key_accounts.checked_name(name, key_accounts.siblings(conn, base), provider_id)

    with engine.connect() as conn:
        adapter = target(conn)
        named(conn, adapter.id)  # say so before asking the provider
    record, problem = adapter.checked_record(key)
    if record is None:
        raise _refuse(400, problem or "invalid API key")
    with engine.begin() as conn:
        key_accounts.lock_keys(conn, base)
        adapter = target(conn)
        same = key_accounts.key_in_use(store, adapter.id, record.secret["api_key"], conn=conn)
        if same:
            raise _refuse(400, f"This key is already added as {same}.")
        record.provider = adapter.id
        record.meta = {**record.meta, "name": named(conn, adapter.id)}
        if adapter is not first:
            key_accounts.create_paths(conn, adapter.id)
        store.save_in(conn, record)
        _save_credits(conn, adapter.id, credits)
    return adapter, record


@router.post("/v1/providers/{provider_id}/keys", dependencies=_SERVICE)
async def add_key(provider_id: str, request: Request, response: Response, bot_id: str | None = None):
    """Add a named key. It gets its own endpoints; no bot moves to it.

    ``bot_id`` names the bot whose form asked for it, for the record.
    """
    response.headers.update(_NO_STORE)
    body = await _body(request, AddKeyRequest)
    await run_in_threadpool(log_for_bot, request, bot_id)
    return await _add_key(provider_id, body.name, body.api_key.get_secret_value(), body.credits)


async def _add_key(provider_id: str, name: str, key: str, raw_credits: Any = None) -> dict[str, Any]:
    from ..usage import credential_saved

    first = await run_in_threadpool(_key_adapter_or_404, provider_id)
    if api_key_provider(provider_id)[1] != 1:
        raise _refuse(404, f"Add keys to {api_key_provider(provider_id)[0]}")
    credits = await run_in_threadpool(_checked_credits, first, raw_credits)
    try:
        adapter, record = await run_in_threadpool(_add, first, name, key, credits)
    except key_accounts.KeyNameError as error:
        raise _refuse(400, str(error)) from None
    except HTTPException:
        raise
    except Exception as error:  # noqa: BLE001 — storage/upstream errors may contain credentials
        logger.warning("adding a key failed for %s: %s", provider_id, type(error).__name__)
        raise _refuse(502, "The key could not be saved") from None
    await run_in_threadpool(_reload_catalog_after_endpoint_change)
    publish(f"api key added: {adapter.id}")
    await run_in_threadpool(adapter.key_saved, record)
    await credential_saved(adapter.id, key_changed=False)  # its balance was saved with it
    return {
        "provider_id": adapter.id,
        "key": key_accounts.described(adapter.id, record),
        "background_model": await run_in_threadpool(_background_model_after_connect),
    }


def _rename(adapter: ApiKeyAdapter, name: str) -> ConnectionRecord:
    base = api_key_provider(adapter.id)[0]
    with key_accounts.writing(adapter.store, adapter.id) as conn:
        record = adapter.store.load(adapter.id, connection=conn)
        if record is None or key_accounts.is_removed(record):
            raise _refuse(404, "This key isn't connected")
        tidy = key_accounts.checked_name(name, key_accounts.siblings(conn, base), adapter.id)
        record.meta = {**(record.meta or {}), "name": tidy}
        adapter.store.save_in(conn, record)
    return record


@router.patch("/v1/providers/{provider_id}/key", dependencies=_SERVICE)
async def rename_key(provider_id: str, request: Request, response: Response):
    """Rename a key. Its id, endpoints, balance and past cost stay as they are."""
    response.headers.update(_NO_STORE)
    return await _rename_key(provider_id, (await _body(request, RenameKeyRequest)).name)


async def _rename_key(provider_id: str, name: str) -> dict[str, Any]:
    from ..usage import _connection_adapters
    from .usage import _published_report

    adapter = await run_in_threadpool(_key_adapter_or_404, provider_id)
    try:
        record = await run_in_threadpool(_rename, adapter, name)
    except key_accounts.KeyNameError as error:
        raise _refuse(400, str(error)) from None
    for usage in _connection_adapters(provider_id):
        await _published_report(usage.provider)
    return {"provider_id": provider_id, "key": key_accounts.described(provider_id, record)}


def _in_use(conn, paths: list[str]) -> str | None:
    """Everything that still needs these endpoints: bots, and settings that name one."""
    bots = conn.execute(text("""
        SELECT b.slug FROM bot_profiles b JOIN model_endpoints e ON e.id = b.endpoint_id
        JOIN access_paths a ON a.id = e.access_path_id WHERE a.key = ANY(:paths) ORDER BY b.slug
    """), {"paths": paths}).scalars()
    users = [f"bot '{bot}'" for bot in bots]
    for model, path in conn.execute(text("""
        SELECT m.key, a.key FROM model_endpoints e JOIN models m ON m.id = e.model_id
        JOIN access_paths a ON a.id = e.access_path_id WHERE a.key = ANY(:paths)
    """), {"paths": paths}).all():
        if (setting := _setting_using(conn, model, path)) and (user := f"setting '{setting}'") not in users:
            users.append(user)
    return " and ".join(filter(None, [", ".join(users[:-1]), *users[-1:]])) or None


def _drop(adapter: ApiKeyAdapter) -> str | None:
    """Remove a disconnected extra key and its endpoints, or say what still uses it."""
    paths = list(access_paths(adapter.id))
    with _catalog_engine().begin() as conn:
        key_accounts.lock_keys(conn, api_key_provider(adapter.id)[0])
        record = adapter.store.load(adapter.id, connection=conn)
        if record is not None and record.status == STATUS_CONNECTED:
            return "a new connection"
        if user := _in_use(conn, paths):
            return user
        _clear_quota_fallback(conn, conn.execute(text(
            "SELECT e.id FROM model_endpoints e JOIN access_paths a ON a.id = e.access_path_id"
            " WHERE a.key = ANY(:paths)"), {"paths": paths}).scalars())
        key_accounts.delete_paths(conn, adapter.id)
        adapter.store.save_in(conn, key_accounts.removed_record(adapter.id, record))
    return None


async def disconnect_extra_key(adapter: ApiKeyAdapter) -> dict[str, Any]:
    """Disconnect a second or later key and remove it, unless something still uses it.

    A bot pinned to it keeps its endpoint and fails with a clear error rather
    than being moved to another key. Disconnect again once nothing uses it.
    """
    from ..usage import _connection_adapters, clear_balance

    disconnected = await run_in_threadpool(adapter.disconnect)
    used_by = await run_in_threadpool(_drop, adapter)
    if used_by is None:
        await run_in_threadpool(_reload_catalog_after_endpoint_change)
        for usage in _connection_adapters(adapter.id):
            await run_in_threadpool(clear_balance, usage.provider)
    return {"disconnected": disconnected, "removed": used_by is None, "used_by": used_by}


class KeyChange(BaseModel):
    """What a bot asked for, the plan it was allowed on, and whose turn it was."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["add", "replace", "rename", "remove"]
    provider: str = Field(max_length=100)
    key_name: str = Field(default="", max_length=200)
    new_name: str = Field(default="", max_length=200)
    secret: str = Field(default="", max_length=100)
    planned: dict[str, Any]
    bot_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=128)
    turn_id: str = Field(min_length=1, max_length=128)


async def _make_change(planned: dict[str, Any], key: str) -> dict[str, Any]:
    provider_id, key_id = planned["provider_id"], planned["key_id"]
    if planned["action"] == "add" and key_id is None:
        added = (await _add_key(provider_id, planned["key_name"], key))["key"]
        return {"status": "added", "key_name": added["name"], "last4": added["last4"]}
    if planned["action"] in ("add", "replace"):
        await save_api_key(key_id, key)
        return {"status": "added" if planned["action"] == "add" else "replaced",
                "last4": planned["new_key"]["last4"]}
    if planned["action"] == "rename":
        await _rename_key(key_id, planned["new_name"])
        return {"status": "renamed", "key_name": planned["new_name"], "last4": planned["now"]["last4"]}
    result = await disconnect(key_id)
    if result.get("used_by"):
        return {"status": "disconnected", "last4": planned["now"]["last4"],
                "note": f"Its name stays until nothing uses it. Still on it: {result['used_by']}"}
    return {"status": "removed", "last4": planned["now"]["last4"]}


@router.post("/v1/internal/provider-keys", dependencies=_SERVICE)
async def change_key(request: Request, response: Response):
    """Make one change planned by the ``provider_key`` tool, if it still means the same key."""
    response.headers.update(_NO_STORE)
    body = await _body(request, KeyChange)
    config, engine = get_service().config, _catalog_engine()

    def check() -> str:
        again = key_changes.plan(config, engine, action=body.action, provider=body.provider,
                                 key_name=body.key_name, new_name=body.new_name, secret=body.secret)
        key, version = (key_changes.stored_key(engine, body.secret) if "new_key" in again else ("", None))
        if again != body.planned or again.get("new_key") != version:
            raise _refuse(409, _CHANGED)
        return key

    try:
        key = await run_in_threadpool(check)
    except key_changes.KeyChangeError as error:
        raise _refuse(400, str(error)) from None
    planned = body.planned
    await run_in_threadpool(
        record_call, bot_id=body.bot_id, user_id=body.user_id, turn_id=body.turn_id,
        method={"rename": "PATCH", "remove": "DELETE"}.get(body.action, "POST"),
        path=f"/v1/providers/{planned['key_id'] or planned['provider_id']}/key")
    try:
        # The check above can be seconds old by the time the key is written.
        with key_accounts.only_if(planned["key_id"], lambda record: key_changes.is_planned(planned, record)):
            done = await _make_change(planned, key)
    except key_accounts.KeyChanged:
        raise _refuse(409, _CHANGED) from None
    except HTTPException as error:
        detail = str(error.detail)
        # A provider's own words could repeat what it was sent.
        raise _refuse(error.status_code, "The provider refused this key"
                      if key.strip() and key.strip() in detail else detail) from None
    logger.info("api key %s: %s for bot %s, user %s", done["status"], planned["provider_id"], body.bot_id, body.user_id)
    return {"provider": planned["provider"], "key_name": planned["key_name"], **done}


__all__ = ["disconnect_extra_key", "router"]
