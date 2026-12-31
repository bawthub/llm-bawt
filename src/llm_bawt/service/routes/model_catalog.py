"""Normalized model/access-path/endpoint CRUD and cascade routes."""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError, field_validator
from sqlalchemy import text

from agent_bridge.openrouter_routing import (
    MAX_PROVIDER_NAME_CHARS,
    MAX_PROVIDER_NAMES,
    OPENROUTER_PROVIDER_KEYS,
    normalize_openrouter_provider,
)
from agent_bridge.transport_policy import (
    VALID_RESPONSES_TRANSPORTS,
    normalize_responses_transport,
)

from ...model_catalog import AccessPath, ProtocolCompatibility
from ..dependencies import get_model_catalog_engine, get_service
from ..ollama import routes as ollama_routes
from ..calls.narration import can_narrate
from ..http_errors import internal_error
from ..model_catalog_reload import reload_model_catalog
from ...providers.key_accounts import copy_endpoint_to_keys
from ...providers.registry import access_path_billing_mode, access_path_connections, route_eligibility
from ...shared.reasoning_effort import agent_efforts, chat_efforts
from .service_auth import require_service_token
from ..backend_harness import harness_for_agent_backend

router = APIRouter(prefix="/v1/models/catalog", tags=["Models"])
# BawtHub-server only (TASK-2370): the bridges and the LAN never hold this bearer.
_SERVICE = [Depends(require_service_token)]


class ModelWrite(BaseModel):
    vendor: str
    display_name: str
    description: str | None = None
    # TASK-616: required + positive. The catalog is the source of truth for
    # per-model context windows; a windowless model silently falls back to the
    # global default (model_context_window_default), which over-budgets small
    # local models and under-budgets large cloud ones. Reject at write time so
    # the global default stays a deliberate fallback, not a substitute for
    # incomplete catalog data. Enforced in the DB by models_context_window
    # (NOT NULL + CHECK > 0) in migration 0028.
    default_context_window: int = Field(gt=0)
    default_tool_support: str | None = None
    # Claude Code auto-compact window. None = global agent_compact_threshold.
    # Bounds mirror the CLI's accepted CLAUDE_CODE_AUTO_COMPACT_WINDOW range.
    compact_threshold: int | None = Field(default=None, ge=100_000, le=1_000_000)
    # Long-context pricing tier boundary (input tokens). None = the default
    # (DEFAULT_PRICING_THRESHOLD); 0 = no warning for this model.
    pricing_threshold: int | None = Field(default=None, ge=0)


class AccessPathWrite(BaseModel):
    vendor: str
    protocol: Literal["chat-completions", "responses", "anthropic-messages"]
    base_url: str | None = None
    auth_mechanism: str
    engine_kind: str | None = None
    system_prompt_overrides: dict[str, str] = Field(default_factory=dict)

    @field_validator("system_prompt_overrides")
    @classmethod
    def normalize_system_prompt_overrides(
        cls, value: dict[str, str]
    ) -> dict[str, str]:
        unknown = sorted(set(value) - set(ProtocolCompatibility.HARNESS_PROTOCOLS))
        if unknown:
            raise ValueError(f"Unknown harness key(s): {', '.join(unknown)}")
        return {
            harness: body.strip()
            for harness, body in value.items()
            if body.strip()
        }


class EndpointWrite(BaseModel):
    endpoint_id: int | None = Field(
        default=None,
        description="Compare-and-set guard when updating an existing endpoint.",
    )
    upstream_model_id: str | None = None
    serving_config: dict[str, Any] = Field(default_factory=dict)
    context_window_override: int | None = Field(default=None, gt=0)
    tool_support_override: str | None = None
    pricing: dict[str, Any] | None = None

    @field_validator("serving_config")
    @classmethod
    def normalize_serving_config(cls, value: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(value)
        effort = normalized.get("reasoning_effort")
        if effort is not None:
            if not isinstance(effort, str) or effort.strip().lower() not in {
                "low", "medium", "high", "xhigh", "max",
            }:
                raise ValueError(
                    "serving_config.reasoning_effort must be one of: "
                    "low, medium, high, xhigh, max"
                )
            normalized["reasoning_effort"] = effort.strip().lower()

        transport = normalized.get("responses_transport")
        if transport is not None:
            canonical_transport = normalize_responses_transport(transport)
            if canonical_transport is None:
                choices = ", ".join(sorted(VALID_RESPONSES_TRANSPORTS))
                raise ValueError(
                    "serving_config.responses_transport must be one of: "
                    f"{choices}"
                )
            normalized["responses_transport"] = canonical_transport

        # TASK-1915: OpenRouter provider-routing preference (order/only/
        # ignore/allow_fallbacks). Stored canonical; unknown keys dropped.
        routing = normalized.get("openrouter_provider")
        if routing is not None:
            canonical_routing = normalize_openrouter_provider(routing)
            if canonical_routing is None:
                raise ValueError(
                    "serving_config.openrouter_provider must be an object with "
                    f"at least one of: {', '.join(OPENROUTER_PROVIDER_KEYS)}; "
                    "order/only/ignore are lists of at most "
                    f"{MAX_PROVIDER_NAMES} provider names (1-"
                    f"{MAX_PROVIDER_NAME_CHARS} chars of letters, digits, "
                    "space, '.', '-', '_', '/') and allow_fallbacks is a boolean"
                )
            normalized["openrouter_provider"] = canonical_routing

        # TASK-1966: per-tool strict function schemas on the Responses path.
        strict_tools = normalized.get("responses_strict_tools")
        if strict_tools is not None and not isinstance(strict_tools, bool):
            raise ValueError("serving_config.responses_strict_tools must be a boolean")
        # TASK-1976: apply_patch in place of Edit/Write on the Responses path.
        apply_patch = normalized.get("responses_apply_patch")
        if apply_patch is not None and not (
            isinstance(apply_patch, bool) or apply_patch in ("freeform", "function")
        ):
            raise ValueError(
                "serving_config.responses_apply_patch must be a boolean, "
                "\"freeform\" or \"function\""
            )
        return normalized


def _engine():
    engine = get_model_catalog_engine(get_service().config)
    if engine is None:
        raise HTTPException(status_code=503, detail="Model catalog database unavailable")
    return engine


def _refresh_catalog() -> None:
    reload_model_catalog()


def _dict_rows(result) -> list[dict[str, Any]]:
    return [dict(row) for row in result.mappings().all()]


def _normalized_harness(harness: str | None) -> str | None:
    normalized = ProtocolCompatibility.normalize_harness(harness)
    if normalized and normalized not in ProtocolCompatibility.HARNESS_PROTOCOLS:
        raise HTTPException(status_code=400, detail=f"Unknown harness '{harness}'")
    return normalized


#: Agent backends whose harness is derived from the access path it runs on.
_DERIVED_HARNESS_BACKENDS = frozenset({"claude-code", "codex"})


def _normalized_agent_backend(agent_backend: str | None) -> str | None:
    value = (agent_backend or "").strip().lower() or None
    if value is not None and value not in _DERIVED_HARNESS_BACKENDS:
        choices = ", ".join(sorted(_DERIVED_HARNESS_BACKENDS))
        raise HTTPException(status_code=400, detail=f"Unknown agent_backend '{agent_backend}'. Use {choices}.")
    return value


def _path_filter(harness: str | None, agent_backend: str | None):
    """Predicate over AccessPath for the list routes' ``harness`` / ``agent_backend`` filters."""
    normalized = _normalized_harness(harness)
    backend = _normalized_agent_backend(agent_backend)
    if normalized and backend:
        raise HTTPException(status_code=400, detail="Filter by harness or agent_backend, not both")
    if normalized:
        return lambda path: ProtocolCompatibility.is_compatible(normalized, path)
    if backend:
        return lambda path: harness_for_agent_backend(backend, path) is not None
    return None


def _check_endpoint_cas(existing_id: int | None, expected_id: int | None) -> None:
    if expected_id is None:
        return
    if existing_id is None:
        raise HTTPException(status_code=409, detail="Expected endpoint no longer exists")
    if existing_id != expected_id:
        raise HTTPException(
            status_code=409,
            detail=f"Endpoint changed: expected {expected_id}, found {existing_id}",
        )


def _setting_using(conn, model_key: str, access_path_key: str | None = None) -> str | None:
    """A model-picker runtime setting that names this model (or this endpoint of it).

    TASK-3470: deleting the model ``maintenance_model`` pointed at left every
    background job without a model. A setting names a model as ``key`` or
    ``key@access_path``; with ``access_path_key`` only that endpoint (or the
    bare key, when it is the model's last endpoint) counts.
    """
    from ...setting_definitions import SETTING_DEFINITIONS

    keys = [k for k, d in SETTING_DEFINITIONS.items() if getattr(d, "ui_widget", None) == "model"]
    if not keys:
        return None
    rows = conn.execute(
        text("SELECT scope_type, scope_id, key, value_json FROM runtime_settings"
             " WHERE key = ANY(:keys)"),
        {"keys": keys},
    ).all()
    bare_counts = True
    if access_path_key is not None:
        bare_counts = conn.execute(text("""
            SELECT COUNT(*) FROM model_endpoints e JOIN models m ON m.id = e.model_id
            WHERE m.key = :key
        """), {"key": model_key}).scalar() <= 1
    for scope_type, scope_id, key, value_json in rows:
        try:
            value = json.loads(value_json)
        except (TypeError, ValueError):
            continue
        if not isinstance(value, str):
            continue
        name, _, path = value.strip().partition("@")
        if name != model_key:
            continue
        if access_path_key is None or path == access_path_key or (not path and bare_counts):
            return key if scope_type == "global" else f"{key} ({scope_type} {scope_id})"
    return None


def _refuse_if_setting_uses(conn, model_key: str, access_path_key: str | None = None) -> None:
    setting = _setting_using(conn, model_key, access_path_key)
    if setting:
        what = "Endpoint" if access_path_key is not None else "Model"
        raise HTTPException(
            status_code=409,
            detail=f"{what} is used by setting '{setting}'; pick another model there first",
        )


def _clear_quota_fallback(conn, endpoint_ids) -> None:
    """Unset the quota fallback of bots using a deleted route.

    The column has no foreign key, and a fallback that no longer exists blocks
    the bot's next profile save (TASK-2836).
    """
    conn.execute(
        text("UPDATE bot_profiles SET secondary_endpoint_id = NULL"
             " WHERE secondary_endpoint_id = ANY(:ids)"),
        {"ids": list(endpoint_ids)},
    )


def _delete_catalog_model(conn, model_key: str):
    """Delete one normalized model and cascade its unassigned endpoints."""
    _clear_quota_fallback(conn, conn.execute(text(
        "SELECT e.id FROM model_endpoints e JOIN models m ON m.id = e.model_id WHERE m.key = :key"),
        {"key": model_key}).scalars())
    return conn.execute(
        text("DELETE FROM models WHERE key = :key RETURNING id"),
        {"key": model_key},
    ).first()


@router.get("/harnesses")
async def list_harnesses():
    """List harnesses and the protocol rule used by the cascade UI.

    TASK-2692: a bridged harness nothing on this install runs is reported with
    ``bot_runtime: false`` and ``available: false``, so bot settings don't offer it.
    """
    from agent_bridge.consumer_liveness import BACKEND_GROUPS, backend_runnable

    redis_url = getattr(get_service().config, "REDIS_URL", None)
    harnesses = []
    for key, protocol in ProtocolCompatibility.HARNESS_PROTOCOLS.items():
        available = True
        if key in BACKEND_GROUPS:
            available = await backend_runnable(redis_url, key)
        harnesses.append({
            "key": key,
            "protocol": protocol,
            "proxies": key == "claude-proxy",
            "bot_runtime": available and key not in ProtocolCompatibility.NON_BOT_RUNTIME_HARNESSES,
            "available": available,
        })
    return {"harnesses": harnesses}


@router.get("/models")
def list_catalog_models(access_path: str | None = None):
    sql = """
        SELECT DISTINCT m.*
        FROM models m
        LEFT JOIN model_endpoints e ON e.model_id = m.id
        LEFT JOIN access_paths a ON a.id = e.access_path_id
        WHERE (:access_path IS NULL OR a.key = :access_path)
        ORDER BY m.key
    """
    with _engine().connect() as conn:
        return {"models": _dict_rows(conn.execute(text(sql), {"access_path": access_path}))}


@router.put("/models/{model_key}", dependencies=_SERVICE)
def put_catalog_model(model_key: str, request: ModelWrite):
    sql = """
        INSERT INTO models
            (key, vendor, display_name, description, default_context_window,
             default_tool_support, compact_threshold, pricing_threshold,
             created_at, updated_at)
        VALUES
            (:key, :vendor, :display_name, :description, :default_context_window,
             :default_tool_support, :compact_threshold, :pricing_threshold,
             NOW(), NOW())
        ON CONFLICT (key) DO UPDATE SET
            vendor = EXCLUDED.vendor,
            display_name = EXCLUDED.display_name,
            description = EXCLUDED.description,
            default_context_window = EXCLUDED.default_context_window,
            default_tool_support = EXCLUDED.default_tool_support,
            -- Only overwrite when the caller sent the field, so older PUT
            -- callers that don't know it can't silently clear it.
            compact_threshold = CASE WHEN :compact_threshold_sent
                THEN EXCLUDED.compact_threshold ELSE models.compact_threshold END,
            pricing_threshold = CASE WHEN :pricing_threshold_sent
                THEN EXCLUDED.pricing_threshold ELSE models.pricing_threshold END,
            updated_at = NOW()
        RETURNING *
    """
    with _engine().begin() as conn:
        params = {
            "key": model_key,
            **request.model_dump(),
            "compact_threshold_sent": "compact_threshold" in request.model_fields_set,
            "pricing_threshold_sent": "pricing_threshold" in request.model_fields_set,
        }
        row = dict(conn.execute(text(sql), params).mappings().one())
    _refresh_catalog()
    return row


@router.delete("/models/{model_key}", dependencies=_SERVICE)
def delete_catalog_model(model_key: str):
    try:
        with _engine().begin() as conn:
            bot = conn.execute(text("""
                SELECT b.slug FROM bot_profiles b
                JOIN model_endpoints e ON e.id = b.endpoint_id
                JOIN models m ON m.id = e.model_id
                WHERE m.key = :key LIMIT 1
            """), {"key": model_key}).scalar()
            if bot:
                raise HTTPException(status_code=409, detail=f"Model is used by bot '{bot}'")
            _refuse_if_setting_uses(conn, model_key)
            row = _delete_catalog_model(conn, model_key)
    except HTTPException:
        raise
    except Exception as exc:
        raise internal_error(
            exc, f"Catalog model delete failed for {model_key}",
            status_code=409, public="Model is still in use",
        ) from exc
    if not row:
        raise HTTPException(status_code=404, detail="Model not found")
    _refresh_catalog()
    return {"ok": True, "key": model_key}


@router.get("/access-paths")
def list_access_paths(
    harness: str | None = Query(default=None),
    agent_backend: str | None = Query(default=None),
):
    """Access paths, optionally filtered, each with its provider ``connection``.

    ``connection`` is ``None`` when no provider connection authorizes the path;
    otherwise ``{provider_id, label, state, detail, connected}``.
    """
    keep = _path_filter(harness, agent_backend)
    with _engine().connect() as conn:
        rows = _dict_rows(conn.execute(text("SELECT * FROM access_paths ORDER BY key")))
    if keep:
        rows = [
            row
            for row in rows
            if keep(
                AccessPath(
                    row["id"], row["key"], row["vendor"], row["protocol"],
                    row["base_url"], row["auth_mechanism"], row["engine_kind"],
                ),
            )
        ]
    connections = access_path_connections(get_service().config, [row["key"] for row in rows])
    for row in rows:
        row["billing_mode"] = access_path_billing_mode(row["key"])
        row["connection"] = connections[row["key"]]
        row["eligibility"] = route_eligibility(row["key"], row["auth_mechanism"], row["connection"])
    return {"access_paths": rows}


@router.put("/access-paths/{access_key}", dependencies=_SERVICE)
def put_access_path(access_key: str, request: AccessPathWrite):
    sql = """
        INSERT INTO access_paths
            (key, vendor, protocol, base_url, auth_mechanism, engine_kind,
             system_prompt_overrides, created_at, updated_at)
        VALUES
            (:key, :vendor, :protocol, :base_url, :auth_mechanism, :engine_kind,
             CAST(:system_prompt_overrides AS jsonb), NOW(), NOW())
        ON CONFLICT (key) DO UPDATE SET
            vendor = EXCLUDED.vendor,
            protocol = EXCLUDED.protocol,
            base_url = EXCLUDED.base_url,
            auth_mechanism = EXCLUDED.auth_mechanism,
            engine_kind = EXCLUDED.engine_kind,
            system_prompt_overrides = EXCLUDED.system_prompt_overrides,
            updated_at = NOW()
        RETURNING *
    """
    try:
        with _engine().begin() as conn:
            params = {"key": access_key, **request.model_dump()}
            params["system_prompt_overrides"] = json.dumps(
                request.system_prompt_overrides
            )
            row = dict(conn.execute(text(sql), params).mappings().one())
            if access_key in ollama_routes.PAIR:
                ollama_routes.share_server(conn, request.base_url)
                row = dict(conn.execute(
                    text("SELECT * FROM access_paths WHERE key = :key"), {"key": access_key},
                ).mappings().one())
    except Exception as exc:
        raise internal_error(
            exc, f"Access path update failed for {access_key}",
            status_code=409, public="Access path update rejected",
        ) from exc
    _refresh_catalog()
    return row


@router.delete("/access-paths/{access_key}", dependencies=_SERVICE)
def delete_access_path(access_key: str):
    try:
        with _engine().begin() as conn:
            row = conn.execute(
                text("DELETE FROM access_paths WHERE key = :key RETURNING id"),
                {"key": access_key},
            ).first()
    except Exception as exc:
        raise internal_error(
            exc, f"Access path delete failed for {access_key}",
            status_code=409, public="Access path is still in use",
        ) from exc
    if not row:
        raise HTTPException(status_code=404, detail="Access path not found")
    _refresh_catalog()
    return {"ok": True, "key": access_key}


@router.get("/endpoints")
def list_endpoints(
    harness: str | None = None,
    access_path: str | None = None,
    model: str | None = None,
    agent_backend: str | None = None,
    job: Literal["narrator"] | None = None,
):
    """``job``: only what can do that background job."""
    keep = _path_filter(harness, agent_backend)
    sql = """
        SELECT e.*, m.key AS model_key, m.vendor AS model_vendor,
               m.display_name, m.description,
               m.default_context_window, m.default_tool_support,
               m.compact_threshold, m.pricing_threshold,
               a.key AS access_path_key, a.vendor AS access_vendor,
               a.protocol, a.base_url, a.auth_mechanism, a.engine_kind
        FROM model_endpoints e
        JOIN models m ON m.id = e.model_id
        JOIN access_paths a ON a.id = e.access_path_id
        WHERE (:access_path IS NULL OR a.key = :access_path)
          AND (:model IS NULL OR m.key = :model)
        ORDER BY m.key, a.key
    """
    with _engine().connect() as conn:
        rows = _dict_rows(conn.execute(text(sql), {"access_path": access_path, "model": model}))
    if keep:
        rows = [row for row in rows if keep(_endpoint_row_path(row))]
    if job == "narrator":
        rows = [row for row in rows if can_narrate(row)]
    backend = _normalized_agent_backend(agent_backend)
    connections = access_path_connections(
        get_service().config, sorted({row["access_path_key"] for row in rows}),
    )
    for row in rows:
        # TASK-1302 A3: the picker's eligibility authority. ``harness`` is what a
        # bot on ``agent_backend`` would save with on this endpoint (B′), so the
        # client never derives it.
        row["connection"] = connections[row["access_path_key"]]
        row["eligibility"] = route_eligibility(
            row["access_path_key"], row["auth_mechanism"], row["connection"],
        )
        if backend:
            row["harness"] = harness_for_agent_backend(backend, _endpoint_row_path(row))
        # TASK-4345: the levels an effort menu offers, for the runtime asked about.
        if backend or harness:
            chat = not backend and _normalized_harness(harness) == "chat"
            row["reasoning_efforts"] = list(chat_efforts(row) if chat else agent_efforts(row))
    return {"endpoints": rows}


def _endpoint_row_path(row: dict[str, Any]) -> AccessPath:
    return AccessPath(
        row["access_path_id"], row["access_path_key"], row["access_vendor"],
        row["protocol"], row["base_url"], row["auth_mechanism"],
        row["engine_kind"],
    )


@router.put("/endpoints/{model_key}/{access_key}", dependencies=_SERVICE)
def put_endpoint(model_key: str, access_key: str, request: EndpointWrite):
    """Upsert exactly one (model, access-path) endpoint with CAS protection."""
    with _engine().begin() as conn:
        ids = conn.execute(
            text("""
                SELECT m.id AS model_id, a.id AS access_path_id
                FROM models m CROSS JOIN access_paths a
                WHERE m.key = :model_key AND a.key = :access_key
            """),
            {"model_key": model_key, "access_key": access_key},
        ).mappings().first()
        if not ids:
            raise HTTPException(status_code=404, detail="Model or access path not found")
        paired = access_key in ollama_routes.PAIR
        if paired:
            ollama_routes.lock_pair(conn, ids["model_id"])
        existing = conn.execute(
            text("""
                SELECT * FROM model_endpoints
                WHERE model_id = :model_id AND access_path_id = :access_path_id
                FOR UPDATE
            """),
            ids,
        ).mappings().first()
        _check_endpoint_cas(existing["id"] if existing else None, request.endpoint_id)
        params = {
            **ids,
            "upstream_model_id": request.upstream_model_id,
            "serving_config": json.dumps(ollama_routes.note_chosen_window(
                access_key, request.serving_config, request.context_window_override,
                existing["context_window_override"] if existing else None)),
            "context_window_override": request.context_window_override,
            "tool_support_override": request.tool_support_override,
            "pricing": json.dumps(request.pricing) if request.pricing is not None else None,
        }
        row = conn.execute(text("""
            INSERT INTO model_endpoints
                (model_id, access_path_id, upstream_model_id, serving_config,
                 context_window_override, tool_support_override, pricing,
                 created_at, updated_at)
            VALUES
                (:model_id, :access_path_id, :upstream_model_id,
                 CAST(:serving_config AS jsonb), :context_window_override,
                 :tool_support_override, CAST(:pricing AS jsonb), NOW(), NOW())
            ON CONFLICT (model_id, access_path_id) DO UPDATE SET
                upstream_model_id = EXCLUDED.upstream_model_id,
                serving_config = EXCLUDED.serving_config,
                context_window_override = EXCLUDED.context_window_override,
                tool_support_override = EXCLUDED.tool_support_override,
                pricing = EXCLUDED.pricing,
                updated_at = NOW()
            RETURNING *
        """), params).mappings().one()
        if paired:
            # One Ollama server serves chat and agent bots alike (TASK-3734).
            if existing is not None:
                ollama_routes.copy_edit_to_twin(conn, existing, row)
            ollama_routes.add_twin(conn, ids["model_id"])
        if existing is None:
            copy_endpoint_to_keys(conn, ids["model_id"], access_key)
    _refresh_catalog()
    return dict(row)


class EndpointPatch(BaseModel):
    """TASK-2022: partial endpoint update. Only supplied fields change.

    ``serving_config`` merges key by key; a key set to ``null`` is removed.
    Other supplied fields (including explicit ``null``) replace the stored value.
    """

    endpoint_id: int | None = Field(
        default=None,
        description="Compare-and-set guard; the endpoint must still have this id.",
    )
    upstream_model_id: str | None = None
    serving_config: dict[str, Any] | None = None
    context_window_override: int | None = Field(default=None, gt=0)
    tool_support_override: str | None = None
    pricing: dict[str, Any] | None = None


_PATCHABLE_ENDPOINT_FIELDS = (
    "upstream_model_id", "context_window_override", "tool_support_override", "pricing",
)


def _merge_endpoint_patch(existing: dict[str, Any], patch: EndpointPatch) -> EndpointWrite:
    """Overlay *patch* on the stored row and re-validate through EndpointWrite."""
    supplied = patch.model_fields_set
    merged: dict[str, Any] = {
        field: (getattr(patch, field) if field in supplied else existing.get(field))
        for field in _PATCHABLE_ENDPOINT_FIELDS
    }
    serving = dict(existing.get("serving_config") or {})
    if "serving_config" in supplied and patch.serving_config is not None:
        for key, value in patch.serving_config.items():
            if value is None:
                serving.pop(key, None)
            else:
                serving[key] = value
    merged["serving_config"] = serving
    try:
        return EndpointWrite(endpoint_id=existing["id"], **merged)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False)) from exc


@router.patch("/endpoints/{model_key}/{access_key}", dependencies=_SERVICE)
def patch_endpoint(model_key: str, access_key: str, request: EndpointPatch):
    """Partially update one existing endpoint; unsupplied fields are kept."""
    with _engine().begin() as conn:
        if access_key in ollama_routes.PAIR:
            model_id = conn.execute(
                text("SELECT id FROM models WHERE key = :key"), {"key": model_key},
            ).scalar()
            if model_id is not None:
                ollama_routes.lock_pair(conn, model_id)
        existing = conn.execute(
            text("""
                SELECT e.* FROM model_endpoints e
                JOIN models m ON m.id = e.model_id
                JOIN access_paths a ON a.id = e.access_path_id
                WHERE m.key = :model_key AND a.key = :access_key
                FOR UPDATE OF e
            """),
            {"model_key": model_key, "access_key": access_key},
        ).mappings().first()
        if not existing:
            raise HTTPException(status_code=404, detail="Endpoint not found")
        _check_endpoint_cas(existing["id"], request.endpoint_id)
        merged = _merge_endpoint_patch(dict(existing), request)
        row = conn.execute(text("""
            UPDATE model_endpoints SET
                upstream_model_id = :upstream_model_id,
                serving_config = CAST(:serving_config AS jsonb),
                context_window_override = :context_window_override,
                tool_support_override = :tool_support_override,
                pricing = CAST(:pricing AS jsonb),
                updated_at = NOW()
            WHERE id = :id
            RETURNING *
        """), {
            "id": existing["id"],
            "upstream_model_id": merged.upstream_model_id,
            "serving_config": json.dumps(ollama_routes.note_chosen_window(
                access_key, merged.serving_config, merged.context_window_override,
                existing["context_window_override"])),
            "context_window_override": merged.context_window_override,
            "tool_support_override": merged.tool_support_override,
            "pricing": json.dumps(merged.pricing) if merged.pricing is not None else None,
        }).mappings().one()
        if access_key in ollama_routes.PAIR:
            ollama_routes.copy_edit_to_twin(conn, existing, row)
    _refresh_catalog()
    return dict(row)


@router.delete("/endpoints/{endpoint_id}", dependencies=_SERVICE)
def delete_endpoint(endpoint_id: int):
    """Delete one route; an Ollama model's other route goes with it (TASK-3734)."""
    with _engine().begin() as conn:
        twin = ollama_routes.twin_of(conn, endpoint_id)
        ids = [endpoint_id, *([twin[0]] if twin else [])]
        bot = conn.execute(
            text("SELECT slug FROM bot_profiles WHERE endpoint_id = ANY(:ids) LIMIT 1"),
            {"ids": ids},
        ).scalar()
        if bot:
            raise HTTPException(status_code=409, detail=f"Endpoint is used by bot '{bot}'")
        endpoint = conn.execute(text("""
            SELECT m.key AS model_key, a.key AS access_key,
                   (SELECT COUNT(*) FROM model_endpoints o WHERE o.model_id = m.id) AS routes
              FROM model_endpoints e
              JOIN models m ON m.id = e.model_id JOIN access_paths a ON a.id = e.access_path_id
             WHERE e.id = :id
        """), {"id": endpoint_id}).first()
        if endpoint is not None and twin and endpoint.routes == len(ids):
            _refuse_if_setting_uses(conn, endpoint.model_key)
        elif endpoint is not None:
            for access_key in [endpoint.access_key, *([twin[1]] if twin else [])]:
                _refuse_if_setting_uses(conn, endpoint.model_key, access_key)
        _clear_quota_fallback(conn, ids)
        row = conn.execute(
            text("DELETE FROM model_endpoints WHERE id = ANY(:ids) RETURNING id"),
            {"ids": ids},
        ).first()
    if not row:
        raise HTTPException(status_code=404, detail="Endpoint not found")
    _refresh_catalog()
    return {"ok": True, "id": endpoint_id}
