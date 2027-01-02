"""Prompt template management routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from ...prompts.definitions import DEFAULT_PROMPT_DEFINITIONS
from ...prompts.registry import (
    COMPACT_SUMMARY_KEY,
    PromptChanged,
    PromptResolver,
    PromptTemplate,
    extract_placeholders,
)
from ...prompts.template_text import render_template
from ...utils.read_once import reads_once
from ..dependencies import get_service
from .instruction_guard import WRITES_INSTRUCTIONS
from .service_auth import LimitedTo, refuse_non_admin
from ..schemas import (
    PersonaCreateRequest,
    PersonaResponse,
    PersonaUpdateRequest,
    PromptTemplateIndexResponse,
    PromptTemplateListResponse,
    PromptTemplateResponse,
    PromptTemplateSeedResponse,
    PromptTemplateSummary,
    PromptTemplateUpsertRequest,
    PromptTemplateValidateRequest,
    PromptTemplateValidateResponse,
    PromptTemplateVersionResponse,
    PromptTemplateVersionsResponse,
)

router = APIRouter()
_ADMIN = [Depends(refuse_non_admin)]
#: Shared prompts a person's own screens fill in: Refine and planning a project.
PERSON_PROMPTS = frozenset({
    "agents.project_plan",
    "refine.default_instruction",
    "refine.system_guard",
    "refine.user_frame",
})


def _deprecation(key: str) -> dict[str, Any]:
    """Deprecation fields for one key, from its built-in definition."""
    definition = DEFAULT_PROMPT_DEFINITIONS.get(key)
    if definition is None or not definition.deprecated:
        return {}
    return {"deprecated": True, "replaced_by": definition.replaced_by}


def _refuse_deprecated_write(key: str) -> None:
    """Stop edits and resets of a retired prompt; point at its replacement."""
    definition = DEFAULT_PROMPT_DEFINITIONS.get(key)
    if definition is not None and definition.deprecated:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "prompt_deprecated",
                "message": (
                    f"Prompt '{key}' is retired and no longer used. "
                    f"Edit '{definition.replaced_by}' instead."
                ),
                "replaced_by": definition.replaced_by,
            },
        )


def _row_to_response(row: PromptTemplate) -> PromptTemplateResponse:
    from ...prompts.registry import _parse_json_dict, _parse_json_list
    from ...prompts.sync import prompt_provenance

    return PromptTemplateResponse(
        **_deprecation(row.key),
        **prompt_provenance(row, DEFAULT_PROMPT_DEFINITIONS.get(row.key)),
        key=row.key,
        title=row.title or row.key,
        category=row.category or "custom",
        format=row.format or "plain_text",
        body=row.body,
        scope_type=row.scope_type,
        scope_id=row.scope_id,
        source="db_override",
        required_vars=_parse_json_list(row.required_vars_json),
        placeholders=extract_placeholders(row.body),
        metadata=_parse_json_dict(row.metadata_json),
        updated_at=row.updated_at,
        updated_by=row.updated_by,
    )


def _resolved_to_response(resolved) -> PromptTemplateResponse:
    return PromptTemplateResponse(
        **_deprecation(resolved.key),
        key=resolved.key,
        title=resolved.title,
        category=resolved.category,
        format=resolved.format,
        body=resolved.body,
        scope_type=resolved.scope_type,
        scope_id=resolved.scope_id,
        source=resolved.source,
        provenance=getattr(resolved, "provenance", None),
        default_version=getattr(resolved, "default_version", None),
        effective_version=getattr(resolved, "effective_version", None),
        default_outdated=getattr(resolved, "default_outdated", False),
        required_vars=list(resolved.required_vars),
        placeholders=extract_placeholders(resolved.body),
        metadata=dict(resolved.metadata),
        updated_at=resolved.updated_at,
        updated_by=resolved.updated_by,
    )


def _response_to_summary(item: PromptTemplateResponse) -> PromptTemplateSummary:
    """Strip body/placeholders/metadata/required_vars off a full response."""
    return PromptTemplateSummary(
        key=item.key,
        title=item.title,
        category=item.category,
        format=item.format,
        scope_type=item.scope_type,
        scope_id=item.scope_id,
        source=item.source,
        provenance=item.provenance,
        default_version=item.default_version,
        effective_version=item.effective_version,
        default_outdated=item.default_outdated,
        body_length=len(item.body or ""),
        updated_at=item.updated_at,
        updated_by=item.updated_by,
        deprecated=item.deprecated,
        replaced_by=item.replaced_by,
    )


@reads_once()
def _collect_prompts(
    *,
    category: str | None,
    scope_type: str,
    scope_id: str | None,
    include_defaults: bool,
) -> tuple[list[PromptTemplateResponse], dict[str, Any]]:
    """Shared resolution path for the list + index endpoints.

    Returns (prompts, filters_echo) so callers can wrap the list in either the
    full-body response model or the summary-only index model with identical
    semantics. Pulled out so /v1/prompts and /v1/prompts/index can never drift.
    """
    service = get_service()
    resolver = PromptResolver(service.config)

    prompts: list[PromptTemplateResponse] = []
    seen_keys: set[tuple[str, str, str]] = set()
    normalized_scope_type = scope_type.strip().lower() if scope_type else "global"
    normalized_scope_id = scope_id

    if include_defaults:
        for key, definition in sorted(resolver.definitions().items()):
            if category and definition.category != category.strip().lower():
                continue
            resolved = resolver.resolve(key, normalized_scope_type, normalized_scope_id)
            if resolved is None:
                continue
            item = _resolved_to_response(resolved)
            prompts.append(item)
            seen_keys.add((item.key, item.scope_type, item.scope_id))

    rows: list[PromptTemplate] = []
    if include_defaults:
        rows.extend(
            resolver.store.list_rows(
                category=category,
                scope_type="global",
                scope_id="*",
            )
        )
        if normalized_scope_type == "bot":
            rows.extend(
                resolver.store.list_rows(
                    category=category,
                    scope_type="bot",
                    scope_id=normalized_scope_id,
                )
            )
    else:
        rows = resolver.store.list_rows(
            category=category,
            scope_type=normalized_scope_type,
            scope_id=normalized_scope_id,
        )

    for row in rows:
        marker = (row.key, row.scope_type, row.scope_id)
        if marker in seen_keys:
            continue
        prompts.append(_row_to_response(row))

    filters = {
        "category": category,
        "scope_type": normalized_scope_type,
        "scope_id": normalized_scope_id,
        "include_defaults": include_defaults,
    }
    return prompts, filters


@router.get("/v1/prompts", dependencies=_ADMIN, response_model=PromptTemplateListResponse, tags=["Admin"])
def list_prompts(
    category: str | None = Query(None, description="Filter by prompt category"),
    scope_type: str = Query("global", description="Resolution scope: global or bot"),
    scope_id: str | None = Query(None, description="Scope ID for bot-scoped resolution"),
    include_defaults: bool = Query(True, description="Include code-default prompts in the listing"),
):
    """List prompt templates with full bodies. Heavy.

    Returns every prompt's full `body`, `placeholders`, `metadata`, and
    `required_vars`. For agent or admin-UI enumeration where you only need
    names + scope + source, use `GET /v1/prompts/index` — same filters,
    bodies stripped.
    """
    try:
        prompts, filters = _collect_prompts(
            category=category,
            scope_type=scope_type,
            scope_id=scope_id,
            include_defaults=include_defaults,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return PromptTemplateListResponse(
        prompts=prompts,
        total_count=len(prompts),
        filters=filters,
    )


@router.get("/v1/prompts/index", dependencies=_ADMIN, response_model=PromptTemplateIndexResponse, tags=["Admin"])
def list_prompts_index(
    category: str | None = Query(None, description="Filter by prompt category"),
    scope_type: str = Query("global", description="Resolution scope: global or bot"),
    scope_id: str | None = Query(None, description="Scope ID for bot-scoped resolution"),
    include_defaults: bool = Query(True, description="Include code-default prompts in the listing"),
):
    """List prompt templates by name only — no bodies. Context-safe for agents.

    Mirrors `GET /v1/prompts`'s resolution and filters but returns
    `PromptTemplateSummary` entries (key, title, category, scope, source,
    format, body_length, updated_at). Fetch full body for a chosen prompt
    via `GET /v1/prompts/{key}` once the agent has picked one.
    """
    try:
        prompts, filters = _collect_prompts(
            category=category,
            scope_type=scope_type,
            scope_id=scope_id,
            include_defaults=include_defaults,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    summaries = [_response_to_summary(item) for item in prompts]
    return PromptTemplateIndexResponse(
        prompts=summaries,
        total_count=len(summaries),
        filters=filters,
    )


@router.get("/v1/prompts/{key}/overrides", dependencies=_ADMIN, response_model=PromptTemplateIndexResponse, tags=["Admin"])
def list_prompt_overrides(key: str):
    """Name the actual bot overrides of one global prompt, without their bodies."""
    resolver = PromptResolver(get_service().config)
    rows = resolver.store.list_bot_overrides(key)
    prompts = [_response_to_summary(_row_to_response(row)) for row in rows]
    return PromptTemplateIndexResponse(
        prompts=prompts, total_count=len(prompts), filters={"key": key, "scope_type": "bot"},
    )


@router.post("/v1/prompts/seed-defaults", response_model=PromptTemplateSeedResponse, tags=["Admin"])
def seed_prompt_defaults():
    """Insert any missing built-in prompt templates into the DB."""
    service = get_service()
    resolver = PromptResolver(service.config)
    if resolver.store.engine is None:
        raise HTTPException(status_code=503, detail="Prompt template DB unavailable")

    result = resolver.store.seed_defaults()
    return PromptTemplateSeedResponse(**result)


@router.get("/v1/prompts/sync/drift", dependencies=_ADMIN, tags=["Admin"])
def prompt_sync_drift(include_body: bool = Query(default=False)):
    """Product prompt rows whose live body is not the shipped default."""
    from ...prompts.sync import drift_report

    service = get_service()
    resolver = PromptResolver(service.config)
    if resolver.store.engine is None:
        raise HTTPException(status_code=503, detail="Prompt template DB unavailable")
    return drift_report(resolver.store.list_rows(), resolver.definitions(), include_body=include_body)


@router.put("/v1/prompts/{key}/sync-class", tags=["Admin"])
def set_prompt_sync_class(key: str, request: dict[str, Any]):
    """Classify a live prompt row as ``product`` or ``install`` (or clear with null)."""
    from ...prompts.sync import SYNC_CLASSES, classify

    value = request.get("sync")
    if value is not None and value not in SYNC_CLASSES:
        raise HTTPException(status_code=400, detail=f"sync must be one of {list(SYNC_CLASSES)} or null")
    service = get_service()
    resolver = PromptResolver(service.config)
    if resolver.store.engine is None:
        raise HTTPException(status_code=503, detail="Prompt template DB unavailable")
    row = resolver.store.set_sync_class(
        key, value, scope_type=str(request.get("scope_type") or "global"), scope_id=request.get("scope_id")
    )
    if row is None:
        raise HTTPException(status_code=404, detail=f"No stored prompt row for {key}")
    return {"key": key, "sync": classify(row), "explicit": value}


@router.get("/v1/prompts/{key}/versions", dependencies=_ADMIN, response_model=PromptTemplateVersionsResponse, tags=["Admin"])
def list_prompt_versions(
    key: str,
    scope_type: str = Query("global", description="Scope type: global or bot"),
    scope_id: str | None = Query(None, description="Scope ID for bot-scoped prompts"),
):
    """List saved versions for one prompt key/scope."""
    service = get_service()
    resolver = PromptResolver(service.config)
    if resolver.store.engine is None:
        raise HTTPException(status_code=503, detail="Prompt template DB unavailable")

    try:
        versions = resolver.store.list_versions(key, scope_type, scope_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return PromptTemplateVersionsResponse(
        key=key,
        scope_type=scope_type,
        scope_id=scope_id or ("*" if scope_type == "global" else ""),
        versions=[
            PromptTemplateVersionResponse(
                version=row.version,
                body=row.body,
                change_note=row.change_note,
                created_by=row.created_by,
                created_at=row.created_at,
            )
            for row in versions
        ],
        total_count=len(versions),
    )


@router.get("/v1/prompts/{key}", response_model=PromptTemplateResponse, tags=["Admin"])
def get_prompt(
    key: str,
    scope_type: str = Query("global", description="Resolution scope: global or bot"),
    scope_id: str | None = Query(None, description="Scope ID for bot-scoped prompts"),
    exact: bool = Query(False, description="If true, fetch the exact DB row only (no fallback)"),
    limited: LimitedTo = None,
):
    """Get one prompt template, optionally with code-default fallback resolution."""
    if key not in PERSON_PROMPTS or scope_type != "global":
        refuse_non_admin(limited)
    service = get_service()
    resolver = PromptResolver(service.config)
    # This key guides live compaction. If DB access is unavailable, serving the
    # code default would silently override a saved edit. Fail closed instead;
    # the bridge can compact without additional guidance for this occurrence.
    if key == COMPACT_SUMMARY_KEY and resolver.store.engine is None:
        raise HTTPException(status_code=503, detail="Compaction prompt DB unavailable")

    if exact:
        if resolver.store.engine is None:
            raise HTTPException(status_code=503, detail="Prompt template DB unavailable")
        try:
            row = resolver.store.get_exact(key, scope_type, scope_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if row is None:
            raise HTTPException(status_code=404, detail="Prompt template not found")
        return _row_to_response(row)

    try:
        resolved = resolver.resolve(key, scope_type, scope_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if resolved is None:
        raise HTTPException(status_code=404, detail="Prompt template not found")
    return _resolved_to_response(resolved)


@router.put("/v1/prompts/{key}", dependencies=WRITES_INSTRUCTIONS, response_model=PromptTemplateResponse, tags=["Admin"])
@router.patch("/v1/prompts/{key}", dependencies=WRITES_INSTRUCTIONS, response_model=PromptTemplateResponse, tags=["Admin"])
def upsert_prompt(key: str, request: PromptTemplateUpsertRequest):
    """Create or update one prompt template override."""
    _refuse_deprecated_write(key)
    service = get_service()
    resolver = PromptResolver(service.config)
    if resolver.store.engine is None:
        raise HTTPException(status_code=503, detail="Prompt template DB unavailable")

    validation = resolver.validate(key=key, body=request.body, required_vars=request.required_vars or None)
    if not validation["valid"]:
        raise HTTPException(status_code=400, detail={
            "code": "invalid_prompt", "message": "; ".join(validation["errors"]), **validation})

    definition = resolver.definition_for(key)
    try:
        row = resolver.store.upsert(
            key=key,
            body=request.body,
            scope_type=request.scope_type,
            scope_id=request.scope_id,
            title=request.title or (definition.title if definition else key),
            category=(request.category or (definition.category if definition else "custom")).strip().lower(),
            format=request.format or (definition.format if definition else "plain_text"),
            required_vars=validation["required_vars"],
            metadata=request.metadata,
            updated_by=request.updated_by,
            change_note=request.change_note,
            expected_body=request.expected_body,
        )
    except PromptChanged as e:
        raise HTTPException(status_code=409, detail=e.detail) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return _row_to_response(row)


@router.post("/v1/prompts/{key}/validate", dependencies=_ADMIN, response_model=PromptTemplateValidateResponse, tags=["Admin"])
def validate_prompt(key: str, request: PromptTemplateValidateRequest):
    """Validate a prompt template body and optionally render a preview."""
    service = get_service()
    resolver = PromptResolver(service.config)

    body = request.body
    if body is None:
        resolved = resolver.resolve(key)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Prompt template not found")
        body = resolved.body

    validation = resolver.validate(key=key, body=body, required_vars=request.required_vars)
    rendered_preview = None
    if validation["valid"] and request.variables:
        try:
            rendered_preview = render_template(body, request.variables)
        except KeyError as e:
            validation["valid"] = False
            validation["errors"].append(f"Missing preview variable: {e.args[0]}")

    return PromptTemplateValidateResponse(
        valid=validation["valid"],
        required_vars=validation["required_vars"],
        placeholders=validation["placeholders"],
        missing_required=validation["missing_required"],
        unknown_placeholders=validation["unknown_placeholders"],
        rendered_preview=rendered_preview,
        errors=validation["errors"],
    )


@router.post("/v1/prompts/{key}/preview", dependencies=_ADMIN, response_model=PromptTemplateValidateResponse, tags=["Admin"])
def preview_prompt(
    key: str,
    request: PromptTemplateValidateRequest,
    scope_type: str = Query("global", description="Resolution scope: global or bot"),
    scope_id: str | None = Query(None, description="Scope ID for bot-scoped prompts"),
):
    """Render a prompt template with variables to preview the final prompt text."""
    service = get_service()
    resolver = PromptResolver(service.config)

    body = request.body
    if body is None:
        try:
            resolved = resolver.resolve(key, scope_type, scope_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if resolved is None:
            raise HTTPException(status_code=404, detail="Prompt template not found")
        body = resolved.body

    validation = resolver.validate(key=key, body=body, required_vars=request.required_vars)
    if not validation["valid"]:
        return PromptTemplateValidateResponse(
            valid=False,
            required_vars=validation["required_vars"],
            placeholders=validation["placeholders"],
            missing_required=validation["missing_required"],
            unknown_placeholders=validation["unknown_placeholders"],
            rendered_preview=None,
            errors=validation["errors"],
        )

    try:
        preview = render_template(body, request.variables)
    except KeyError as e:
        return PromptTemplateValidateResponse(
            valid=False,
            required_vars=validation["required_vars"],
            placeholders=validation["placeholders"],
            missing_required=validation["missing_required"],
            unknown_placeholders=validation["unknown_placeholders"],
            rendered_preview=None,
            errors=[f"Missing preview variable: {e.args[0]}"],
        )

    return PromptTemplateValidateResponse(
        valid=True,
        required_vars=validation["required_vars"],
        placeholders=validation["placeholders"],
        missing_required=validation["missing_required"],
        unknown_placeholders=validation["unknown_placeholders"],
        rendered_preview=preview,
        errors=[],
    )


@router.post("/v1/prompts/{key}/reset", dependencies=WRITES_INSTRUCTIONS, response_model=PromptTemplateResponse, tags=["Admin"])
def reset_prompt(
    key: str,
    scope_type: str = Query("global", description="Scope type: global or bot"),
    scope_id: str | None = Query(None, description="Scope ID for bot-scoped prompts"),
):
    """Delete a DB override and fall back to the code-default prompt."""
    _refuse_deprecated_write(key)
    service = get_service()
    resolver = PromptResolver(service.config)
    if resolver.store.engine is None:
        raise HTTPException(status_code=503, detail="Prompt template DB unavailable")

    try:
        deleted = resolver.store.reset(key, scope_type, scope_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    resolved = resolver.resolve(key, scope_type, scope_id)
    if resolved is None:
        if not deleted:
            raise HTTPException(status_code=404, detail="Prompt template not found")
        raise HTTPException(status_code=404, detail="Prompt template reset but no code default exists")
    return _resolved_to_response(resolved)


# ── Personas (TASK-477) ────────────────────────────────────────────────
# Switchable, shareable system-prompt overrides. Backed by prompt_templates
# rows (category='persona', global scope) so they inherit versioning.

def _persona_to_response(row: PromptTemplate) -> PersonaResponse:
    return PersonaResponse(
        id=row.id,
        key=row.key,
        title=row.title or row.key,
        body=row.body,
        updated_at=row.updated_at,
        created_at=row.created_at,
    )


def _persona_store():
    """Return a prompt-template store, or 503 if the DB is unavailable."""
    service = get_service()
    resolver = PromptResolver(service.config)
    if resolver.store.engine is None:
        raise HTTPException(status_code=503, detail="Prompt template DB unavailable")
    return resolver.store


@router.get("/v1/personas", dependencies=_ADMIN, tags=["System"])
def list_personas():
    """List all global (shareable) personas."""
    store = _persona_store()
    return {"personas": [_persona_to_response(r) for r in store.list_personas()]}


@router.post("/v1/personas", dependencies=WRITES_INSTRUCTIONS, tags=["System"])
def create_persona(request: PersonaCreateRequest):
    """Create a new global persona."""
    store = _persona_store()
    title = (request.title or "").strip()
    body = request.body or ""
    if not title:
        raise HTTPException(status_code=400, detail="Persona title is required")
    if not body.strip():
        raise HTTPException(status_code=400, detail="Persona body cannot be empty")
    row = store.create_persona(title=title, body=body, updated_by="ui")
    return _persona_to_response(row)


@router.get("/v1/personas/{persona_id}", dependencies=_ADMIN, tags=["System"])
def get_persona(persona_id: int):
    """Get one persona by id."""
    from ...prompts.registry import PERSONA_CATEGORY

    store = _persona_store()
    row = store.get_by_id(persona_id)
    if row is None or row.category != PERSONA_CATEGORY:
        raise HTTPException(status_code=404, detail="Persona not found")
    return _persona_to_response(row)


@router.put("/v1/personas/{persona_id}", dependencies=WRITES_INSTRUCTIONS, tags=["System"])
@router.patch("/v1/personas/{persona_id}", dependencies=WRITES_INSTRUCTIONS, tags=["System"])
def update_persona(persona_id: int, request: PersonaUpdateRequest):
    """Edit a persona (creates a new version). Shared: affects every bot using it."""
    store = _persona_store()
    if request.body is not None and not request.body.strip():
        raise HTTPException(status_code=400, detail="Persona body cannot be empty")
    row = store.update_persona(
        persona_id,
        body=request.body,
        title=request.title,
        updated_by="ui",
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Persona not found")
    return _persona_to_response(row)


@router.delete("/v1/personas/{persona_id}", dependencies=WRITES_INSTRUCTIONS, tags=["System"])
def delete_persona(persona_id: int):
    """Delete a persona. Does not clear it from bots still referencing it."""
    store = _persona_store()
    deleted = store.delete_persona(persona_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Persona not found")
    return {"deleted": True, "id": persona_id}
