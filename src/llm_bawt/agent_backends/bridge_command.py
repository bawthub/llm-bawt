"""The bridge command for one agent turn, built from the turn's config.

:func:`bridge_command` only reads its arguments, so what a turn sends to the
bridge can be checked without Redis or a running turn. Publishing it belongs to
``AgentBridgeBackend.stream_raw``.
"""

from __future__ import annotations

from typing import Any


def _text(value: Any) -> str | None:
    """``value`` as stripped text, or None when it is empty."""
    return str(value or "").strip() or None


def _number(value: Any) -> int | None:
    """``value`` as an int, or None when it is unset or zero."""
    return int(value) if value else None


def route_config(model_def: dict[str, Any]) -> dict[str, Any]:
    """The bridge config fields a resolved catalog model decides, beside the model itself.

    Only fields the catalog set are present, so a caller can lay them over a
    bot's own config.
    """
    from agent_bridge.openrouter_routing import normalize_openrouter_provider

    route = {field: model_def[field] for field in ("endpoint_id", "harness", "access_path")
             if model_def.get(field) is not None}
    # TASK-1295: the access path and its proxy provider are one catalog-issued
    # pair (claude_code_bridge.native_auth), so the provider never travels alone.
    if "access_path" in route:
        if model_def.get("access_path_provider") is not None:
            route["access_path_provider"] = model_def["access_path_provider"]
        # TASK-3052: the dispatch sends a local path's base_url (e.g. the
        # connected Ollama server) to the proxy.
        if model_def.get("base_url"):
            route["base_url"] = model_def["base_url"]
    transport = model_def.get("responses_transport")
    if isinstance(transport, str) and transport.strip():
        route["responses_transport"] = transport.strip().lower()
    # TASK-1915: re-validated here, because rows may predate API validation.
    openrouter_provider = normalize_openrouter_provider(model_def.get("openrouter_provider"))
    if openrouter_provider is not None:
        route["openrouter_provider"] = openrouter_provider
    # TASK-1966: per-tool strict Responses schemas (catalog opt-in).
    if model_def.get("responses_strict_tools") is True:
        route["responses_strict_tools"] = True
    # TASK-1976: apply_patch edit tool (catalog opt-in).
    apply_patch = model_def.get("responses_apply_patch")
    if apply_patch is True or apply_patch in ("freeform", "function"):
        route["responses_apply_patch"] = "freeform" if apply_patch is True else apply_patch
    provider_prompt = model_def.get("provider_system_prompt")
    if isinstance(provider_prompt, str) and provider_prompt:
        route["provider_system_prompt"] = provider_prompt
    return route


def bridge_command(
    config: dict,
    *,
    backend: str,
    prompt: str,
    session_key: str,
    request_id: str,
    attachments: list | None,
    trigger_message_id: str | None,
    room_freeze: Any,
    computer_access: str | None,
    workspace_bot: str | None,
    seed_framing: Any,
    remote_mcp: list[str],
    private_session: str | None,
    on_house_fallback: Any,
) -> dict[str, Any]:
    """Keyword arguments for ``RedisSubscriber.send_command``.

    The keyword-only values are the ones the caller resolved for this turn;
    everything else comes from ``config``.
    """
    # TASK-2836: a scoped (quota-fallback) turn has its own SDK binding; it
    # never resumes or writes back the canonical thread's provider session key.
    scoped = bool(config.get("session_scope"))
    disallowed_tools = config.get("disallowed_tools")
    openrouter_provider = config.get("openrouter_provider")
    apply_patch = config.get("responses_apply_patch")
    max_turns = config.get("max_turns")
    access_path = config.get("access_path")
    return {
        "session_key": session_key,
        "message": prompt,
        "request_id": request_id,
        "attachments": attachments or [],
        "history": config.get("history"),
        "system_prompt": config.get("system_prompt"),
        "system_prompt_delivery": config.get("system_prompt_delivery"),
        "model": config.get("model"),
        "backend": backend,
        "bot_id": _text(config.get("bot_id")),
        "user_id": _text(config.get("user_id")),
        "trigger_message_id": trigger_message_id,
        "effort": (_text(config.get("effort")) or "").lower() or None,
        "max_turns": int(max_turns) if max_turns is not None else None,
        "skill_selection": config.get("skill_selection"),
        "injected_skills": config.get("injected_skills"),
        "room_freeze": room_freeze,
        "computer_access": computer_access,
        "workspace_bot": workspace_bot,
        "house": config.get("house"),
        "on_house_fallback": on_house_fallback,
        "subagent_model": _text(config.get("subagent_model")),
        "disallowed_tools": disallowed_tools if isinstance(disallowed_tools, list) else None,
        "inject_messages": config.get("inject_messages"),
        "inject_seed_framing": seed_framing,
        "bridge_reset_action": config.get("bridge_reset_action"),
        "reset_skills": config.get("reset_skills"),
        "context_window": _number(config.get("context_window")),
        "compact_threshold": _number(config.get("compact_threshold")),
        "responses_transport": _text(config.get("responses_transport")),
        "openrouter_provider": (
            openrouter_provider if isinstance(openrouter_provider, dict) else None
        ),
        # TASK-3052: only the local proxy adapter takes its upstream from the
        # catalog access path.
        "local_base_url": (
            _text(config.get("base_url"))
            if config.get("access_path_provider") == "local" else None
        ),
        "responses_strict_tools": config.get("responses_strict_tools") is True,
        "responses_apply_patch": apply_patch if apply_patch in ("freeform", "function") else None,
        "mcp_tool_timeout_ms": _number(config.get("mcp_tool_timeout_ms")),
        "question_answer_wait_seconds": config.get("question_answer_wait_seconds"),
        "prompt_cache_ttl": config.get("prompt_cache_ttl"),
        "thread_session_id": None if scoped else _text(config.get("thread_session_id")),
        "thread_resume_id": None if scoped else _text(config.get("thread_resume_id")),
        "explicit_thread": bool(config.get("explicit_thread")),
        "fork_session": bool(config.get("fork_session")) and not scoped,
        "task_turn_capability": _text(config.get("task_turn_capability")),
        "remote_mcp": remote_mcp,
        # TASK-1295: the resolved endpoint's access path picks the bridge
        # credential. Passed through as-is (None only when the catalog
        # supplied none).
        "access_path": str(access_path) if access_path is not None else None,
        "access_path_provider": _text(config.get("access_path_provider")),
        "secondary_route": config.get("secondary_route") or None,
        "private_session": private_session,
    }
