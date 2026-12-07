"""Where this installation's web UI lives, for agent prompts (TASK-2523).

An agent on an installed tenant otherwise has to guess its own BawtHub
address (an internal service port, a localhost guess). The deployment already
knows the origin its people open (``LLM_BAWT_PUBLIC_ORIGIN``), so agent
backends state it once in the composed system prompt. The wording comes from
the prompt registry (``agents.installation_context_template`` and
``agents.inspection_hint``); only the origin and the inspection switch are
deployment facts. Pinned sessions keep the bytes they started with.
"""

from __future__ import annotations

import logging
import os
from urllib.parse import urlsplit

from ..media.serializers import public_origin

logger = logging.getLogger(__name__)


def installation_origin(value: str | None = None) -> str:
    """Return ``value`` as a bare ``http(s)://host[:port]`` origin, or ""."""
    raw = (public_origin() if value is None else value).strip()
    try:
        parts = urlsplit(raw)
        port = parts.port  # raises ValueError on a malformed port
        hostname = parts.hostname
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https") or not hostname:
        return ""
    if parts.username is not None or parts.password is not None:
        return ""
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return ""
    host = f"[{hostname}]" if ":" in hostname else hostname
    return f"{parts.scheme}://{host}" + (f":{port}" if port is not None else "")


def _registry_body(key: str, fallback: str) -> str:
    try:
        from ..prompt_registry import get_prompt_resolver

        resolved = get_prompt_resolver().resolve(key)
        if resolved and resolved.body:
            return resolved.body
    except Exception:  # noqa: BLE001 — a registry outage must not break a turn
        logger.debug("prompt registry unavailable for %s; using default", key, exc_info=True)
    return fallback


def installation_context_block() -> str:
    """Return the installation block, or "" when no usable origin is set."""
    from ..chat_prompt_defaults import INSPECTION_HINT, INSTALLATION_CONTEXT_TEMPLATE

    origin = installation_origin()
    if not origin:
        return ""
    from ..prompt_template_text import render_template

    template = _registry_body("agents.installation_context_template", INSTALLATION_CONTEXT_TEMPLATE)
    # The registry's own one-pass renderer, so saved text renders exactly as
    # its preview shows (literal braces stay literal).
    try:
        block = render_template(template, {"origin": origin})
    except Exception:  # noqa: BLE001 — e.g. an unknown placeholder; never break a turn
        block = render_template(INSTALLATION_CONTEXT_TEMPLATE, {"origin": origin})
    # Same switch that registers the tool (mcp_server/inspection_tools.py).
    if os.getenv("BAWTHUB_INSPECTION_KEY_EXPORT_FILE", "").strip():
        hint = _registry_body("agents.inspection_hint", INSPECTION_HINT).strip()
        if hint:
            block = f"{block.rstrip()}\n{hint}"
    return block.strip()


OWN_HOST = "host.docker.internal"


def own_host_alias() -> str:
    """SSH alias of this installation's own host when Host access verified it, else ""."""
    try:
        from sqlmodel import Session, select

        from ..ops.host_access import OpsHostAccess
        from ..ops.host_key import ssh_alias
        from ..utils.config import Config
        from ..utils.db import get_shared_engine

        engine = get_shared_engine(Config())
        if engine is None:
            return ""
        query = (
            select(OpsHostAccess.id)
            .where(OpsHostAccess.host == OWN_HOST, OpsHostAccess.status == "verified")
            .order_by(OpsHostAccess.id)
            .limit(1)
        )
        with Session(engine) as session:
            host_id = session.exec(query).first()
    except Exception:  # noqa: BLE001 — a DB outage must not break a turn
        logger.debug("host access lookup failed", exc_info=True)
        return ""
    return ssh_alias({"host_id": host_id}) if host_id is not None else ""


def own_host_block() -> str:
    """Tell agents how to reach the computer they run on, or "" when not verified."""
    from ..chat_prompt_defaults import OWN_HOST_HINT

    alias = own_host_alias()
    if not alias:
        return ""
    from ..prompt_template_text import render_template

    template = _registry_body("agents.own_host_hint", OWN_HOST_HINT)
    try:
        return render_template(template, {"alias": alias}).strip()
    except Exception:  # noqa: BLE001
        return render_template(OWN_HOST_HINT, {"alias": alias}).strip()


def with_installation_context(system_prompt: str) -> str:
    """Append the installation and own-host blocks after the rendered prompt."""
    block = "\n\n".join(b for b in (installation_context_block(), own_host_block()) if b)
    if not block:
        return system_prompt
    sp = (system_prompt or "").rstrip()
    return f"{sp}\n\n{block}" if sp else block
