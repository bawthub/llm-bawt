"""Ollama's ``/api/pull``: model names, progress lines and plain errors (TASK-3715).

Closing the request makes Ollama stop the pull but keep the parts it has, so
sending the same pull again resumes. :mod:`.ollama_pulls` owns the downloads.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls

#: Ollama library names: ``name``, ``namespace/name``, each with an optional ``:tag``.
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)?(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$")
_LIBRARY_URL = re.compile(r"^(?:https?://)?(?:www\.)?ollama\.com/(?:library/)?(?P<name>[^?#\s]+)$", re.I)


class OllamaPullError(ValueError):
    """The request can't start a pull (bad model name)."""


class OllamaPullFailed(RuntimeError):
    """The pull ended without the model; the message is written for the user."""


def model_name(raw: str) -> str:
    """A pullable model name from a typed name or an ollama.com URL."""
    text = (raw or "").strip()
    match = _LIBRARY_URL.match(text)
    if match:
        text = match.group("name").strip("/")
    if len(text) > 200 or not _NAME.match(text):
        raise OllamaPullError(f"'{raw.strip()[:80]}' is not an Ollama model name")
    return text


def plain_error(message: str, name: str) -> str:
    """Ollama's pull error in words the user can act on."""
    text = (message or "").strip()
    lower = text.lower()
    if "newer version" in lower or "412" in lower:
        return f"{name} needs a newer Ollama. Update Ollama on the server, then try again."
    if "file does not exist" in lower or "not found" in lower or "manifest unknown" in lower:
        return f"Ollama's library has no model named {name}. Check the name on ollama.com/library."
    return f"Ollama couldn't download {name}: {text or 'unknown error'}"


async def pull_lines(
    root: str,
    headers: dict[str, str],
    name: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Ollama's progress lines until it reports success; ``OllamaPullFailed`` otherwise."""
    timeout = httpx.Timeout(30.0, read=600.0)
    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=timeout, transport=transport) as client:
            async with client.stream(
                "POST", f"{root}/api/pull", json={"model": name, "stream": True}, headers=headers,
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")
                    try:
                        detail = str(json.loads(body).get("error") or body)
                    except (ValueError, AttributeError):
                        detail = body or f"HTTP {response.status_code}"
                    raise OllamaPullFailed(plain_error(detail, name))
                async for raw in response.aiter_lines():
                    try:
                        line = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(line, dict):
                        continue
                    if line.get("error"):
                        raise OllamaPullFailed(plain_error(str(line["error"]), name))
                    if line.get("status") == "success":
                        return
                    yield line
    except httpx.HTTPError as exc:
        raise OllamaPullFailed(f"Couldn't reach Ollama at {root} ({type(exc).__name__}).") from exc
    raise OllamaPullFailed(f"Ollama stopped before {name} finished downloading.")
