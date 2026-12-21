"""Download a model onto the configured Ollama server (TASK-3715).

The Add model dialog lists only pulled models. This streams Ollama's
``/api/pull`` progress back as server-sent events so the dialog can show size,
percent and cancel; dropping the response closes the upstream request, which
makes Ollama stop the pull.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

#: Ollama library names: ``name``, ``namespace/name``, each with an optional ``:tag``.
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)?(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$")
_LIBRARY_URL = re.compile(r"^(?:https?://)?(?:www\.)?ollama\.com/(?:library/)?(?P<name>[^?#\s]+)$", re.I)


class OllamaPullError(ValueError):
    """The request can't start a pull (bad model name)."""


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


def _event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _progress(line: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"status": str(line.get("status") or "")}
    total, completed = line.get("total"), line.get("completed")
    if isinstance(total, int) and total > 0:
        done = completed if isinstance(completed, int) else 0
        out.update(total=total, completed=done, percent=min(100, int(done * 100 / total)))
    return out


async def stream_pull(
    root: str,
    headers: dict[str, str],
    name: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[str]:
    """SSE ``progress`` events, then one ``done`` or ``error`` event."""
    timeout = httpx.Timeout(30.0, read=600.0)
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            async with client.stream(
                "POST", f"{root}/api/pull", json={"model": name, "stream": True}, headers=headers,
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")
                    try:
                        detail = str(json.loads(body).get("error") or body)
                    except (ValueError, AttributeError):
                        detail = body or f"HTTP {response.status_code}"
                    yield _event("error", {"error": plain_error(detail, name)})
                    return
                async for raw in response.aiter_lines():
                    if not raw.strip():
                        continue
                    try:
                        line = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(line, dict):
                        continue
                    if line.get("error"):
                        yield _event("error", {"error": plain_error(str(line["error"]), name)})
                        return
                    if line.get("status") == "success":
                        yield _event("done", {"model": name})
                        return
                    yield _event("progress", _progress(line))
    except httpx.HTTPError as exc:
        yield _event("error", {"error": f"Couldn't reach Ollama at {root} ({type(exc).__name__})."})
        return
    yield _event("error", {"error": f"Ollama stopped before {name} finished downloading."})
