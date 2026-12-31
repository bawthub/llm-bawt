"""Search Ollama's public model library (TASK-3715).

ollama.com has no public search API, so this reads its search and tags pages.
A page that no longer parses is reported as unavailable, never as "no such
model"; the registry answers whether one exact name exists.
"""

from __future__ import annotations

import html
import re
import time
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls

from .pull import HF_HOST, OllamaPullError, hf_target, model_name

_SITE = "https://ollama.com"
_REGISTRY = "https://registry.ollama.ai"
_TIMEOUT = httpx.Timeout(6.0)
_CACHE_TTL_S = 300.0
_CACHE_MAX = 200
_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"

_cache: dict[tuple[str, str], tuple[float, Any]] = {}

_RESULT = re.compile(r'<a href="/(?P<path>[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*)"[^>]*>(?P<body>.*?)</a>', re.S)
_PARAGRAPH = re.compile(r"<p\b[^>]*>(.*?)</p>", re.S)
_BADGE = re.compile(r"<span[^>]*\brounded-md\b[^>]*>([^<]+)</span>")
_DETAILS = re.compile(
    r"(?P<digest>[0-9a-f]{12}) • (?P<size>[^•]+?) • "
    r"(?:(?P<context>[\d.]+[KM]?) context window • )?(?:(?P<input>[\w, ]+?) input\b)?"
)
_SIZE = re.compile(r"^[\d.]+\s?[KMGT]B$")
_NO_RESULTS = "No models found"


class LibraryUnavailable(RuntimeError):
    """The library can't be reached, or its page changed."""


class LibraryNotFound(LookupError):
    """The library has no model with this name."""


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def _tokens(label: str | None) -> int | None:
    """``128K`` as Ollama means it: binary thousands."""
    if not label:
        return None
    scale = {"K": 1024, "M": 1024 * 1024}.get(label[-1], 1)
    return int(float(label.rstrip("KM")) * scale)


def bytes_label(size: int) -> str:
    if size >= 1e9:
        return f"{size / 1e9:.1f}GB" if size < 1e10 else f"{size / 1e9:.0f}GB"
    return f"{max(1, round(size / 1e6))}MB"


def _label_bytes(label: str) -> int | None:
    match = re.match(r"([\d.]+)\s?([KMGT])B$", label)
    return int(float(match[1]) * 1000 ** ("KMGT".index(match[2]) + 1)) if match else None


def parse_search(page: str) -> list[dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    for match in _RESULT.finditer(page):
        body = match.group("body")
        if "<h2" not in body:
            continue  # navigation, not a result
        name = match.group("path").removeprefix("library/")
        blurb = _PARAGRAPH.search(body)
        models.setdefault(name, {
            "name": name,
            "description": _text(blurb.group(1)) if blurb else "",
            "badges": [_text(badge) for badge in _BADGE.findall(body)],
        })
    if not models and _NO_RESULTS not in page:
        raise LibraryUnavailable("Ollama's library page changed and can't be read.")
    return list(models.values())


def parse_versions(page: str, name: str) -> list[dict[str, Any]]:
    """One entry per download: tags that share a digest are the same model."""
    path = name if "/" in name else f"library/{name}"
    link = re.compile(rf'href="/{re.escape(path)}:([A-Za-z0-9][A-Za-z0-9._-]*)"')
    links = list(link.finditer(page))
    versions: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for index, match in enumerate(links):
        tag = match.group(1)
        if tag in seen:
            continue
        end = links[index + 1].start() if index + 1 < len(links) else len(page)
        details = _DETAILS.search(_text("<a " + page[match.start():end]))
        if not details:
            continue
        seen.add(tag)
        size = details["size"].strip()
        entry = versions.setdefault(details["digest"], {
            "tags": [],
            # Cloud-only tags list a usage level where the size goes.
            "size": size if _SIZE.match(size) else None,
            "size_bytes": _label_bytes(size),
            "context_length": _tokens(details["context"]),
            "input": details["input"],
        })
        entry["tags"].append(tag)
    if not versions:
        raise LibraryUnavailable("Ollama's library page changed and can't be read.")
    return list(versions.values())


async def _get(client: httpx.AsyncClient, url: str, **kwargs: Any) -> httpx.Response:
    try:
        response = await client.get(url, **kwargs)
    except httpx.HTTPError as exc:
        raise LibraryUnavailable("Couldn't reach Ollama's library.") from exc
    if response.status_code != 404 and response.status_code != 200:
        raise LibraryUnavailable(f"Ollama's library answered HTTP {response.status_code}.")
    return response


def cached(key: tuple[str, str]) -> Any | None:
    hit = _cache.get(key)
    return hit[1] if hit and time.monotonic() - hit[0] < _CACHE_TTL_S else None


def remember(key: tuple[str, str], value: Any) -> Any:
    while len(_cache) >= _CACHE_MAX:
        _cache.pop(next(iter(_cache)))
    _cache.pop(key, None)
    _cache[key] = (time.monotonic(), value)
    return value


async def search(query: str, *, transport: httpx.AsyncBaseTransport | None = None) -> list[dict[str, Any]]:
    text = " ".join((query or "").split())[:100].lower()
    if not text:
        return []
    hit = cached(("search", text))
    if hit is not None:
        return hit
    async with httpx.AsyncClient(verify=shared_tls(), timeout=_TIMEOUT, transport=transport) as client:
        response = await _get(client, f"{_SITE}/search", params={"q": text})
    if response.status_code == 404:
        raise LibraryUnavailable("Ollama's library search moved.")
    return remember(("search", text), parse_search(response.text))


async def _manifest_version(client: httpx.AsyncClient, name: str, tag: str) -> dict[str, Any] | None:
    """The registry's word on one exact name; None when it doesn't exist."""
    path = name if "/" in name else f"library/{name}"
    response = await _get(client, f"{_REGISTRY}/v2/{path}/manifests/{tag}", headers={"Accept": _MANIFEST})
    if response.status_code == 404:
        return None
    try:
        size = sum(int(layer["size"]) for layer in response.json()["layers"])
    except (ValueError, KeyError, TypeError) as exc:
        raise LibraryUnavailable("Ollama's registry answered in a way that can't be read.") from exc
    return {"tags": [tag], "size": bytes_label(size), "size_bytes": size, "context_length": None, "input": None}


async def download_size(raw: str, *, transport: httpx.AsyncBaseTransport | None = None) -> int | None:
    """Bytes the whole model takes, from the registry; None when it can't say."""
    name, _, tag = model_name(raw).partition(":")
    if name.startswith(f"{HF_HOST}/"):
        registry, path = f"https://{HF_HOST}", name.removeprefix(f"{HF_HOST}/")
    else:
        registry, path = _REGISTRY, name if "/" in name else f"library/{name}"
    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=_TIMEOUT, transport=transport) as client:
            response = await _get(client, f"{registry}/v2/{path}/manifests/{tag or 'latest'}", headers={"Accept": _MANIFEST})
        manifest = response.json()
        blobs = {str(blob["digest"]): int(blob["size"]) for blob in [manifest["config"], *manifest["layers"]]}
    except (LibraryUnavailable, ValueError, KeyError, TypeError):
        return None
    return sum(blobs.values()) or None


async def versions(raw: str, *, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, Any]:
    """``{name, tag, versions}`` for a typed name or ollama.com link.

    ``tag`` is the asked-for tag, or None when none was asked for. A tag the
    model doesn't have still returns its versions, so the user can pick one.
    Raises ``OllamaPullError`` for a non-name, ``LibraryNotFound`` or
    ``LibraryUnavailable``.
    """
    name, _, tag = model_name(raw).partition(":")
    async with httpx.AsyncClient(verify=shared_tls(), timeout=_TIMEOUT, transport=transport) as client:
        listed = cached(("versions", name))
        if listed is None:
            path = name if "/" in name else f"library/{name}"
            try:
                response = await _get(client, f"{_SITE}/{path}/tags")
                if response.status_code == 404:
                    raise LibraryNotFound(f"Ollama's library has no model named {name}.")
                listed = remember(("versions", name), parse_versions(response.text, name))
            except LibraryUnavailable:
                # The page is out; the registry can still confirm this one name.
                found = await _manifest_version(client, name, tag or "latest")
                if found:
                    return {"name": name, "tag": tag or None, "versions": [found]}
                if tag:
                    raise LibraryNotFound(f"Ollama's library has no model named {name}:{tag}.") from None
                raise
    return {"name": name, "tag": tag or None, "versions": listed}


__all__ = [
    "LibraryNotFound", "LibraryUnavailable", "OllamaPullError", "bytes_label", "cached", "download_size", "hf_target",
    "parse_search", "parse_versions", "remember", "search", "versions",
]
