"""Hand Ollama a Hugging Face model it can't pull by name (TASK-5064).

Ollama refuses to pull a model split into parts, and fails on one whose
repository carries its own ``template`` file, but builds either from the files
once it has them. Each file streams from Hugging Face straight into Ollama's own
storage, so BawtHub needs no disk space and Ollama can be on another computer.
Ollama checks every file against its digest and keeps the ones that finished,
so sending the same model again skips those.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls

from .huggingface import File, Plan
from .library import bytes_label
from .pull import OllamaPullFailed, plain_error, readable_name

#: The first Ollama that builds a model from parts.
_PARTS_SINCE = (0, 35, 0)
_TIMEOUT = httpx.Timeout(30.0, read=120.0, write=120.0)
#: Ollama reads and checks the whole model while it builds it.
_BUILD_TIMEOUT = httpx.Timeout(30.0, read=1800.0)
#: Lost connections to Hugging Face in a row, with nothing received in between.
_ATTEMPTS = 5
_REPORT_SECONDS = 1.0


class _SourceFailed(Exception):
    """Hugging Face stopped sending; the message is written for the user."""


class NoSpace(OllamaPullFailed):
    """The disk looks too full. Ollama may keep models on another one, so the person can go on."""


def _error_of(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error") or f"HTTP {response.status_code}")
    except (ValueError, AttributeError):
        return f"HTTP {response.status_code}"


async def _read(source: httpx.AsyncClient, url: str, file: File, sent: list[int]) -> AsyncIterator[bytes]:
    """The file's bytes; a lost connection continues where it stopped."""
    failures = 0
    while sent[0] < file.size:
        before = sent[0]
        try:
            headers = {"Range": f"bytes={before}-", "Accept-Encoding": "identity"}
            async with source.stream("GET", url, headers=headers) as response:
                if response.status_code in (401, 403):
                    raise _SourceFailed("Hugging Face needs a login for this model, and BawtHub can only fetch"
                                        " split models that are open to everyone.")
                if response.status_code == 404:
                    raise _SourceFailed("Hugging Face no longer has this file.")
                if response.status_code == 206 or (response.status_code == 200 and before == 0):
                    async for chunk in response.aiter_bytes():
                        sent[0] += len(chunk)
                        yield chunk
        except httpx.HTTPError:
            pass  # counted below
        failures = 0 if sent[0] > before else failures + 1
        if failures >= _ATTEMPTS:
            raise _SourceFailed("The connection to Hugging Face kept dropping. Try again to continue.")
        if sent[0] < file.size:
            await asyncio.sleep(min(2 ** failures, 30))


async def _has(client: httpx.AsyncClient, root: str, file: File) -> bool:
    return (await client.head(f"{root}/api/blobs/sha256:{file.sha256}")).status_code == 200


async def missing_bytes(root: str, headers: dict[str, str], plan: Plan, *,
                        transport: httpx.AsyncBaseTransport | None = None) -> int:
    """What Ollama still has to store."""
    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=_TIMEOUT, headers=headers, transport=transport) as ollama:
            return sum([0 if await _has(ollama, root, file) else file.size for file in plan.version.every_file])
    except httpx.HTTPError as exc:
        raise OllamaPullFailed(f"Couldn't reach Ollama at {root} ({type(exc).__name__}).") from exc


def require_space(needed: int, free: int | None = None) -> None:
    """Raise :class:`NoSpace` when this computer's disk has less than ``needed`` bytes free."""
    free = shutil.disk_usage("/").free if free is None else free
    if needed > free:
        raise NoSpace(f"This model needs {bytes_label(needed)} and this computer has {bytes_label(free)} free."
                      " If Ollama keeps its models on another drive, press Try again to go on.")


async def _require_version(client: httpx.AsyncClient, root: str, name: str) -> None:
    response = await client.get(f"{root}/api/version")
    try:
        numbers = tuple(int(part) for part in str(response.json()["version"]).split("-")[0].split(".")[:3])
    except (ValueError, KeyError, TypeError):
        return  # a build without a plain version; creating the model answers instead
    if numbers < _PARTS_SINCE:
        raise OllamaPullFailed(plain_error("newer version", name))


async def import_lines(root: str, headers: dict[str, str], name: str, plan: Plan, *,
                       transport: httpx.AsyncBaseTransport | None = None) -> AsyncGenerator[dict[str, Any], None]:
    """The same progress lines :func:`.pull.pull_lines` yields, until ``name`` is on the server."""
    version = plan.version
    try:
        async with (
            httpx.AsyncClient(verify=shared_tls(), timeout=_TIMEOUT, headers=headers, transport=transport) as ollama,
            httpx.AsyncClient(verify=shared_tls(), timeout=_TIMEOUT, follow_redirects=True, transport=transport) as source,
        ):
            if len(version.files) > 1:
                await _require_version(ollama, root, name)
            for file in version.every_file:
                line = {"digest": f"sha256:{file.sha256}", "total": file.size}
                if await _has(ollama, root, file):
                    yield {**line, "completed": file.size}
                    continue
                sent = [0]
                upload = asyncio.create_task(ollama.post(
                    f"{root}/api/blobs/sha256:{file.sha256}", headers={"Content-Length": str(file.size)},
                    content=_read(source, f"{plan.base_url}/{file.path}", file, sent),
                ))
                try:
                    while not (await asyncio.wait({upload}, timeout=_REPORT_SECONDS))[0]:
                        yield {**line, "completed": sent[0]}
                    response = upload.result()
                finally:
                    upload.cancel()
                    await asyncio.gather(upload, return_exceptions=True)
                if response.is_error:
                    raise OllamaPullFailed(plain_error(_error_of(response), name))
                yield {**line, "completed": file.size}
            await _build(ollama, root, name, plan)
    except _SourceFailed as exc:
        raise OllamaPullFailed(str(exc)) from exc
    except httpx.HTTPError as exc:
        raise OllamaPullFailed(f"Couldn't reach Ollama at {root} ({type(exc).__name__}).") from exc


async def _build(client: httpx.AsyncClient, root: str, name: str, plan: Plan) -> None:
    body = {"model": name, "files": {file.name: f"sha256:{file.sha256}" for file in plan.version.every_file}}
    async with client.stream("POST", f"{root}/api/create", json=body, timeout=_BUILD_TIMEOUT) as response:
        if response.is_error:
            await response.aread()
            raise OllamaPullFailed(plain_error(_error_of(response), name))
        async for raw in response.aiter_lines():
            try:
                line = json.loads(raw)
            except ValueError:
                continue
            if line.get("error"):
                raise OllamaPullFailed(plain_error(str(line["error"]), name))
            if line.get("status") == "success":
                return
    raise OllamaPullFailed(f"Ollama stopped before {readable_name(name)} was ready.")


__all__ = ["NoSpace", "import_lines", "missing_bytes", "require_space"]
