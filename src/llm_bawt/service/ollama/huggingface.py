"""Hugging Face models that Ollama can run and chat with (TASK-5064).

Ollama downloads a single-file GGUF itself, as ``huggingface.co/owner/repo:file.gguf``.
A model split into parts, or whose file name Ollama can't take, is listed under
its label instead; :mod:`.hf_import` hands Ollama those files.

Tags alone don't say what a repository holds: full models are tagged as LoRAs,
and one repository mixes models with add-ons and draft models. So the
repository answers whether it can chat, and each file's size whether it is a
whole model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls

from .library import LibraryNotFound, LibraryUnavailable, bytes_label, cached, remember
from .pull import HF_ADD_KEY, HF_HOST, OllamaPullError, hf_target, model_name, other_revision

SITE = "https://huggingface.co"
_TIMEOUT = httpx.Timeout(10.0)
_SEARCH_LIMIT = 100
#: A link to an owner is for seeing everything they have; this is Hugging Face's most per answer.
_OWNER_LIMIT = 1000
#: Ollama allows 80 characters; a context size is added to the end later (``-256k``).
_TAG_MAX = 72
_NAME_MAX = 80
#: Bytes per parameter. The smallest real models are near 0.2; add-ons and draft models are under 0.03.
_WHOLE_MODEL = 0.125

_CHAT_KINDS = {None, "text-generation", "image-text-to-text", "any-to-any", "audio-text-to-text",
               "video-text-to-text", "visual-question-answering"}
_OTHER_KINDS = {
    "text-to-image": "makes pictures", "image-to-image": "makes pictures", "text-to-video": "makes video",
    "image-to-video": "makes video", "text-to-speech": "makes speech", "text-to-audio": "makes sound",
    "automatic-speech-recognition": "turns speech into text", "feature-extraction": "is for embeddings",
    "sentence-similarity": "is for embeddings", "text-ranking": "is for ranking search results",
}
#: Files that go with a model and aren't one.
_PROJECTOR = re.compile(r"(?:^|[-_./])mmproj(?:[-_./]|$)", re.I)
_HELPER = re.compile(r"(?:^|[-_./])(?:mmproj|mtmd|imatrix|dspark|dflash\d*)(?:[-_./]|$)", re.I)
_PART = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<count>\d{5})\.gguf$", re.I)
_TAG = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class File:
    path: str
    size: int
    sha256: str

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Version:
    tag: str
    label: str
    files: tuple[File, ...]
    projector: File | None

    @property
    def every_file(self) -> tuple[File, ...]:
        return (*self.files, self.projector) if self.projector else self.files

    @property
    def size(self) -> int:
        return sum(file.size for file in self.every_file)


@dataclass(frozen=True)
class Plan:
    """What :func:`.hf_import.import_lines` hands to Ollama."""

    base_url: str
    version: Version


def _is_gguf(path: str) -> bool:
    return path.lower().endswith(".gguf")


def _can_chat(row: dict[str, Any]) -> bool:
    return row.get("pipeline_tag") in _CHAT_KINDS and "conversational" in (row.get("tags") or [])


async def _get(client: httpx.AsyncClient, path: str, **kwargs: Any) -> Any:
    try:
        response = await client.get(f"{SITE}/api/models{path}", **kwargs)
    except httpx.HTTPError as exc:
        raise LibraryUnavailable("Couldn't reach Hugging Face.") from exc
    if response.status_code in (401, 403, 404):
        return None  # a missing repository and a private one answer the same
    if response.status_code == 429:
        raise LibraryUnavailable("Hugging Face is limiting searches right now. Try again in a few minutes.")
    if response.status_code != 200:
        raise LibraryUnavailable(f"Hugging Face answered HTTP {response.status_code}.")
    try:
        return response.json()
    except ValueError as exc:
        raise LibraryUnavailable("Hugging Face answered in a way that can't be read.") from exc


async def search(query: str, *, transport: httpx.AsyncBaseTransport | None = None) -> list[dict[str, Any]]:
    """Models that can chat, most downloaded first, for some words or a link to an owner."""
    text = " ".join((query or "").split())[:200]
    if not text:
        return []
    target = hf_target(text)
    if target and target.repo:
        text = f"{target.owner}/{target.repo}"
    wanted = {"author": target.owner} if target and not target.repo else {"search": text}
    key = ("hf-search", repr(wanted).lower() if "search" in wanted else repr(wanted))
    hit = cached(key)
    if hit is not None:
        return hit
    params = [*wanted.items(), ("apps", "ollama"), ("sort", "downloads"), ("limit", str(_OWNER_LIMIT if "author" in wanted else _SEARCH_LIMIT)),
              *(("expand[]", field) for field in ("gguf", "pipeline_tag", "gated", "tags", "siblings"))]
    async with httpx.AsyncClient(verify=shared_tls(), timeout=_TIMEOUT, transport=transport) as client:
        rows = await _get(client, "", params=params)
    if rows is not None and not isinstance(rows, list):
        raise LibraryUnavailable("Hugging Face answered in a way that can't be read.")
    models = []
    for row in rows or []:
        files = [str(item.get("rfilename")) for item in row.get("siblings") or []]
        if not _can_chat(row) or _name_too_long(str(row["id"])) or not _complete(files):
            continue
        parameters = (row.get("gguf") or {}).get("total")
        sees = any(_PROJECTOR.search(path) for path in files)
        models.append({
            "name": str(row["id"]),
            "description": "",
            "badges": [badge for badge in (
                f"{_count(parameters)} parameters" if parameters else None,
                "pictures" if sees else None,
                "needs a Hugging Face login" if row.get("gated") else None,
            ) if badge],
        })
    return remember(key, models)


def _count(parameters: int) -> str:
    size, unit = (parameters / 1e9, "B") if parameters >= 1e9 else (parameters / 1e6, "M")
    return f"{size:.0f}{unit}" if size >= 10 else f"{size:.1f}".removesuffix(".0") + unit


def _name_too_long(repo: str) -> bool:
    return any(len(part) > _NAME_MAX for part in repo.split("/"))


def _complete(paths: list[str]) -> list[tuple[str, list[str]]]:
    """Each model that is all there: its file name without the ending or part number, and its files."""
    found: dict[tuple[str, int], list[str]] = {}
    for path in sorted(paths):
        if _is_gguf(path) and not _HELPER.search(path):
            split = _PART.match(path)
            key = (split["stem"], int(split["count"])) if split else (path[:-len(".gguf")], 1)
            found.setdefault(key, []).append(path)
    return [(stem, members) for (stem, count), members in found.items() if len(members) == count]


def _files(details: dict[str, Any]) -> list[File]:
    found = []
    for item in details.get("siblings") or []:
        sha256 = (item.get("lfs") or {}).get("sha256")
        if _is_gguf(str(item.get("rfilename"))) and sha256 and isinstance(item.get("size"), int):
            found.append(File(str(item["rfilename"]), item["size"], str(sha256)))
    return found


def _projector(files: list[File], stem: str) -> File | None:
    """The part that reads pictures for this version: the one saved the same way
    (``f16`` with ``f16``), else the smallest. Hugging Face picks the same for Ollama."""
    def kind(name: str) -> str:
        return re.split(r"[-./]", name.lower())[-1]

    choices = [file for file in files if _PROJECTOR.search(file.path)]
    return min(choices, key=lambda file: (
        kind(file.name[:-len(".gguf")]) != kind(stem), file.size, "bf16" in file.name.lower(), file.path,
    ), default=None)


def _label(repo: str, stem: str) -> str:
    """What sets this file apart: ``Model-7B-Q4_K_M`` in ``Model-7B-GGUF`` is ``Q4_K_M``."""
    base = re.sub(r"[-_.]gguf$", "", repo, flags=re.I)
    folder, slash, name = stem.rpartition("/")
    if name.lower().startswith(base.lower()):
        name = name[len(base):].lstrip("-_.") or name
    return name if folder.lower() in name.lower() else f"{folder}{slash}{name}"


def group(repo: str, details: dict[str, Any]) -> list[Version]:
    """One version per whole model in the repository, smallest first."""
    files = _files(details)
    parameters = (details.get("gguf") or {}).get("total") or 0
    by_path = {file.path: file for file in files}
    versions: list[Version] = []
    used: set[str] = set()
    for stem, paths in _complete(list(by_path)):
        members = [by_path[path] for path in paths]
        if sum(file.size for file in members) < parameters * _WHOLE_MODEL:
            continue
        label = _label(repo, stem)
        only = members[0]
        if len(members) == 1 and "/" not in only.path and len(only.name) <= _TAG_MAX and _TAG.match(only.name):
            tag = only.name
        else:
            tag = re.sub(r"[^A-Za-z0-9._-]+", "-", label).lstrip("-.")[:_TAG_MAX] or only.sha256[:12]
            if tag.lower() in used:
                tag = f"{tag[:_TAG_MAX - 7]}-{only.sha256[:6]}"
        used.add(tag.lower())
        versions.append(Version(tag, label, tuple(members), _projector(files, stem)))
    return sorted(versions, key=lambda version: (version.size, version.tag))


async def _details(repo: str, transport: httpx.AsyncBaseTransport | None) -> dict[str, Any]:
    hit = cached(("hf-model", repo))
    if hit is not None:
        return hit
    async with httpx.AsyncClient(verify=shared_tls(), timeout=_TIMEOUT, transport=transport) as client:
        details = await _get(client, f"/{repo}", params={"blobs": "true"})
    if details is None:
        raise LibraryNotFound(f"Hugging Face has no public model named {repo}.")
    if not isinstance(details, dict):
        raise LibraryUnavailable("Hugging Face answered in a way that can't be read.")
    return remember(("hf-model", repo), details)


def _why_not(repo: str, details: dict[str, Any], versions: list[Version]) -> str | None:
    """Why this repository can't be used, in words for the person who pasted it."""
    kind = _OTHER_KINDS.get(details.get("pipeline_tag"))
    if kind:
        return f"{repo} {kind}, so it can't chat in Ollama."
    files = [item for item in details.get("siblings") or [] if _is_gguf(str(item.get("rfilename")))]
    if not files:
        return (f"{repo} has no GGUF files, the kind Ollama runs. Search for the model's name to find a copy"
                " that has them.")
    if not _can_chat(details):
        return f"{repo} isn't made for chatting, so your bots can't use it."
    if not versions:
        return f"{repo} only has add-ons for another model, not a whole model that can chat."
    if _name_too_long(repo):
        return f"{repo} has a longer name than Ollama allows."
    return None


async def versions(raw: str, *, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, Any]:
    """The same answer :func:`.library.versions` gives, for a Hugging Face model or a link to one."""
    target = hf_target(raw)
    if not target or not target.repo:
        raise OllamaPullError(f"'{raw.strip()[:80]}' is not a Hugging Face model")
    repo = f"{target.owner}/{target.repo}"
    details = await _details(repo, transport)
    if target.revision and target.revision != details.get("sha"):
        raise LibraryNotFound(other_revision(target))
    found = group(target.repo, details)
    reason = _why_not(repo, details, found)
    if reason:
        raise LibraryNotFound(reason)
    asked = next((version.tag for version in found
                  if any(target.tag in (file.path, file.name) for file in version.files)), target.tag)
    context = (details.get("gguf") or {}).get("context_length")
    body: dict[str, Any] = {
        "name": f"{HF_HOST}/{repo}", "tag": asked,
        "versions": [{
            "tags": [version.tag], "label": version.label, "size": bytes_label(version.size),
            "size_bytes": version.size, "context_length": context if isinstance(context, int) else None,
            "input": "Text, Image" if version.projector else "Text",
        } for version in found],
    }
    if details.get("gated"):
        body["notice"] = {
            "text": "Its owner asks people to log in to Hugging Face and accept their terms before downloading."
                    f" Do that on the model's page, then {HF_ADD_KEY}",
            "url": f"{SITE}/{repo}",
        }
    return body


def needs_import(model: str) -> bool:
    """Whether BawtHub hands Ollama this model's files, because Ollama can't pull it by name."""
    target = hf_target(model)
    return bool(target and target.tag and target.tag != "latest" and not _is_gguf(target.tag))


async def plan(model: str, *, transport: httpx.AsyncBaseTransport | None = None) -> Plan:
    """The files behind a model name :func:`needs_import` is true for."""
    target = hf_target(model_name(model))
    assert target is not None and target.tag is not None
    repo = f"{target.owner}/{target.repo}"
    details = await _details(repo, transport)
    wanted = target.tag.lower()
    version = next((item for item in group(str(target.repo), details)
                    if wanted in (item.tag.lower(), item.label.lower())), None)
    if version is None:
        raise LibraryNotFound(f"{repo} on Hugging Face no longer has a version named {target.tag}.")
    return Plan(f"{SITE}/{repo}/resolve/{details.get('sha') or 'main'}", version)


__all__ = ["File", "Plan", "Version", "group", "needs_import", "plan", "search", "versions"]
