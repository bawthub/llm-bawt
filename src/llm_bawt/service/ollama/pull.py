"""Ollama's ``/api/pull``: model names, progress lines and plain errors (TASK-3715).

Closing the request makes Ollama stop the pull but keep the parts it has, so
sending the same pull again resumes. :mod:`.ollama_pulls` owns the downloads.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator
from typing import Any, NamedTuple

import httpx
from agent_bridge.shared_tls import shared_tls

#: Ollama library names: ``name``, ``namespace/name``, each with an optional ``:tag``.
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)?(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$")
_LIBRARY_URL = re.compile(r"^(?:https?://)?(?:www\.)?ollama\.com/(?:library/)?(?P<name>[^?#\s]+)$", re.I)

#: Hugging Face in the model names BawtHub gives Ollama. Ollama can't log in through the short ``hf.co``.
HF_HOST = "huggingface.co"
HF_ADD_KEY = ("add your Ollama server's key at https://huggingface.co/settings/keys. The key is the file"
              " .ollama/id_ed25519.pub on the computer Ollama runs on.")
#: A link, or the command Hugging Face offers to copy.
_HF_LINK = re.compile(
    r"^(?:ollama\s+(?:run|pull)\s+)?(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/(?P<path>[^?#\s]+)", re.I)
_HF_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_HF_NOT_MODELS = {"blog", "chat", "collections", "datasets", "docs", "join", "learn", "login", "models",
                  "organizations", "papers", "pricing", "settings", "spaces", "tasks"}


class OllamaPullError(ValueError):
    """The request can't start a pull (bad model name)."""


class OllamaPullFailed(RuntimeError):
    """The pull ended without the model; the message is written for the user."""


class OllamaCantFollow(OllamaPullFailed):
    """Ollama can't fetch the small text files some Hugging Face models carry; importing the model works."""


class HfTarget(NamedTuple):
    owner: str
    repo: str | None
    #: A version's name, or the file a link points at (with its folder).
    tag: str | None
    #: The branch or commit a link points at, unless it is the current files.
    revision: str | None = None


def hf_target(raw: str) -> HfTarget | None:
    """What a Hugging Face link or ``hf.co/owner/repo:tag`` names; None for anything else."""
    match = _HF_LINK.match((raw or "").strip())
    if not match:
        return None
    owner, *rest = [part for part in match["path"].split("/") if part] or [""]
    repo, _, tag = rest[0].partition(":") if rest else ("", "", "")
    if owner.lower() in _HF_NOT_MODELS or not _HF_PART.match(owner) or (repo and not _HF_PART.match(repo)):
        raise OllamaPullError("That Hugging Face link isn't to a model or its owner.")
    if len(rest) > 3 and rest[1] in ("blob", "resolve") and rest[-1].lower().endswith(".gguf"):
        tag = "/".join(rest[3:])
    revision = rest[2] if len(rest) > 2 and rest[1] in ("blob", "resolve", "tree") and rest[2] != "main" else None
    return HfTarget(owner, repo or None, tag or None, revision)


def other_revision(target: HfTarget) -> str:
    """Ollama only downloads a model's current files, so a link to others can't be followed."""
    return ("That link is to an older or separate copy of this model, and only the current one can be installed."
            f" To see it, paste https://huggingface.co/{target.owner}/{target.repo}")


def readable_name(model: str) -> str:
    """``huggingface.co/owner/Model-7B-GGUF:Model-7B-Q4_K_M.gguf`` as "Model 7B Q4_K_M"; other names stay."""
    try:
        target = hf_target(model)
    except OllamaPullError:
        return model
    if not target or not target.repo:
        return model
    base = re.sub(r"[-_.]gguf$", "", target.repo, flags=re.I)
    version = re.sub(r"\.gguf(?=-|$)", "", target.tag or "", flags=re.I)
    if version in ("", "latest"):
        name = base
    else:
        name = version if version.lower().startswith(base.lower()) else f"{base} {version}"
    return name.replace("-", " ")


def model_name(raw: str) -> str:
    """A pullable model name from a typed name, or an ollama.com or Hugging Face URL."""
    text = (raw or "").strip()
    target = hf_target(text)
    if target:
        tag = (target.tag or "").rsplit("/", 1)[-1]
        if not target.repo or len(text) > 300 or (tag and not re.match(r"^\w[\w.-]{0,79}$", tag, re.A)):
            raise OllamaPullError(f"'{text[:80]}' is not a Hugging Face model")
        if target.revision:
            raise OllamaPullError(other_revision(target))
        return f"{HF_HOST}/{target.owner}/{target.repo}{f':{tag}' if tag else ''}"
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
    target, name = hf_target(name), readable_name(name)
    if "newer version" in lower or "412" in lower:
        return f"{name} needs a newer Ollama. Update Ollama on the server, then try again."
    if "no space left" in lower or "not enough space" in lower:
        return f"The disk Ollama keeps its models on is full, so {name} couldn't be saved."
    if target:
        page = f"https://huggingface.co/{target.owner}/{target.repo}"
        if any(mark in lower for mark in ("restricted", "log in", "unauthorized", "invalid username", "realm host")):
            return f"{name} needs a Hugging Face login. Accept its terms at {page}, then {HF_ADD_KEY}"
        if "429" in lower or "too many requests" in lower:
            return "Hugging Face is limiting downloads right now. Try again in a few minutes."
        if any(mark in lower for mark in ("file does not exist", "not found", "not a valid quantization")):
            return f"Hugging Face no longer has {name}. See {page} for what it has now."
    if "file does not exist" in lower or "not found" in lower or "manifest unknown" in lower:
        return f"Ollama's library has no model named {name}. Check the name on ollama.com/library."
    return f"Ollama couldn't download {name}: {text or 'unknown error'}"


async def pull_lines(
    root: str,
    headers: dict[str, str],
    name: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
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
                        detail = str(line["error"])
                        kind = OllamaCantFollow if "no location header" in detail.lower() and hf_target(name) else OllamaPullFailed
                        raise kind(plain_error(detail, name))
                    if line.get("status") == "success":
                        return
                    yield line
    except httpx.HTTPError as exc:
        raise OllamaPullFailed(f"Couldn't reach Ollama at {root} ({type(exc).__name__}).") from exc
    raise OllamaPullFailed(f"Ollama stopped before {readable_name(name)} finished downloading.")
