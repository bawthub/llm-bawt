"""Choose an Ollama model's context size (TASK-3744).

Ollama serves every model at one server-wide window unless the model itself
carries ``num_ctx``, and neither chat surface accepts a window per request. So
a chosen size is a second model made from the first with ``num_ctx`` set; it
shares the first one's files.

Whether a size fits is found by loading it. Ollama doesn't report the GPU's
total, and the size it does report can be wrong (a model with a draft model
reports only the draft), so the caller also gets the reply speed: a model that
spills into regular memory answers several times slower.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from .routes import _tagged

#: A cold load reads the whole model from disk.
LOAD_TIMEOUT = 240.0
_TRIAL_TOKENS = 32
_TRIAL_PROMPT = "Count from one to fifty in words."
#: A shorter prompt is read too quickly to say how fast.
_READ_SAMPLE = 500
#: A reported size below this share of the model's file is not the whole model.
_PLAUSIBLE_SHARE = 0.4
_SIZE_SUFFIX = re.compile(r"-\d+[km]$", re.I)


class OllamaContextError(RuntimeError):
    """Written for the user."""


def size_label(tokens: int) -> str:
    if tokens % (1024 * 1024) == 0:
        return f"{tokens // (1024 * 1024)}m"
    return f"{tokens // 1024}k" if tokens % 1024 == 0 else str(tokens)


def sized_name(model: str, tokens: int) -> str:
    """``name:tag`` -> ``name:tag-256k``; an earlier size suffix is replaced."""
    head, slash, last = model.rpartition("/")
    name, _, tag = last.partition(":")
    label = size_label(tokens)
    tag = "" if tag in ("", "latest") else _SIZE_SUFFIX.sub("", tag)
    return f"{head}{slash}{name}:{f'{tag}-{label}' if tag else label}"


def _post(root: str, headers: dict[str, str], path: str, body: dict[str, Any], timeout: float) -> httpx.Response:
    try:
        return httpx.post(f"{root}{path}", json=body, headers=headers, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise OllamaContextError("Ollama took too long to answer.") from exc
    except httpx.HTTPError as exc:
        raise OllamaContextError(f"Couldn't reach Ollama at {root}.") from exc


def _json(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _models(root: str, headers: dict[str, str], path: str) -> list[dict[str, Any]]:
    try:
        response = httpx.get(f"{root}{path}", headers=headers, timeout=10.0)
        response.raise_for_status()
        return [item for item in _json(response).get("models") or [] if isinstance(item, dict)]
    except httpx.HTTPError:
        return []


def _size_of(models: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next((item for item in models if _tagged(str(item.get("name") or "")) == _tagged(name)), {})


def try_size(
    root: str, headers: dict[str, str], model: str, tokens: int, *, prompt: str = _TRIAL_PROMPT,
) -> dict[str, Any]:
    """Load ``model`` at ``tokens`` and report ``{loaded, bytes, spilled, cpu, speed, read_speed}``.

    ``bytes``, ``speed`` and ``read_speed`` (tokens written and read per second)
    are None when unknown; reading needs a long ``prompt`` to be measured.
    ``cpu`` means none of the model is on a GPU; None means Ollama's answer
    doesn't say, so nothing may be claimed about the GPU either way.
    """
    load = {"model": model, "stream": False, "keep_alive": "30s",
            "options": {"num_ctx": tokens, "num_predict": _TRIAL_TOKENS, "temperature": 0}}
    response = _post(root, headers, "/api/generate", {**load, "prompt": prompt}, LOAD_TIMEOUT)
    if response.status_code == 404:
        raise OllamaContextError(f"{model} is no longer on this Ollama server.")
    body = _json(response)
    if 400 <= response.status_code < 500:
        raise OllamaContextError(f"Ollama refused to run {model} (HTTP {response.status_code}).")
    if response.is_error or body.get("error"):
        # Too big to load at all is an answer, not a failure.
        return {"loaded": False, "bytes": None, "spilled": True, "cpu": False, "speed": None, "read_speed": None}
    count, duration = body.get("eval_count"), body.get("eval_duration")
    speed = count / duration * 1e9 if count and duration else None
    read, reading = body.get("prompt_eval_count") or 0, body.get("prompt_eval_duration")
    running = _size_of(_models(root, headers, "/api/ps"), model)
    if not running:
        # A request that waited behind this one took the model's place before it could be
        # measured. Without a prompt Ollama only loads the model (TASK-4876).
        _post(root, headers, "/api/generate", load, LOAD_TIMEOUT)
        running = _size_of(_models(root, headers, "/api/ps"), model)
    size, on_gpu = running.get("size"), running.get("size_vram")
    known = isinstance(size, int) and size > 0
    file_size = _size_of(_models(root, headers, "/api/tags"), model).get("size")
    plausible = known and isinstance(file_size, int) and size >= file_size * _PLAUSIBLE_SHARE
    # Zero GPU memory says "no GPU" unless the reading is known to cover only part of the model.
    partial = known and isinstance(file_size, int) and not plausible
    cpu = None if not known or not isinstance(on_gpu, int) or (on_gpu == 0 and partial) else on_gpu == 0
    return {
        "loaded": True,
        "bytes": size if plausible else None,
        "spilled": cpu is not None and on_gpu < size,
        "cpu": cpu,
        "speed": round(speed, 1) if speed else None,
        "read_speed": round(read / reading * 1e9, 1) if read >= _READ_SAMPLE and reading else None,
    }


def window_of(root: str, headers: dict[str, str], model: str) -> int | None:
    """The model's own ``num_ctx``, 0 when it sets none, None when there is no such model."""
    response = _post(root, headers, "/api/show", {"model": model}, 15.0)
    if response.status_code == 404:
        return None
    if response.is_error:
        raise OllamaContextError(f"Ollama couldn't read {model} (HTTP {response.status_code}).")
    for line in str(_json(response).get("parameters") or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "num_ctx" and parts[1].isdigit():
            return int(parts[1])
    return 0


def set_size(root: str, headers: dict[str, str], model: str, tokens: int) -> str:
    """The name of ``model`` served at ``tokens``, made on the server when needed."""
    current = window_of(root, headers, model)
    if current is None:
        raise OllamaContextError(f"{model} is no longer on this Ollama server.")
    if current == tokens:
        return model
    name = sized_name(model, tokens)
    existing = window_of(root, headers, name)
    if existing == tokens:
        return name
    if existing is not None:
        # Someone else's model; never overwrite it.
        raise OllamaContextError(f"{name} already exists on this Ollama server with a different context size.")
    response = _post(root, headers, "/api/create", {
        "model": name, "from": model, "parameters": {"num_ctx": tokens}, "stream": False,
    }, LOAD_TIMEOUT)
    body = _json(response)
    if response.is_error or body.get("error"):
        raise OllamaContextError(f"Ollama couldn't set the context size: {body.get('error') or f'HTTP {response.status_code}'}")
    return name
