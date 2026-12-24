"""Local model loading + lifecycle on the bridge side (TASK-276).

Owns the single-local-model-at-a-time loader that the bridge uses to turn a
model *alias* into a live ``LLMClient`` (``LlamaCppClient`` for gguf,
``VLLMClient`` for vllm or gguf-with-backend=vllm).

Local endpoints are resolved from the normalized catalog:
    GET {app_api_url}/v1/models/catalog/endpoints?model={alias}&harness=chat
The endpoint's ``serving_config`` carries repo/filename/chat-format/runtime
fields, while model/endpoint columns carry context and tool capabilities.
Results are cached for a minute, so edited model settings apply on the next
send after that; a failed refetch keeps the last known definition.

Only one local model is held in memory at a time.  Switching aliases unloads
the previous client first (freeing VRAM) before loading the new one.  Callers
must serialize model loads themselves — the bridge does this by running all
inference on a single-worker ThreadPoolExecutor.

Heavy deps (llama_cpp / vllm / torch) are imported lazily inside the client
constructors, so importing this module never requires them.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from typing import TYPE_CHECKING, Any

import httpx

from llm_bawt.utils.config import Config

if TYPE_CHECKING:
    from llm_bawt.clients.base import LLMClient

logger = logging.getLogger(__name__)


class _ModelEndpointCache:
    """Resolve a local model alias through its normalized chat endpoint."""

    LIFETIME = 60.0

    def __init__(self, app_api_url: str) -> None:
        self._app_api_url = (app_api_url or "").rstrip("/")
        #: alias -> (definition, monotonic time it was fetched)
        self._defs: dict[str, tuple[dict[str, Any], float]] = {}
        self._lock = threading.Lock()

    def _fetch(self, alias: str) -> dict[str, Any] | None:
        if not self._app_api_url:
            return None
        url = f"{self._app_api_url}/v1/models/catalog/endpoints"
        try:
            with httpx.Client(timeout=10) as client:
                resp = client.get(url, params={"model": alias, "harness": "chat"})
                resp.raise_for_status()
                rows = (resp.json() or {}).get("endpoints") or []
        except Exception as e:
            logger.warning("Model endpoint fetch failed for %s: %s", alias, e)
            return None
        if len(rows) != 1:
            if rows:
                logger.warning("Local model %s has %d chat endpoints; expected one", alias, len(rows))
            return None

        endpoint = rows[0]
        definition = dict(endpoint.get("serving_config") or {})
        engine = str(endpoint.get("engine_kind") or "").strip().lower()
        definition["type"] = "gguf" if engine == "llama-cpp" else engine
        definition["model_id"] = endpoint.get("upstream_model_id")
        definition["context_window"] = (
            endpoint.get("context_window_override")
            or endpoint.get("default_context_window")
        )
        definition["tool_support"] = (
            endpoint.get("tool_support_override")
            or endpoint.get("default_tool_support")
        )
        return {k: v for k, v in definition.items() if v is not None}

    def get(self, alias: str, *, fallback: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Return the resolved definition for *alias*, or *fallback*.

        Fetches when the cached lookup is missing or older than ``LIFETIME``.
        If the fetch fails, the last known definition is used, then *fallback*
        (e.g. the local_model_definition carried in the chat.send command).
        """
        with self._lock:
            cached = self._defs.get(alias)
            if cached is not None and time.monotonic() - cached[1] < self.LIFETIME:
                return cached[0]
            resolved = self._fetch(alias)
            if resolved:
                self._defs[alias] = (resolved, time.monotonic())
                return resolved
            if cached is not None:
                return cached[0]
        # Fetch miss — fall back to the caller-supplied definition if any.
        if fallback:
            return fallback
        return None


class LocalModelLoader:
    """Single-local-model-at-a-time loader.

    Holds at most one loaded ``LLMClient``.  Loading a different alias unloads
    the current one first (freeing VRAM).  Re-requesting the currently loaded
    alias returns the cached client, unless its definition has changed.

    Not internally thread-safe for concurrent loads — the bridge serializes
    all calls onto a single-worker executor.  A lock still guards against the
    health-server thread racing ``current_alias`` reads.
    """

    def __init__(self, config: Config, app_api_url: str = "") -> None:
        self._config = config
        self._defs = _ModelEndpointCache(app_api_url)
        self._current_alias: str | None = None
        self._current_client: "LLMClient | None" = None
        self._current_definition: dict[str, Any] | None = None
        self._lock = threading.RLock()

    @property
    def current_alias(self) -> str | None:
        return self._current_alias

    def get_client(
        self,
        alias: str,
        *,
        fallback_definition: dict[str, Any] | None = None,
    ) -> "LLMClient":
        """Return a loaded client for *alias*, loading/switching as needed.

        ``fallback_definition`` is the local model definition the app nested in
        the chat.send command (under ``local_model_definition``); used only if
        the /v1/models lookup fails.
        """
        with self._lock:
            loaded = self._current_client if self._current_alias == alias else None
            # A loaded model stands in for the caller's fallback definition.
            definition = self._defs.get(
                alias,
                fallback=self._current_definition if loaded is not None else fallback_definition,
            )
            if loaded is not None and definition == self._current_definition:
                return loaded

            if not definition:
                raise ValueError(
                    f"Local model alias '{alias}' could not be resolved against "
                    f"the app catalog and no fallback definition was provided."
                )

            # Unload the previous model before loading a new one so we never
            # hold two local models in VRAM simultaneously.
            if self._current_client is not None:
                self._unload_locked()

            client = self._build_client(alias, definition)
            self._current_alias = alias
            self._current_client = client
            self._current_definition = definition
            logger.info("Local model loaded: %s (type=%s)", alias, definition.get("type"))
            return client

    def _build_client(self, alias: str, definition: dict[str, Any]) -> "LLMClient":
        """Construct the right local client for *definition*.

        Mirrors the gguf/vllm branch logic from the app's
        ``service/core.py:_initialize_client`` (pre-TASK-276), which now lives
        here in the bridge.
        """
        model_type = str(definition.get("type") or "").strip().lower()

        if model_type == "gguf":
            from llm_bawt.gguf_handler import get_or_download_gguf_model

            repo_id = definition.get("repo_id")
            filename = definition.get("filename")
            if not repo_id or not filename:
                raise ValueError(
                    f"Missing 'repo_id' or 'filename' in GGUF definition for '{alias}'"
                )

            model_path = get_or_download_gguf_model(repo_id, filename, self._config)
            if not model_path:
                raise FileNotFoundError(
                    f"Could not download GGUF model: {repo_id}/{filename}"
                )

            backend = definition.get("backend", "llama-cpp")
            if backend == "vllm":
                from .vllm_client import VLLMClient

                return VLLMClient(
                    str(model_path),  # local GGUF path for vLLM
                    config=self._config,
                    model_definition=definition,
                )

            from .llama_cpp_client import LlamaCppClient

            chat_format = definition.get("chat_format")
            return LlamaCppClient(
                str(model_path),
                config=self._config,
                chat_format=chat_format,
                model_definition=definition,
            )

        if model_type == "vllm":
            from .vllm_client import VLLMClient

            # model_id may be a HuggingFace model id or a GGUF path.
            model_id = definition.get("model_id") or alias
            return VLLMClient(
                model_id,
                config=self._config,
                model_definition=definition,
            )

        raise ValueError(
            f"Local model '{alias}' has unsupported type '{model_type}'. "
            f"Supported: gguf, vllm."
        )

    def unload(self) -> bool:
        """Unload the current model (if any). Returns True if one was unloaded."""
        with self._lock:
            return self._unload_locked()

    def _unload_locked(self) -> bool:
        if self._current_client is None:
            return False
        previous = self._current_alias
        logger.info("Unloading local model: %s", previous)
        client = self._current_client
        self._current_client = None
        self._current_alias = None
        self._current_definition = None
        try:
            unload = getattr(client, "unload", None)
            if callable(unload):
                unload()
        except Exception as e:
            logger.warning("Error during client unload: %s", e)
        del client
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass
        except Exception as e:
            logger.debug("Could not clear CUDA cache: %s", e)
        logger.info("Local model unloaded: %s", previous)
        return True
