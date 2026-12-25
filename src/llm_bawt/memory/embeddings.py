"""Text embeddings from the local-model-bridge /embed API.

Callers: the avatar animation classifier (``service/animation_classifier.py``),
the startup warmup and the status page. The model runs in the bridge, so this
process loads none.

One persistent httpx client is reused, the connect timeout is short, retries
are bounded, and a lasting failure returns ``None`` instead of raising.
"""

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Literal

import httpx


@dataclass(frozen=True)
class EmbedOutcome:
    vectors: list[list[float]] | None
    failure: Literal["transient", "permanent"] | None = None


logger = logging.getLogger(__name__)

# all-MiniLM-L6-v2; a reply of another size is refused as malformed.
EMBED_DIM = 384

# Base URL of the bridge embed API. Default matches the compose service name.
LOCAL_MODEL_EMBED_URL = os.getenv(
    "LOCAL_MODEL_EMBED_URL", "http://local-model-bridge:8684"
).rstrip("/")

# Bounded retry for transient failures on the hot path.
_MAX_ATTEMPTS = 2
# Throttle outage logging to once per window so a bridge outage doesn't spam a
# line on every call.
_OUTAGE_LOG_WINDOW_S = 60.0

_client: httpx.Client | None = None
_client_lock = threading.Lock()
_last_outage_log = 0.0


def _get_client() -> httpx.Client:
    """Lazily build and cache a persistent httpx client (thread-safe)."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = httpx.Client(
                    base_url=LOCAL_MODEL_EMBED_URL,
                    timeout=httpx.Timeout(connect=2.0, read=30.0, write=10.0, pool=2.0),
                )
    return _client


def _log_outage(msg: str) -> None:
    """Log an embed outage at most once per window."""
    global _last_outage_log
    now = time.monotonic()
    if now - _last_outage_log >= _OUTAGE_LOG_WINDOW_S:
        _last_outage_log = now
        logger.warning(msg)


def embeddings_ready() -> bool:
    """Can the embed service serve right now? For status pages.

    Reads the bridge's ``/health`` (200 only once its model is loaded), so it
    never loads a model, and gives up quickly when the bridge is down.
    """
    try:
        return _get_client().get("/health", timeout=1.0).status_code == 200
    except Exception as exc:  # noqa: BLE001 - status must render without the bridge
        logger.debug("embed health check failed: %s", exc)
        return False


def embed_with_status(texts: list[str], model_name: str) -> EmbedOutcome:
    """Expose permanent 4xx separately from temporary bridge failures."""
    payload = {"texts": texts, "model": model_name}
    last_err: Exception | str | None = None
    failure: Literal["transient", "permanent"] = "transient"

    for _ in range(_MAX_ATTEMPTS):
        try:
            resp = _get_client().post("/embed", json=payload)
        except httpx.RequestError as exc:
            last_err = exc
            continue
        except Exception as exc:
            # Preserve the hot-path contract: closed clients, invalid URL
            # configuration, etc. degrade, never a 500.
            last_err = exc
            break

        if resp.status_code == 200:
            try:
                embeddings = resp.json().get("embeddings")
            except (ValueError, AttributeError, TypeError):
                embeddings = None
            if isinstance(embeddings, list) and len(embeddings) == len(texts) and all(
                isinstance(vector, list) and len(vector) == EMBED_DIM
                and all(isinstance(value, (int, float)) for value in vector)
                for vector in embeddings
            ):
                return EmbedOutcome(embeddings)
            last_err = "malformed /embed response"
            break

        if 400 <= resp.status_code < 500 and resp.status_code not in (408, 429):
            last_err = f"/embed HTTP {resp.status_code}"
            failure = "permanent"
            break
        last_err = f"/embed HTTP {resp.status_code}"

    if failure == "permanent":
        _log_outage(f"Embedding request rejected by {LOCAL_MODEL_EMBED_URL} ({last_err})")
    else:
        _log_outage(
            f"Embedding service unavailable at {LOCAL_MODEL_EMBED_URL} "
            f"({last_err}); callers go without embeddings until it recovers"
        )
    return EmbedOutcome(None, failure)


def _embed(texts: list[str], model_name: str) -> list[list[float]] | None:
    """Compatibility for callers that degrade to None on any embed failure."""
    return embed_with_status(texts, model_name).vectors


def generate_embedding(
    text: str, model_name: str = "all-MiniLM-L6-v2", verbose: bool = False
) -> list[float] | None:
    """Generate an embedding vector for the given text.

    Args:
        text: Text to embed
        model_name: Sentence-transformers model name (served by the bridge)
        verbose: Accepted for signature compatibility; unused

    Returns:
        List of floats representing the embedding, or None on failure
    """
    if not text or text.isspace():
        return None

    result = _embed([text], model_name)
    if not result:
        return None
    return result[0]


def generate_embeddings_batch(
    texts: list[str], model_name: str = "all-MiniLM-L6-v2", verbose: bool = False
) -> list[list[float] | None]:
    """Generate embeddings for multiple texts efficiently.

    Args:
        texts: List of texts to embed
        model_name: Sentence-transformers model name (served by the bridge)
        verbose: Accepted for signature compatibility; unused

    Returns:
        List of embeddings (or None for failed/empty items)
    """
    if not texts:
        return []

    # Filter out empty texts, keeping track of original indices so the result
    # lines up 1:1 with the input (None for skipped/empty entries).
    valid_indices: list[int] = []
    valid_texts: list[str] = []
    for i, text in enumerate(texts):
        if text and not text.isspace():
            valid_indices.append(i)
            valid_texts.append(text)

    if not valid_texts:
        return [None] * len(texts)

    embeddings = _embed(valid_texts, model_name)
    if embeddings is None:
        return [None] * len(texts)

    result: list[list[float] | None] = [None] * len(texts)
    for i, emb in zip(valid_indices, embeddings):
        result[i] = emb
    return result
