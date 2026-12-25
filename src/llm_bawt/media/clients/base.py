"""Abstract base class for media generation clients."""

from __future__ import annotations

import abc
import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

import httpx

from ...utils.error_text import note_fallback

logger = logging.getLogger(__name__)


def resolve_media_api_key(
    config,
    provider_id: str,
    env_vars: Sequence[str],
    *,
    explicit: str | None = None,
    config_attr: str | None = None,
) -> str:
    """A media key using the LLM clients' credential resolution policy.

    Explicit keys win; OpenAI/xAI otherwise require their stored connection.
    Returns ``""`` when no key is found or credential resolution fails.
    """
    if explicit:
        return explicit
    try:
        from ...service.providers.api_key import resolve_api_key  # noqa: PLC0415 — keep media imports light
        from ...utils.config import Config  # noqa: PLC0415

        key = resolve_api_key(
            config if config is not None else Config(),
            provider_id,
            env_vars=env_vars,
            config_attr=config_attr,
        ) or ""
        note_fallback(f"the {provider_id} media key", None)
        return key
    except Exception as error:  # noqa: BLE001 — media remains unconfigured if lookup fails
        note_fallback(f"the {provider_id} media key", error)
        return ""


@dataclass
class GenerationResult:
    """Result returned by a media generation client."""

    provider_job_id: str
    status: str  # "pending", "processing", "completed", "failed"
    progress: int = 0  # 0-100
    media_url: Optional[str] = None  # Temporary URL to download completed media
    revised_prompt: Optional[str] = None
    error: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    actual_duration: Optional[float] = None
    extra: dict = field(default_factory=dict)  # Provider-specific metadata


class MediaClient(abc.ABC):
    """Abstract base class for provider-specific media generation clients.

    Each provider (xAI, OpenAI, Stability, etc.) implements this interface
    to provide a unified media generation API.
    """

    async def record_spend(
        self,
        access_path: str,
        model: str,
        response: httpx.Response,
        *,
        pricing: dict | None = None,
        job_id: str | None = None,
    ) -> None:
        """Charge one provider answer to that key's balance (TASK-4128).

        Call it exactly once per billed answer, before judging the answer: the
        provider bills whatever it reports usage for, even if we reject the
        output. Finished media without usage is counted as unpriced; a failure
        without usage cost nothing. ``job_id`` makes a repeated poll charge
        once. Never raises: bookkeeping must not lose a picture that was paid for.
        """
        try:
            payload = response.json()
        except ValueError:
            return
        if not isinstance(payload, dict):
            return
        usage = payload.get("usage")
        finished = response.is_success and bool(payload.get("data") or payload.get("video"))
        if not usage and not finished:
            return
        logger.info("Media spend: path=%s model=%s usage=%s", access_path, model, usage)
        try:
            from ...service.usage.background_spend import BackgroundSpendRecorder  # noqa: PLC0415 — keep media imports light

            recorder = BackgroundSpendRecorder(
                {"access_path": access_path, "model_id": model, "pricing": pricing})
            await asyncio.to_thread(recorder, {"id": job_id or payload.get("id"), "usage": usage})
        except Exception:  # noqa: BLE001
            logger.exception("Could not record media spend on %s (%s)", access_path, model)

    @abc.abstractmethod
    async def generate(
        self,
        prompt: str,
        media_type: str,
        model: str,
        *,
        source_image: str | None = None,
        aspect_ratio: str = "16:9",
        duration: float = 5,
        resolution: str = "720p",
        num_outputs: int = 1,
    ) -> GenerationResult:
        """Submit a media generation request.

        Args:
            prompt: Text prompt for generation.
            media_type: 'video' or 'image'.
            model: Model identifier.
            source_image: Optional base64 data URI or URL for image-to-video.
            aspect_ratio: Desired aspect ratio.
            duration: Duration in seconds (video only).
            resolution: Desired resolution.
            num_outputs: Number of outputs (image only).

        Returns:
            GenerationResult with at least provider_job_id and status.
        """
        ...

    @abc.abstractmethod
    async def poll_status(self, provider_job_id: str) -> GenerationResult:
        """Check the status of a previously submitted generation job.

        Args:
            provider_job_id: The job ID returned by generate().

        Returns:
            Updated GenerationResult.
        """
        ...

    @abc.abstractmethod
    async def download(self, media_url: str) -> bytes:
        """Download completed media from a URL or provider data URI."""
        ...

    @abc.abstractmethod
    async def close(self) -> None:
        """Close provider-owned network resources."""
        ...
