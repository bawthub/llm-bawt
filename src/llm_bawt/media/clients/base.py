"""Abstract base class for media generation clients."""

from __future__ import annotations

import abc
import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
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
        from ...providers.api_key import resolve_api_key  # noqa: PLC0415 — keep media imports light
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


@dataclass(frozen=True)
class ListedModel:
    """One model as the provider's own list describes it. None: the list doesn't say."""

    model_id: str
    display_name: str | None = None
    aliases: tuple[str, ...] = ()
    image_input: bool | None = None
    #: USD for one picture at the provider's standard settings.
    price_usd: float | None = None
    shutdown_date: date | None = None


#: Error codes for a prompt or photo the provider's safety check blocked.
SAFETY_CODES = frozenset({"moderation_blocked", "content_policy_violation"})


def _refusal(error: httpx.HTTPStatusError) -> dict:
    """The provider's error as ``{"code", "message"}``; xAI sends only the words."""
    try:
        body = error.response.json()
    except (ValueError, httpx.ResponseNotRead):
        return {}
    said = body.get("error") if isinstance(body, dict) else None
    return said if isinstance(said, dict) else {"message": said}


def blocked_by_safety(error: httpx.HTTPStatusError) -> bool:
    code = _refusal(error).get("code")
    return isinstance(code, str) and code in SAFETY_CODES


def provider_reason(error: Exception, *, quote: bool = False) -> str:
    """Why a provider call failed, in our own words.

    ``quote`` adds the provider's when it refused the request itself, so a bot
    can fix its prompt. Text about the API key is never quoted: it can repeat
    part of the key.
    """
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        said = _refusal(error).get("message") if quote and status in (400, 422) else None
        if isinstance(said, str) and said.strip() and "key" not in said.lower():
            return f"the provider refused it ({status}): {said.strip()[:300]}"
        if status == 401:
            why = "the provider refused the API key"
        elif blocked_by_safety(error):
            why = "the provider's safety check blocked it"
        elif status == 403:
            why = "this API key isn't allowed to use it"
        elif status in (404, 410):
            why = "the provider doesn't offer it to this API key"
        elif status in (402, 429):
            why = "the account is over its limit or out of credit"
        elif status >= 500:
            why = "the provider had a problem"
        else:
            why = "the provider didn't accept the request"
        return f"{why} (error {status})"
    if isinstance(error, (httpx.TimeoutException, TimeoutError)):
        return "the provider didn't answer in time"
    if isinstance(error, httpx.HTTPError):
        return "the provider couldn't be reached"
    return str(error)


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
    async def list_models(self, media_type: str) -> list[ListedModel]:
        """The models this key can use for ``media_type``, as the provider lists them now.

        A provider whose list doesn't say what a model makes returns all of them
        and sets ``list_names_kinds=False`` in its capabilities.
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
