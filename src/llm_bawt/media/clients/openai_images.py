"""OpenAI Images API media client."""

from __future__ import annotations

import asyncio
import base64
import logging
from dataclasses import dataclass
from datetime import date
from urllib.parse import unquote_to_bytes

import httpx
from agent_bridge.shared_tls import shared_tls

from .base import GenerationResult, ListedModel, MediaClient, resolve_media_api_key
from llm_bawt.settings_locations import MODELS_SETTINGS
from llm_bawt.utils.public_http import UNCOMPRESSED, async_public_transport, refuse_compressed

logger = logging.getLogger(__name__)

OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT = 180.0
# Reference images are fetched without provider credentials (TASK-2263).
SOURCE_IMAGE_MAX_BYTES = 25 * 1024 * 1024
SOURCE_IMAGE_TIMEOUT = httpx.Timeout(30.0, connect=10.0)


def _token_rates(model: str) -> dict | None:
    """The library's rates for a model. OpenAI returns token counts, never a dollar cost.

    None leaves the picture unpriced rather than guessed: OpenAI's model list has
    no prices, and no rate is published for text output.
    """
    from ..models import MediaModelStore  # noqa: PLC0415 - the library imports the clients

    try:
        return MediaModelStore().token_rates("openai", model)
    except Exception:  # noqa: BLE001 - bookkeeping must not lose a picture that was paid for
        logger.exception("Could not read the rates for %s", model)
        return None


@dataclass(frozen=True)
class _SourceImage:
    data: bytes
    mime_type: str
    filename: str


class OpenAIImageClient(MediaClient):
    """OpenAI image generation/edit client using the official HTTP API."""

    def __init__(self, api_key: str | None = None, base_url: str = OPENAI_BASE_URL, config=None):
        # The stored OpenAI API connection first, then OPENAI_API_KEY (TASK-1612).
        self.api_key = resolve_media_api_key(config, "openai-api", ("OPENAI_API_KEY",), explicit=api_key)
        self.base_url = base_url.rstrip("/")
        if not self.api_key:
            logger.warning(f"OpenAIImageClient: no OpenAI API key; connect OpenAI API in {MODELS_SETTINGS}.")
        self._client = httpx.AsyncClient(
            verify=shared_tls(),
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=httpx.Timeout(DEFAULT_TIMEOUT, connect=10.0),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def generate(
        self,
        prompt: str,
        media_type: str,
        model: str,
        *,
        source_image: str | None = None,
        aspect_ratio: str = "1:1",
        duration: float = 5,
        resolution: str = "1k",
        num_outputs: int = 1,
    ) -> GenerationResult:
        if media_type != "image":
            raise ValueError("OpenAIImageClient supports image generation only")
        if not self.api_key:
            raise RuntimeError(f"An OpenAI API key is required for the openai image provider (connect OpenAI API in {MODELS_SETTINGS})")

        size = self._image_size(aspect_ratio, resolution)
        common = {
            "model": model,
            "prompt": prompt,
            "n": max(1, int(num_outputs or 1)),
            "size": size,
        }

        if source_image:
            source = await self._resolve_source_image(source_image)
            response = await self._client.post(
                "/images/edits",
                data={key: str(value) for key, value in common.items()},
                files={"image": (source.filename, source.data, source.mime_type)},
            )
        else:
            response = await self._client.post("/images/generations", json=common)

        if response.status_code >= 400:
            logger.error(
                "OpenAI image generation failed: status=%s body=%s",
                response.status_code,
                response.text[:500],
            )
        await self.record_spend("openai-api", model, response, pricing=await asyncio.to_thread(_token_rates, model))
        response.raise_for_status()
        payload = response.json()
        items = payload.get("data") or []
        if not items:
            return GenerationResult(
                provider_job_id="",
                status="failed",
                error="OpenAI image response contained no outputs",
            )

        urls: list[str] = []
        revised_prompt: str | None = None
        for item in items:
            revised_prompt = revised_prompt or item.get("revised_prompt")
            if item.get("b64_json"):
                urls.append(f"data:image/png;base64,{item['b64_json']}")
            elif item.get("url"):
                urls.append(item["url"])
        if not urls:
            return GenerationResult(
                provider_job_id="",
                status="failed",
                error="OpenAI image response contained neither image bytes nor URLs",
            )

        return GenerationResult(
            provider_job_id=payload.get("id", ""),
            status="completed",
            progress=100,
            media_url=urls[0],
            revised_prompt=revised_prompt,
            extra={"urls": urls, "size": size},
        )

    async def list_models(self, media_type: str) -> list[ListedModel]:
        """Every model the key can use: OpenAI's list doesn't say which ones make pictures."""
        del media_type
        response = await self._client.get("/models")
        response.raise_for_status()
        return [ListedModel(model_id=row["id"], shutdown_date=self._date(row.get("shutdown_date")))
                for row in sorted(response.json().get("data") or [], key=lambda row: row["id"])]

    @staticmethod
    def _date(value: object) -> date | None:
        try:
            return date.fromisoformat(str(value)[:10]) if value else None
        except ValueError:
            return None

    async def poll_status(self, provider_job_id: str) -> GenerationResult:
        raise ValueError("OpenAI image generation is synchronous and cannot be polled")

    async def download(self, media_url: str) -> bytes:
        if media_url.startswith("data:"):
            return self._decode_data_url(media_url).data
        async with httpx.AsyncClient(verify=shared_tls(), timeout=httpx.Timeout(120.0, connect=10.0)) as client:
            response = await client.get(media_url)
            response.raise_for_status()
            return response.content

    @staticmethod
    def _image_size(aspect_ratio: str, resolution: str) -> str:
        """Map generic aspect/resolution inputs onto GPT Image supported sizes."""
        del resolution  # GPT Image's stable API currently exposes 1k dimension presets.
        if aspect_ratio in {"2:3", "3:4", "9:16"}:
            return "1024x1536"
        if aspect_ratio in {"3:2", "4:3", "16:9"}:
            return "1536x1024"
        return "1024x1024"

    async def _resolve_source_image(self, source_image: str) -> _SourceImage:
        if source_image.startswith("data:"):
            return self._decode_data_url(source_image)
        if httpx.URL(source_image).scheme not in {"http", "https"}:
            raise ValueError("source_image must be a data: URL or an absolute http(s) URL")
        # A separate client with no provider auth or default headers, so the
        # API key never reaches the reference host; redirects are not followed.
        # Public hosts only, so a picture can't be read off the home network.
        async with httpx.AsyncClient(
            transport=async_public_transport(), headers=UNCOMPRESSED,
            timeout=SOURCE_IMAGE_TIMEOUT, follow_redirects=False
        ) as client:
            async with client.stream("GET", source_image) as response:
                response.raise_for_status()
                refuse_compressed(response)
                declared = response.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > SOURCE_IMAGE_MAX_BYTES:
                    raise ValueError("source_image is larger than the reference image limit")
                chunks: list[bytes] = []
                size = 0
                async for chunk in response.aiter_raw():
                    size += len(chunk)
                    if size > SOURCE_IMAGE_MAX_BYTES:
                        raise ValueError("source_image is larger than the reference image limit")
                    chunks.append(chunk)
                mime = response.headers.get("content-type", "image/png").split(";", 1)[0]
        return _SourceImage(b"".join(chunks), mime, self._filename_for_mime(mime))

    @staticmethod
    def _decode_data_url(data_url: str) -> _SourceImage:
        header, encoded = data_url.split(",", 1)
        mime = header[5:].split(";", 1)[0] or "image/png"
        raw = base64.b64decode(encoded) if ";base64" in header else unquote_to_bytes(encoded)
        return _SourceImage(raw, mime, OpenAIImageClient._filename_for_mime(mime))

    @staticmethod
    def _filename_for_mime(mime: str) -> str:
        extension = {
            "image/jpeg": "jpg",
            "image/webp": "webp",
            "image/gif": "gif",
        }.get(mime, "png")
        return f"reference.{extension}"
