"""Image captions from the background job model (TASK-3815).

Used by :mod:`captioner`. It is the model
summaries and titles already use, never another connection: an owner who runs
jobs on a local model has not agreed to send images to a cloud one. Calls go
through the job client, so usage, cost and the ``image_captions`` health row
work as for every other job.

A model of unknown ability is first shown a number to read. Some servers drop
an image they can't use without an error, and the model then invents a caption.
"""

from __future__ import annotations

import asyncio
import io
import logging
from typing import Any
from ..prompt_text import prompt_text

log = logging.getLogger(__name__)

JOB = "image_captions"
TIMEOUT_SECONDS = 90.0
#: Room for models that think first; a caption itself is about 30 tokens.
MAX_TOKENS = 1024
_CHECK_NUMBER = "7294"
#: Rejections about the account or the moment, not about the image.
_NOT_ABOUT_IMAGES = {401, 402, 403, 408, 409, 429}

#: Model ref -> whether it read the check image. Per process.
_reads_images: dict[str, bool] = {}


def _ask(client: Any, prompt_key: str, data_url: str) -> str:
    """Blocking: reads the prompt from the database, then waits for the model."""
    from ..models.message import Message

    message = Message(role="user", content=prompt_text(prompt_key),
                      content_parts=[{"type": "image_url", "image_url": {"url": data_url}}])
    reply = client.query_bounded([message], timeout_seconds=TIMEOUT_SECONDS, max_tokens=MAX_TOKENS)
    reply = str(reply or "").strip()
    if reply.startswith("ERROR:"):
        raise RuntimeError("caption model returned an error")
    return reply


def _check_image() -> str:
    from PIL import Image, ImageDraw, ImageFont

    from .captioner import to_jpeg_data_url

    image = Image.new("RGB", (400, 200), "white")
    ImageDraw.Draw(image).text((60, 40), _CHECK_NUMBER, fill="black", font=ImageFont.load_default(size=110))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return to_jpeg_data_url(buffer.getvalue())


def _ask_check(client: Any) -> str:
    return _ask(client, "media.vision_check", _check_image())


def _known(config: Any, ref: str) -> bool | None:
    from ..inter_bot_images import endpoint_accepts_images

    try:
        return endpoint_accepts_images(config.ensure_model_catalog().resolve_endpoint(ref, harness="background"))
    except Exception:
        return None


def _can_read(config: Any, client: Any, ref: str) -> bool | None:
    """Whether ``ref`` reads images; None when it could not be asked just now."""
    known = _known(config, ref)
    if known is not None:
        return known
    if ref not in _reads_images:
        try:
            reply = _ask_check(client)
        except Exception as error:
            status = getattr(error, "status_code", None)
            if not isinstance(status, int) or not 400 <= status < 500 or status in _NOT_ABOUT_IMAGES:
                log.info("captioner: could not check whether %s reads images (%s)", ref, type(error).__name__)
                return None
            reply = ""
        _reads_images[ref] = _CHECK_NUMBER in reply
        log.info("captioner: %s %s images", ref, "reads" if _reads_images[ref] else "does not read")
    return _reads_images[ref]


def model_describer(service: Any) -> tuple[Any, Any] | None:
    """Async ``(describe(data_url), answers())`` on the background job model, or None when it can't caption."""
    from ..service.maintenance_health import maintenance_health
    from .captioner import clean_caption

    client, ref = service._get_background_client(job=JOB)
    if client is None or not ref:
        return None  # the job client already put the reason on the health row
    able = _can_read(service.config, client, ref)
    if able is False:
        maintenance_health().record_unconfigured(
            JOB, f"the background job model ({ref}) can't read images, so bots won't remember what past "
                 "images showed. Pick a model that reads images as the default job model")
    if not able:
        return None

    async def describe(data_url: str) -> str:
        return clean_caption(await asyncio.to_thread(_ask, client, "media.caption", data_url))

    async def answers() -> bool:
        """Whether the model replies to the check image now. No: the provider is down or over its limit."""
        try:
            return bool(await asyncio.to_thread(_ask_check, client))
        except Exception:
            return False

    return describe, answers
