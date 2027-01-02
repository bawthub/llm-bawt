"""Pictures a tool returned, shown to a chat bot's model (TASK-3956).

A tool result is text everywhere: events, logs, history. Its pictures travel
beside it on the ``ToolCall`` and reach the model as one user message right
after the round's results, because chat completions allow only text in a tool
message. Every client already turns ``image_url`` parts into its own form.
That message lives only in the running turn, so no base64 is stored. The next
few turns get the newest picture again from the media store
(:func:`past_picture`); for the rest :func:`past_result` says there was one.
Without them a bot decides it made up what it saw (TASK-5194).
"""
from __future__ import annotations

import base64
import binascii
import logging
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Iterator, Sequence
from ..prompts.text import prompt_text

if TYPE_CHECKING:
    from ..models.message import Message

logger = logging.getLogger(__name__)

#: Most pictures shown from one round of calls.
MAX_ROUND_IMAGES = 8
#: Larger pictures are scaled down before they go to the model.
MAX_PASS_BYTES = 1024 * 1024
#: How a provider says it won't take a picture. One phrase must name the image
#: itself as unsupported or unreadable: an error that merely mentions images
#: (context length, another parameter, an outage) must surface as it is.
#: llama.cpp sends its "image input is not supported" as a 500.
_REFUSAL_STATUSES = frozenset({400, 404, 415, 422, 500})
_IMAGE = r"[`'\"]?(?:images?|image_url|vision|multimodal)\b[`'\"]?"
_INPUT = r"(?: (?:inputs?|content|parts?|urls?|types?|messages?|data))*"
#: Ends the phrase, so "image generation" or "image tokens" is not the image itself.
_END = r"(?! (?!(?:and|or|for|in|with|on|at|by|via|yet)\b)\w)"
_REFUSAL = re.compile("|".join((
    rf"{_IMAGE}{_INPUT} (?:is|are) (?:not |only |un)(?:currently )?support",
    rf"(?:not|n't|that) support (?:any |the )?{_IMAGE}{_INPUT}{_END}",
    rf"unsupported {_IMAGE}{_INPUT}{_END}",
    rf"unknown variant {_IMAGE}",
    rf"(?:invalid|malformed|not (?:represent )?a valid) {_IMAGE}{_INPUT}{_END}",
    rf"(?:not|n't|unable to|failed to) (?:process|decode|read) (?:the |your )?{_IMAGE}{_INPUT}{_END}",
)), re.I)


def _data_urls(block: Any) -> list[str]:
    """An MCP image block as data URLs the model can take: several for a long picture, none if unreadable."""
    from ..media.asset_kinds import IMAGE_MIME_TYPES, VARIANT_MIME, model_image, normalize_mime
    from ..media.tall_pictures import picture_parts

    mime = normalize_mime(getattr(block, "mime_type", None) or getattr(block, "mimeType", None))
    try:
        data = base64.b64decode(block.data, validate=True)
        parts = picture_parts(data, limit=MAX_ROUND_IMAGES)
        if parts:
            return [_url(part, VARIANT_MIME) for part in parts.pictures]
        if mime not in IMAGE_MIME_TYPES or len(data) > MAX_PASS_BYTES:
            data, mime = model_image(data), VARIANT_MIME
    except (binascii.Error, TypeError, ValueError) as error:
        logger.warning("Tool result picture not readable: %s", type(error).__name__)
        return []
    return [_url(data, mime)]


def _url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def take_images(result: Any, images: list[str] | None) -> str:
    """Add an MCP result's pictures to ``images``; returns a note when some can't be shown."""
    blocks = [b for b in getattr(result, "content", None) or [] if getattr(b, "type", None) == "image"]
    if images is None or not blocks:
        return ""
    shown = [_data_urls(block) for block in blocks]
    images.extend(url for urls in shown for url in urls)
    lost = shown.count([])
    return f"[{lost} picture(s) in this result could not be read]" if lost else ""


def past_result(text: str, pictures: int | None) -> str:
    """A result as later turns keep it: it says when pictures came with it."""
    return f"{text}\n{prompt_text('tools.pictures_past', variables={'count': pictures})}" if pictures else text


def _model_reads_images(definition: dict[str, Any] | None) -> bool | None:
    from ..delivery.images import definition_accepts_images

    return definition_accepts_images(definition or {})


def _notice(names: str, why: str) -> str:
    return prompt_text("tools.pictures_hidden", variables={"tools": names, "reason": why})


def images_message(calls: Sequence[Any], definition: dict[str, Any] | None) -> "Message | None":
    """The message that shows a round's pictures, or says why it can't; None without any."""
    from ..models.message import Message

    with_images = [rc for rc in calls if rc.call.images]
    if not with_images:
        return None
    names = ", ".join(dict.fromkeys(rc.name for rc in with_images))
    if _model_reads_images(definition) is False:
        return Message(role="user", content=_notice(names, "this model can't read images"))
    urls = [url for rc in with_images for url in rc.call.images]
    shown = urls[:MAX_ROUND_IMAGES]
    more = f" {len(urls) - len(shown)} more not shown." if len(urls) > len(shown) else ""
    text = prompt_text("tools.pictures_shown", variables={"tools": names, "more": more})
    message = Message(role="user", content=text, content_parts=[
        {"type": "image_url", "image_url": {"url": url}} for url in shown])
    message.tool_image_names = names
    return message


def past_picture(call: dict[str, Any], definition: dict[str, Any] | None, bot_id: str, user_id: str) -> "Message | None":
    """A recorded call's stored picture, as its own turn showed it; None when it can't be."""
    from ..media import get_media_store
    from ..media.step_pictures import may_show, shown_pictures

    refs = shown_pictures(call["tool_name"], call.get("result_text"))
    if not refs or _model_reads_images(definition) is False:
        return None
    try:
        store = get_media_store()
        if not may_show(store.db.get_by_id(refs[0]["asset_id"]), bot_id, user_id):
            return None
        url = store.read_original_as_data_url(refs[0]["asset_id"])
    except Exception:  # an old picture must never fail the turn
        logger.warning("Earlier tool picture not loaded", exc_info=True)
        return None
    return images_message(
        [SimpleNamespace(name=call["tool_name"], call=SimpleNamespace(images=[url]))], definition)


def _refuses_images(error: Exception) -> bool:
    from ..clients.base import api_error_text

    if getattr(error, "status_code", None) not in _REFUSAL_STATUSES:
        return False
    return bool(_REFUSAL.search(api_error_text(error)))


def drop_refused_images(error: Exception, messages: list["Message"]) -> bool:
    """After a provider refused pictures, put the notice in their place; True to ask again."""
    from ..models.message import Message

    if not _refuses_images(error):
        return False
    dropped = False
    for index, message in enumerate(messages):
        names = getattr(message, "tool_image_names", None)
        if names:
            messages[index] = Message(role="user", content=_notice(names, "the model did not accept them"))
            dropped = True
    if dropped:
        logger.info("Model refused tool pictures; asking again without them")
    return dropped


def stream_showing_images(open_stream: Callable[[], Iterator], messages: list["Message"]) -> Iterator:
    """One model call; if it refuses tool pictures before answering, ask again without them."""
    started = False
    try:
        for item in open_stream():
            started = True
            yield item
        return
    except Exception as error:
        if started or not drop_refused_images(error, messages):
            raise
    yield from open_stream()
