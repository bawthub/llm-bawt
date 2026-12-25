"""Wait for a started turn and return it as one OpenAI ``chat.completion``.

The counterpart of :mod:`openai_stream` for ``stream=false``: the turn is the
same one, only the way its reply is handed over differs.
"""

from __future__ import annotations

from ..utils.speech_text import strip_emotes
from ..utils.provider_errors import FailedModelReply, ReplyReplaced
from .chat_message_text import message_content_text
from .http_errors import client_error_text
from .logging import get_service_logger
from .model_failure import without_bridge_detail
from .schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageInfo,
)
from .turn_handle import TurnHandle
from .turn_stream_context import EMPTY_RESPONSE_ERROR, TurnStreamContext

log = get_service_logger(__name__)


async def openai_completion(
    turn: TurnHandle, request: ChatCompletionRequest,
) -> ChatCompletionResponse | dict:
    """The finished reply, or the receipt of a turn that was queued instead.

    Raises the refusal of a turn that never started, ``FailedModelReply`` for one
    whose model gave no reply, and the error itself for one that failed before
    its model was asked: that text is not written for the caller (TASK-1565).
    A reply cut short finishes as ``length``, OpenAI's value for an incomplete
    one, with the text it had; it raises
    ``ReplyReplaced`` when a newer message stopped it with none (TASK-4140).
    """
    if turn.refusal is not None:
        raise turn.refusal
    if turn.receipt is not None:
        return turn.receipt
    failure = await turn.wait()
    ctx = turn.context
    cancelled = bool(ctx.progress.cancelled)
    if not cancelled:
        _raise_if_failed(ctx, failure)

    text = ctx.progress.text or ""
    if ctx.replaced and not text.strip():
        raise ReplyReplaced()
    # As when streaming: an agent's asterisks are markdown, not emotes.
    if getattr(ctx.llm_bawt.bot, "voice_optimized", False) and not ctx.is_agent_backend:
        text = strip_emotes(text)
    usage = _usage(ctx.progress.token_usage, request, text)
    log.llm_response(text, tokens=usage.completion_tokens)
    return ChatCompletionResponse(
        model=turn.model,
        choices=[ChatCompletionChoice(
            index=0,
            message=ChatMessage(role="assistant", content=text),
            finish_reason="length" if cancelled else "stop",
        )],
        usage=usage,
    )


def _usage(measured: dict | None, request: ChatCompletionRequest, text: str) -> UsageInfo:
    """What the provider measured, or an estimate for a turn nobody measured.

    The top-level input counts describe only the turn's last model call, so
    the whole turn's input is used when the backend reports one.
    """
    measured = measured or {}
    totals = measured.get("turn_request_totals") or {}
    prompt = int(totals.get("input_tokens") or measured.get("turn_input_tokens") or 0) or sum(
        int(measured.get(key) or 0) for key in ("input_tokens", "cache_read_tokens", "cache_creation_tokens"))
    completion = int(measured.get("output_tokens") or 0)
    if not prompt and not completion:
        # Rough: one token is about four characters.
        prompt = len(" ".join(message_content_text(m.content) or "" for m in request.messages)) // 4
        completion = len(text) // 4
    return UsageInfo(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)


def _raise_if_failed(ctx: TurnStreamContext, failure: Exception | None) -> None:
    if ctx.execution is not None and ctx.execution.detached_exit:
        # The app is shutting down; the next process finishes this turn.
        raise FailedModelReply("The server is restarting; the reply will be in the chat history")
    if ctx.progress.model_failure is not None:
        raise FailedModelReply(ctx.progress.model_failure.message) from failure
    if failure is not None and not ctx.progress.started_at:
        raise failure
    if failure is not None:
        raise FailedModelReply(client_error_text(failure, "Turn failed", "Reply interrupted")) from failure
    if ctx.progress.terminal_error_text:
        raise FailedModelReply(without_bridge_detail(ctx.progress.terminal_error_text))
    if ctx.progress.empty_response and not ctx.progress.text:
        raise FailedModelReply(EMPTY_RESPONSE_ERROR)
