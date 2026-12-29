"""POST /v1/llm/transcript-cleanup (TASK-3031): clean one spoken message.

Always answers 200 with usable text: when cleanup is off, the model is slow or
fails, or the reply isn't a plausible cleanup, ``text`` is the raw transcript
and ``reason`` says why. ``drop`` marks a transcript that isn't a message at
all (a lone filler word, or noise the model calls DROP); the caller shows it as
discarded and lets the speaker send it anyway. The caller adds its own
deadline on top.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ...bots import BotManager
from ...speech_vocabulary import build_vocabulary
from ...utils.bounded_worker import BoundedWorker
from ...runtime_setting_resolution import resolve_global_runtime_setting
from ...stt_cleanup import (
    DROP,
    MAX_TRANSCRIPT_CHARS,
    accept_cleanup,
    cleanup_input,
    is_filler,
    resolve_cleanup_prompt,
)
from ..dependencies import get_service
from ..jobs.job_model import own_choice
from ..schemas import RawCompletionRequest
from ..utility_completion import PRIMARY_DOWN_DETAIL, complete_utility

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 3.0

router = APIRouter()
_worker = BoundedWorker(4, "stt-cleanup")


class RecentMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class TranscriptCleanupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=MAX_TRANSCRIPT_CHARS)
    recent: list[RecentMessage] = Field(default_factory=list, max_length=10)
    usage_bot_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")


def _clean(request: TranscriptCleanupRequest, model: str | None, use_backup: bool) -> str:
    prompt = cleanup_input(
        request.text, [m.model_dump() for m in request.recent], _vocabulary(get_service())
    )
    response = complete_utility(
        RawCompletionRequest(
            prompt=prompt,
            system=resolve_cleanup_prompt(),
            model=None if own_choice(get_service().config, request.usage_bot_id) else model,
            max_tokens=min(800, len(request.text) // 2 + 64),
            temperature=0.0,
        ),
        timeout_seconds=TIMEOUT_SECONDS,
        caller="stt-cleanup",
        bot_id=request.usage_bot_id,
        use_backup=use_backup,
    )
    return response.content


@router.get("/v1/llm/speech-vocabulary", tags=["LLM"])
def speech_vocabulary() -> dict:
    """TASK-3252: the voice backend's final speech pass: on/off and the names
    and terms it primes recognition with."""
    service = get_service()
    enabled = bool(resolve_global_runtime_setting(service.config, "stt_final_pass_enabled"))
    return {"enabled": enabled, "words": _vocabulary(service)}


def _vocabulary(service) -> list[str]:
    """The names and terms people here say, for the re-read and the cleanup."""
    try:
        bot_names = [bot.name for bot in BotManager(service.config).list_bots()]
    except Exception as error:  # noqa: BLE001 - a partial list still helps
        logger.warning("speech vocabulary: bot list failed: %s", type(error).__name__)
        bot_names = []
    return build_vocabulary(
        resolve_global_runtime_setting(service.config, "stt_vocabulary") or "",
        bot_names,
        list(service._available_models or []),
    )


def _cleanup_settings(config) -> tuple[bool, str | None, bool]:
    """(enabled, model, use the backup model). Reads the settings table."""
    # TASK-3291: the background backup is usually too slow for this budget, so
    # by default a down primary sends the raw text at once instead of a
    # doomed backup call (it would cost every dictation the full timeout).
    return (bool(resolve_global_runtime_setting(config, "stt_cleanup_enabled")),
            resolve_global_runtime_setting(config, "stt_cleanup_model") or None,
            bool(resolve_global_runtime_setting(config, "stt_cleanup_use_backup")))


@router.post("/v1/llm/transcript-cleanup", tags=["LLM"])
async def transcript_cleanup(request: TranscriptCleanupRequest) -> dict:
    start = time.perf_counter()

    def answer(text: str, reason: str | None, *, drop: bool = False) -> dict:
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        return {"text": text, "cleaned": reason is None, "drop": drop,
                "reason": reason, "elapsed_ms": elapsed_ms}

    enabled, model, use_backup = await asyncio.to_thread(_cleanup_settings, get_service().config)
    if not enabled:
        return answer(request.text, "off")
    if is_filler(request.text):
        return answer(request.text, "filler", drop=True)
    try:
        cleaned = await asyncio.wait_for(_worker.run(_clean, request, model, use_backup), TIMEOUT_SECONDS)
    except TimeoutError:
        return answer(request.text, "timeout")
    except HTTPException as error:
        if error.detail == PRIMARY_DOWN_DETAIL:
            return answer(request.text, "primary_down")
        logger.warning("stt cleanup failed: HTTP %s", error.status_code)
        return answer(request.text, "unavailable")
    except Exception as error:  # noqa: BLE001 - the raw text always goes through
        logger.warning("stt cleanup failed: %s", type(error).__name__)
        return answer(request.text, "unavailable")
    text = accept_cleanup(request.text, cleaned)
    if text is None:
        logger.info("stt cleanup rejected an implausible rewrite")
        return answer(request.text, "rejected")
    if text == DROP:
        return answer(request.text, "noise", drop=True)
    return answer(text, None)
