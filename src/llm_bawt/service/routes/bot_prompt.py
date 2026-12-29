"""POST /v1/bots/prompt/write (TASK-3861): the maintenance model writes or changes a bot's system prompt.

Nothing is stored. The form shows the result for editing and saves it like any
other text the user typed.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...prompts.bot_prompt import BotPromptError, ModelReply, write_bot_prompt
from ..schemas import RawCompletionRequest
from ..utility_completion import complete_utility
from .settings import signed_bot

router = APIRouter()


class BotPromptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=60_000, description="What the bot should do, or the prompt to change")
    name: str | None = Field(default=None, max_length=200)
    change: str | None = Field(
        default=None, max_length=4_000,
        description="What to change. Omit it to write a new prompt from text.")
    # The bot whose prompt this is; a signed turn's own bot wins.
    usage_bot_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")

    @field_validator("text", "change")
    @classmethod
    def _not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value


class BotPromptResponse(BaseModel):
    prompt: str
    model: str


@router.post("/v1/bots/prompt/write", response_model=BotPromptResponse, tags=["Bots"])
def write_prompt(request: BotPromptRequest, http_request: Request) -> BotPromptResponse:
    bot_id = signed_bot(http_request) or request.usage_bot_id

    def complete(prompt: str, max_tokens: int) -> ModelReply:
        done = complete_utility(
            RawCompletionRequest(prompt=prompt, max_tokens=max_tokens, temperature=0.4), caller="bot_prompt",
            bot_id=bot_id)
        return ModelReply(text=done.content, tokens=done.tokens, model=done.model)

    try:
        written = write_bot_prompt(request.text, name=request.name, change=request.change, complete=complete)
    except BotPromptError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except HTTPException as error:
        # The form shows this text; utility_completion has logged the cause.
        if error.status_code == 503:
            raise HTTPException(status_code=503, detail="No maintenance model is set. Choose one in Settings.") from error
        if error.status_code == 422:
            raise HTTPException(
                status_code=422, detail="The maintenance model can't write text on its own. Choose another in Settings.") from error
        raise HTTPException(status_code=502, detail="The maintenance model isn't answering right now.") from error
    return BotPromptResponse(prompt=written.text, model=written.model)
