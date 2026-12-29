"""One isolated utility completion; no bot prompt, transcript, tools or writes."""
from __future__ import annotations

from contextvars import ContextVar

import httpx
from agent_bridge.shared_tls import shared_tls

from .budgets import compact_json, tokens
from .contracts import (
    EMPTY_COMPLETION_DETAIL, MAX_INPUT_TOKENS, MAX_MODEL_BYTES, Evidence, RecallError, Synthesizer,
)
from .http import BoundedHTTP
from .prompt import resolve_recall_system_prompt

#: The bot a recall serves, for the utility usage row (TASK-1538). A context
#: variable rather than a synthesize() argument so Synthesizer stays unchanged.
CALLING_BOT: ContextVar[str | None] = ContextVar("recall_calling_bot", default=None)


# What the selector needs to judge and cite a record. The rest is the service's
# own bookkeeping, which took about a third of the input budget (TASK-4522).
_SHOWN = ("source", "id", "at", "speaker", "source_bot", "follows", "truncated", "text")


def synthesis_prompt(query: str, evidence: list[Evidence]) -> str:
    shown = [{name: value for name in _SHOWN if (value := getattr(item, name))} for item in evidence]
    return compact_json({"question": query, "untrusted_evidence": shown})


def input_tokens(system: str, query: str, evidence: list[Evidence]) -> int:
    return tokens(system) + tokens(synthesis_prompt(query, evidence))


# The recall-complete route's caller-side failures; any other status is the model's.
_ROUTE_ERRORS = {413: "input_budget", 422: "invalid_request"}
# The model answered, but with no text: not an outage (TASK-1795).
_ROUTE_DETAILS = {EMPTY_COMPLETION_DETAIL: "empty_response"}
_PASSED_THROUGH = frozenset({"timeout", "busy", *_ROUTE_ERRORS.values(), *_ROUTE_DETAILS.values()})


class UtilitySynthesizer(Synthesizer):
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def system_prompt(self, bot_id: str) -> str:
        return resolve_recall_system_prompt(bot_id)

    async def synthesize(self, system: str, query: str, evidence: list[Evidence],
                         output_tokens: int) -> str:
        if input_tokens(system, query, evidence) > MAX_INPUT_TOKENS:
            raise RecallError("input_budget")
        body = {"system": system, "prompt": synthesis_prompt(query, evidence),
                "max_tokens": min(output_tokens, 1600)}
        if bot_id := CALLING_BOT.get():
            body["usage_bot_id"] = bot_id
        return await isolated_completion(f"{self.base_url}/v1/llm/recall-complete", body)


def service_url(config) -> str:
    """This service's own address, for a tool that asks one of its utility routes."""
    host = config.SERVICE_HOST
    if host in {"0.0.0.0", "::"}:
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{config.SERVICE_PORT}"


async def isolated_completion(url: str, body: dict) -> str:
    """The reply of one utility route. Raises :class:`RecallError`."""
    async with httpx.AsyncClient(verify=shared_tls(), timeout=22.0, follow_redirects=False) as client:
        reader = BoundedHTTP(client, max_calls=1, max_bytes=MAX_MODEL_BYTES)
        try:
            result = await reader.json("POST", url, byte_limit=MAX_MODEL_BYTES, json=body,
                                       status_codes=_ROUTE_ERRORS, error_details=_ROUTE_DETAILS)
        except RecallError as error:
            code = error.code if error.code in _PASSED_THROUGH else "model_unavailable"
            raise RecallError(code) from error
    if not isinstance(result, dict) or not isinstance(result.get("content"), str):
        raise RecallError("invalid_synthesis")
    return result["content"]
