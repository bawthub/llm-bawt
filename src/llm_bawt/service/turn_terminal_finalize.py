"""Normal-execution terminal preparation, separate from headless projection."""
from __future__ import annotations

import asyncio

from .turn_terminal_projection import project_committed_terminal


def prepare_terminal_content(
    svc, llm_bawt, *, response_text: str, tool_context: str,
    tool_call_details: list[dict], token_usage: dict | None,
) -> dict:
    """Finish local output before commit; never persist history or accounting.

    ``terminal`` is what the commit freezes; ``tool_calls`` is the turn's calls
    for the work that follows it.

    A projector must never call this helper: client state and adapters belong
    to normal execution, not to replay of the already frozen winning bytes.
    """
    adapter = getattr(llm_bawt, "adapter", None)
    if adapter is not None:
        response_text = adapter.clean_output(response_text)
    extracted = svc._extract_agent_backend_tool_calls(llm_bawt=llm_bawt)
    calls = tool_call_details or extracted
    if not tool_context and calls:
        from ..tools.result_images import past_result

        tool_context = "\n\n".join(
            f"[{call.get('tool') or call.get('name', 'unknown')}]\n{past_result(call.get('result', ''), call.get('pictures'))}"
            for call in calls
        )
    return {"tool_calls": calls, "terminal": {
        "response_text": response_text,
        "tool_context": tool_context,
        "token_usage": svc._resolve_turn_token_usage(llm_bawt, token_usage),
        "advertised_tools": getattr(llm_bawt, "advertised_tools", None),
    }}


async def project_execution_terminal(protocol, turn_id: str, subscriber, *, publish_lock=None):
    """Use the existing bounded write pool, after earlier queued live events."""
    redis = subscriber._pub_redis if subscriber is not None else None
    if publish_lock is not None:
        async with publish_lock:
            return await project_committed_terminal(protocol, turn_id, redis)
    return await project_committed_terminal(protocol, turn_id, redis)


def project_execution_terminal_from_worker(
    protocol, turn_id: str, subscriber, loop, *, publish_lock=None,
):
    """Await publication ACK from a real worker, never the HTTP event loop.

    A timeout leaves the committed snapshot recoverable. Cancelling the await
    cannot undo an in-flight immutable DB write or acknowledged Lua publication;
    either crash window is safe to retry from its durable receipt.
    """
    future = asyncio.run_coroutine_threadsafe(
        project_execution_terminal(protocol, turn_id, subscriber, publish_lock=publish_lock),
        loop,
    )
    try:
        return future.result(timeout=30)
    except TimeoutError:
        future.cancel()
        raise
