"""Streaming tool loop for LLM conversations.

Handles tool calling while maintaining streaming output to the client.
Uses format handlers with stop sequences to properly detect tool calls.
"""

import logging
import uuid
from typing import TYPE_CHECKING, Iterator, Callable

from . import blank_reply
from .executor import ToolExecutor
from .formats import ToolFormat, get_format_handler
from ..adapters import ModelAdapter, DefaultAdapter

if TYPE_CHECKING:
    from ..models.message import Message
    from ..search.base import SearchClient
    from ..integrations.ha_mcp.client import HomeAssistantNativeClient
    from ..core.model_lifecycle import ModelLifecycleManager
    from ..utils.config import Config

# Use service logger if available, otherwise standard logging
try:
    from ..service.logging import ServiceLogger
    log = ServiceLogger(__name__)
except ImportError:
    log = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 20

# How many characters to buffer before deciding if response is tool call or text
DECISION_THRESHOLD = 80


def _looks_like_tool_call_start(text: str) -> bool:
    """Check if text looks like the start of a tool call in any format."""
    stripped = text.strip().lower()
    if not stripped:
        return False
    
    # ReAct format markers - check both directions for partial matches
    tool_prefixes = ("thought:", "action:", "# tool:", "tool:")
    for prefix in tool_prefixes:
        # Either text starts with prefix, or prefix starts with text (partial match)
        if stripped.startswith(prefix) or prefix.startswith(stripped):
            # Debug log
            try:
                from ..service.logging import ServiceLogger
                log = ServiceLogger(__name__)
                log.debug(f"_looks_like_tool_call_start: '{stripped[:20]}' matches '{prefix}' -> True")
            except Exception:
                pass
            return True
    
    # JSON code block with tool call
    if stripped.startswith("```") and "tool" in stripped:
        return True
    return False


def _looks_like_regular_text(text: str) -> bool:
    """Check if text clearly looks like regular prose."""
    stripped = text.strip()
    if not stripped:
        return False
    
    # Need minimum text to decide - tool calls start with specific patterns
    # that might not be complete yet in short text
    if len(stripped) < 10:
        return False

    first_char = stripped[0]
    # Starts with letter or common punctuation = regular text
    if first_char.isalpha():
        # But not if it's "Thought" or "Action" starting (or partial match)
        first_word = stripped.split()[0].lower() if stripped.split() else ""
        # Check for partial matches of tool call patterns
        tool_prefixes = ("thought", "action", "tool", "#")
        if any(first_word.startswith(p) or p.startswith(first_word) for p in tool_prefixes):
            return False
        return True
    if first_char in '!?.,;:()[]"\'—–-':
        return True
    # Emoji or unicode that's not a tool marker
    if first_char not in '{<`#':
        return True
    return False


# Patterns that indicate ReAct junk at end of response
_REACT_LINE_MARKERS = (
    "thought:",
    "action:",
    "action input:",
    "observation:",
    "final answer:",
)


def stream_with_tools(
    messages: list["Message"],
    stream_fn: Callable[[list["Message"], list[str] | None], Iterator[str]],
    search_client: "SearchClient | None" = None,
    ha_native_client: "HomeAssistantNativeClient | None" = None,
    model_lifecycle: "ModelLifecycleManager | None" = None,
    config: "Config | None" = None,
    user_id: str = "",
    bot_id: str = "",
    max_iterations: int | None = None,
    tool_format: ToolFormat | str = ToolFormat.REACT,
    adapter: "ModelAdapter | None" = None,
    tool_call_details: list[dict] | None = None,
    trigger_message_id: str | None = None,
    turn_id: str | None = None,
    emit_tool_events: bool = False,
    bawthub_mcp=None,
    turn_capability: str | None = None,
    remote_mcp=None,
    cancel_event=None,
) -> Iterator[str | dict]:
    """Stream LLM response with tool calling support.

    Uses format handlers with stop sequences to reliably detect tool calls.
    Stop sequences prevent the model from generating content after the tool call,
    which solves the "hallucinated observation" problem.

    Streaming strategy:
    1. Buffer initial tokens to detect if response is a tool call
    2. If it looks like regular text -> buffer everything, clean at end, then yield
    3. If it looks like a tool call -> buffer everything, execute, loop

    Args:
        messages: Initial conversation messages.
        stream_fn: Function to stream from LLM. Signature: (messages, stop_sequences) -> Iterator[str]
        search_client: Search client for web search tools.
        model_lifecycle: Model lifecycle manager for model switching tools.
        config: Application config (used for lazy search setup).
        user_id: Current user ID (required).
        bot_id: Current bot ID.
        max_iterations: Max tool iterations per turn.
        tool_format: Tool format to use (determines stop sequences and parsing).
        adapter: Model adapter for model-specific cleaning and stop sequences.
        tool_call_details: Optional mutable list to collect per-call tool details
            for downstream logging/persistence.
        emit_tool_events: Yield agent-contract ``tool_call``/``tool_result``
            items for the service's ToolEventInterceptor, which then records
            the details; ``tool_call_details`` is left to it.
        bawthub_mcp: BawtHub MCP client; tool_search loads its tools, whose
            usage comes back inline since a text format has no schema channel.
        turn_capability: This turn's identity-only MCP capability.
        remote_mcp: Granted remote MCP servers for this turn.
        cancel_event: Set when the user stops the turn; checked between
            stream chunks and before each tool call.

    Yields:
        Text chunks from the LLM response (cleaned by adapter and handler).
    """
    if not user_id:
        raise ValueError("user_id is required for stream_with_tools")
    from ..models.message import Message

    # Use config value if not explicitly provided (0 = unlimited, cap at reasonable max)
    if max_iterations is None:
        from .loop import tool_round_limit
        max_iterations = tool_round_limit(config)

    if adapter is None:
        log.warning("No adapter provided, using DefaultAdapter")
        adapter = DefaultAdapter()
    else:
        log.debug(f"Using adapter: {adapter.name}")

    handler = get_format_handler(tool_format)
    if handler is None:
        raise ValueError(f"Tool streaming requires a valid tool format, got: {tool_format}")

    # Combine stop sequences from both handler and adapter
    handler_stops = handler.get_stop_sequences()
    adapter_stops = adapter.get_stop_sequences()
    stop_sequences = list(set(handler_stops + adapter_stops))

    # Log stop sequences compactly (repr escapes newlines, join keeps it single-line)
    log.info(f"🛑 Tool streaming with {len(stop_sequences)} stop sequences")

    executor = ToolExecutor(
        search_client=search_client,
        ha_native_client=ha_native_client,
        model_lifecycle=model_lifecycle,
        config=config,
        user_id=user_id,
        bot_id=bot_id,
        trigger_message_id=trigger_message_id,
        turn_id=turn_id,
        bawthub_mcp=bawthub_mcp,
        turn_capability=turn_capability,
        remote_mcp=remote_mcp,
        inline_loaded_schemas=True,
        cancel_event=cancel_event,
    )
    current_messages = messages.copy()
    has_executed_tools = False  # Track if we've executed tools
    # Unique across turns: the UI keys tool rows by this id (TASK-2818).
    run_token = uuid.uuid4().hex[:12]
    blank_retried = False

    def cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    for iteration in range(1, max_iterations + 1):
        if iteration > 1:
            log.info(f"🔄 Tool loop iteration {iteration}/{max_iterations}")

        # After executing tools, don't use stop sequences - let model complete naturally
        current_stop_sequences = None if has_executed_tools else stop_sequences
        
        # Buffer for initial detection
        initial_buffer = ""
        initial_chunks: list[str] = []
        is_tool_call = False  # True if response looks like a tool call
        full_response = ""

        log.debug(f"Starting stream_fn with {len(current_messages)} messages")
        chunk_count = 0
        for chunk in stream_fn(current_messages, current_stop_sequences):
            if cancelled():
                return
            chunk_count += 1
            if chunk_count == 1:
                log.debug(f"Got first chunk: {repr(chunk[:50]) if len(chunk) > 50 else repr(chunk)}")
            full_response += chunk
            
            if is_tool_call:
                # Already decided it's a tool call - keep buffering
                continue
            
            # Still deciding - buffer
            initial_buffer += chunk
            initial_chunks.append(chunk)
            stripped = initial_buffer.strip()

            if _looks_like_tool_call_start(stripped):
                # Definitely a tool call - keep buffering
                log.debug("Response looks like tool call - buffering")
                is_tool_call = True
                continue

            if _looks_like_regular_text(stripped):
                # Regular text - will buffer and clean at end
                # log.debug(f"Response looks like regular text - buffering for cleaning")
                is_tool_call = False
                continue

            # Haven't decided yet - check threshold
            if len(stripped) >= DECISION_THRESHOLD:
                # Buffered enough without tool markers - assume it's text
                log.debug("Decision threshold reached - treating as text")
                is_tool_call = False

        log.debug(f"Stream ended: {chunk_count} chunks, {len(full_response)} chars")

        # Parse for tool calls using format handler
        tool_calls, remaining_text = handler.parse_response(full_response)

        if not tool_calls:
            # No tool call found - clean and yield the final response
            log.debug("No tool calls found - cleaning and yielding response")
            log.debug(f"Raw response before cleaning ({len(full_response)} chars): {repr(full_response[:200])}")
            # Apply adapter cleaning FIRST, then format sanitization
            cleaned = adapter.clean_output(full_response)
            if cleaned != full_response:
                log.info(f"Adapter '{adapter.name}' cleaned response: {len(full_response)} -> {len(cleaned)} chars")
                log.debug(f"Cleaned response: {repr(cleaned[:200])}")
            sanitized = handler.sanitize_response(cleaned)

            if sanitized.strip():
                yield sanitized
                return
            # Nothing visible (empty reply, or only scaffolding such as a lone
            # Thought or a malformed Action): retry once, then say so.
            if not blank_retried:
                blank_retried = True
                current_messages = blank_reply.retry_messages(
                    current_messages, full_response, iteration=iteration)
                continue
            if "action:" in full_response.lower():
                log.warning(f"Model attempted invalid tool call: {repr(full_response)}")
                yield f"[Model tried to use a tool but the format was invalid. Raw output: {full_response}]"
                return
            yield blank_reply.give_up(full_response, iteration=iteration)
            return

        # Every parsed call runs and gets an observation (TASK-3483); reads
        # from one response run side by side, anything else in order.
        from .call_batch import can_run_in_parallel, run_parallel, timed_call
        from .parser import ToolCall, strip_tool_result_tags, tool_result_is_error

        # TASK-3477: each ReAct round is one model call; its id splits the
        # tool cards per call like an agent's response ids.
        response_id = f"resp_{run_token}_{iteration}"
        batch = []
        for index, tc in enumerate(tool_calls):
            log.info(f"🔧 Calling tool: {tc.name} with args: {tc.arguments}")
            arguments = tc.arguments if isinstance(tc.arguments, dict) else {"raw": tc.arguments}
            # ReAct text has no provider call id; this one is unique within
            # the turn and is what the BawtHub MCP call is signed with.
            call_id = getattr(tc, "tool_call_id", None) or (
                f"react_{run_token}_{iteration}" + (f"_{index}" if index else ""))
            batch.append((tc, arguments, call_id, ToolCall(
                name=tc.name, arguments=tc.arguments, raw_text=tc.raw_text or "",
                tool_use_id=call_id)))

        def call_event(tc, arguments, call_id):
            return {"event": "tool_call", "name": tc.name, "arguments": arguments,
                    "tool_use_id": call_id, "trigger_message_id": trigger_message_id,
                    "response_id": response_id}

        def result_event(tc, arguments, call_id, tool_result):
            return {"event": "tool_result", "name": tc.name, "arguments": arguments,
                    "result": strip_tool_result_tags(tool_result),
                    "is_error": tool_result_is_error(tool_result),
                    "tool_use_id": call_id, "trigger_message_id": trigger_message_id,
                    "response_id": response_id}

        results: list[str] = []
        if can_run_in_parallel(executor, [entry[0].name for entry in batch]):
            if emit_tool_events:
                for tc, arguments, call_id, _call in batch:
                    yield call_event(tc, arguments, call_id)
            if cancelled():
                return
            results = run_parallel([
                (call.name, lambda call=call: executor.execute(call)) for *_rest, call in batch])
            if emit_tool_events:
                for (tc, arguments, call_id, _call), tool_result in zip(batch, results):
                    yield result_event(tc, arguments, call_id, tool_result)
        else:
            for tc, arguments, call_id, call in batch:
                if cancelled():
                    return
                if emit_tool_events:
                    yield call_event(tc, arguments, call_id)
                tool_result = timed_call(call.name, lambda call=call: executor.execute(call))
                results.append(tool_result)
                if emit_tool_events:
                    yield result_event(tc, arguments, call_id, tool_result)
        has_executed_tools = True  # Mark that we've executed tools
        if not emit_tool_events and tool_call_details is not None:
            for (tc, arguments, _call_id, _call), tool_result in zip(batch, results):
                tool_call_details.append({
                    "tool": tc.name,
                    "parameters": arguments,
                    "result": tool_result,
                    "is_error": tool_result_is_error(tool_result),
                    "iteration": iteration,
                })

        # Build continuation messages - only the tool call portion, not any
        # hallucinated continuation: tc.raw_text is the Action/Action Input block.
        tool_call_text = "\n".join(tc.raw_text for tc in tool_calls if tc.raw_text)
        if not tool_call_text:
            # Fallback: extract just up to end of JSON object
            action_end = full_response.find("Action Input:")
            if action_end > 0:
                # Find the end of the JSON object after Action Input:
                brace_start = full_response.find("{", action_end)
                if brace_start > 0:
                    depth = 0
                    for i, ch in enumerate(full_response[brace_start:], brace_start):
                        if ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                tool_call_text = full_response[:i+1]
                                break
        if not tool_call_text:
            tool_call_text = full_response  # Last resort fallback

        current_messages.append(Message(role="assistant", content=tool_call_text))

        # One observation per call, in call order. A text observation goes in
        # a user message; no "answer now" nudge, so dependent work can go on.
        observations: list[str] = []
        for (tc, _arguments, _call_id, _call), tool_result in zip(batch, results):
            formatted_result = handler.format_result(
                tc.name, tool_result, tool_call_id=getattr(tc, "tool_call_id", None))
            if isinstance(formatted_result, dict):
                current_messages.append(Message(
                    role=formatted_result.get("role", "user"),
                    content=formatted_result.get("content", str(tool_result)),
                    tool_call_id=formatted_result.get("tool_call_id"),
                ))
            else:
                observations.append(str(formatted_result))
        if observations:
            current_messages.append(Message(role="user", content="\n\n".join(observations)))

        # Continue to next iteration for follow-up response

    log.warning(f"Max tool iterations ({max_iterations}) reached")
    # Say so rather than end the turn with an empty reply (TASK-3483).
    from .loop import TOOL_LIMIT_REPLY
    yield TOOL_LIMIT_REPLY
