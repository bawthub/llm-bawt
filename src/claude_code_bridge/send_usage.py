"""Usage / context-window accounting for the Claude send path (TASK-623).

Extracted from ``ClaudeSendMixin._handle_send``'s ResultMessage branch. The
computation is a verbatim move: given the terminal ``ResultMessage`` plus the
per-iteration / stream usage snapshots captured during the turn, produce the
``token_usage_payload`` dict and the resolved ``ctx_window`` / ``max_output``
scalars the caller stamps onto ASSISTANT_DONE.

Composed onto ``ClaudeSendMixin`` so ``self._model_provider_prefix`` and the
assembled-instance state resolve normally.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from ._bridge_helpers import (
    _estimate_proxy_cost_usd,
    _pick_iteration_usage,
    SessionLedger,
    _read_session_ledger,
    _usage_input_total,
)

from llm_bawt.utils.token_estimate import CHARS_PER_TOKEN

from .context_env import effective_context_window
from .native_limits import TurnNativeLimits
from .proxy_runs import ProxyRuns
from .route_switch import RouteSwitch
from .turn_prompt_cache import TurnPromptCache

logger = logging.getLogger("claude_code_bridge.bridge")

# Post-DONE /context read: per-attempt cap and attempt count. Together they
# bound the session-lock hold after DONE (worst case 2 x 2 s). TASK-1700:
# successful reads (1,283 over 3 days) had p50 467 ms, p99 1.06 s, max 1.83 s,
# but ~3.5% of turns timed out at 2 s; those misses did not follow resets and
# skewed only mildly toward concurrent turn ends. That sample is truncated at
# the cap, so instead of guessing a longer one, a timed-out read is retried
# once and the log says whether the retry recovered and how long it took.
NATIVE_CONTEXT_READ_TIMEOUT_S = 2.0
NATIVE_CONTEXT_READ_ATTEMPTS = 2

# ``context_breakdown_status`` when the read ran but returned nothing usable,
# so the UI can say why instead of a blanket "unavailable".
CONTEXT_BREAKDOWN_UNAVAILABLE = "unavailable"

# Anthropic-shaped per-request usage fields summed into turn totals.
_REQUEST_USAGE_KEYS = (
    "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
    # TASK-2503: message_delta output is cumulative per request, so the latest
    # value is that request's measured output even if the turn is interrupted.
    "output_tokens",
)


def turn_session_ledger(resume_id: str | None) -> SessionLedger:
    """What the transcript proves before this turn runs (TASK-1054/1442).

    Fresh sessions start at 0 cost with no first-turn claim (the cold-start
    path marks them); resumed ones read the transcript
    (:func:`_read_session_ledger`), which also proves a never-billed seed
    transcript is 0 cost and not yet executed however it was created (cold
    start or bare ``/new`` on an earlier request). ``None`` cost = unknown.
    Blocking file I/O: call via ``asyncio.to_thread``.
    """
    if not resume_id:
        return SessionLedger(cost_baseline_usd=0.0)
    return _read_session_ledger(resume_id)


def native_turn_cost_usd(
    session_total_usd: object, baseline_usd: float | None
) -> float | None:
    """This turn's cost = session total − pre-turn baseline; ``None`` if unknowable."""
    if baseline_usd is None or not isinstance(session_total_usd, (int, float)):
        return None
    delta = float(session_total_usd) - baseline_usd
    # A total below the baseline means the CLI did not restore the ledger we
    # read; the true split is unknowable, so let the caller estimate instead.
    # A float-noise negative (-1e-12) is a $0 turn, not a broken ledger.
    if delta < -1e-9:
        return None
    return max(delta, 0.0)


@dataclass
class LiveUsagePublisher:
    """Per-turn merge and dedupe state for provider usage snapshots."""

    bridge: Any
    request_id: str
    session_key: str
    actual_model: str
    requested_model: str
    context_window: int | None
    stream_usage: dict | None = None
    last_signature: tuple | None = None
    compact_threshold: int | None = None
    # Latest live resident context, read by the turn phase status line.
    resident_tokens: int | None = None
    # TASK-1961: per-request usage for every upstream request in the turn.
    # The usage fields above describe only the latest request (the context
    # gauge); these sum all of them so cache hit rate covers the whole turn.
    request_usages: list[dict] = field(default_factory=list)
    _open_requests: dict[str | None, int] = field(default_factory=dict)
    # TASK-1586: characters of the main thread's visible output (text and
    # tool_use input). Thinking is excluded; its share is estimated as
    # output_tokens minus these characters' estimated tokens.
    visible_output_chars: int = 0
    _request_sources: dict[int, str | None] = field(default_factory=dict)
    _main_reasoning: dict[int, int] = field(default_factory=dict)
    # TASK-2343: Anthropic message id per main-thread request, for the
    # resident-reasoning sidecar.
    _main_message_ids: dict[int, str] = field(default_factory=dict)
    # TASK-2503: requests whose terminal message_delta usage arrived.
    _terminal_requests: set[int] = field(default_factory=set)
    _cache_write_pricing: dict[int, bool] = field(default_factory=dict)
    prompt_cache: TurnPromptCache | None = None
    # The part of the turn that ran before it moved to the fallback route.
    route_switch: RouteSwitch | None = None
    # TASK-3780: the CLI's own window and compact point, same as the final meter.
    limits: TurnNativeLimits | None = None
    # TASK-3781: how many requests had started when the last compaction ended;
    # None = this turn has not compacted.
    _requests_at_compaction: int | None = None
    _stream_usage_stale: bool = False

    def on_compacted(self) -> None:
        """Remember where the turn's last successful compaction happened."""
        self._requests_at_compaction = len(self.request_usages)
        self._stream_usage_stale = True

    @property
    def continued_after_compaction(self) -> bool:
        """Whether a main-thread call has measured the compacted context.

        If so, that call's usage is the real context size, not the
        compaction's own ``postTokens``.
        """
        start = self._requests_at_compaction
        return start is not None and any(
            source is None and any(
                self.request_usages[index].get(key, 0) > 0
                for key in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
            )
            for index, source in self._request_sources.items() if index >= start
        )

    def observe_stream_event(self, event: dict, source: str | None = None) -> None:
        """Track each upstream request: message_start opens one, deltas update it.

        ``source`` is the StreamEvent's ``parent_tool_use_id`` (None for the
        main thread), so concurrent subagent streams update their own request.
        """
        kind = event.get("type")
        if kind == "content_block_delta" and source is None:
            delta = event.get("delta")
            if isinstance(delta, dict):
                piece = delta.get("text") if delta.get("type") == "text_delta" else (
                    delta.get("partial_json") if delta.get("type") == "input_json_delta" else None
                )
                if isinstance(piece, str):
                    self.visible_output_chars += len(piece)
            return
        if kind == "message_start":
            message = event.get("message")
            if source is None and self._stream_usage_stale:
                # The first call after a compaction must not merge its sparse
                # usage frames into the larger, pre-compaction ones.
                self.stream_usage = None
                self._stream_usage_stale = False
            self.request_usages.append({})
            self._open_requests[source] = len(self.request_usages) - 1
            self._request_sources[len(self.request_usages) - 1] = source
            if source is None and isinstance(message, dict) and isinstance(message.get("id"), str):
                self._main_message_ids[len(self.request_usages) - 1] = message["id"]
            self._merge_request_usage(source, message.get("usage") if isinstance(message, dict) else None)
        elif kind == "message_delta":
            usage = event.get("usage")
            self._merge_request_usage(source, usage)
            index = self._open_requests.get(source)
            if index is not None and isinstance(usage, dict) and "output_tokens" in usage:
                # The terminal usage delta: this request's counts are final.
                self._terminal_requests.add(index)
                if "cache_write_pricing_complete" in usage:
                    self._cache_write_pricing[index] = usage["cache_write_pricing_complete"] is True

    def _merge_request_usage(self, source: str | None, usage: object) -> None:
        # Same merge as the SDK: a later non-zero value replaces an earlier one.
        index = self._open_requests.get(source)
        if index is None or not isinstance(usage, dict):
            return
        current = self.request_usages[index]
        for key in _REQUEST_USAGE_KEYS:
            value = usage.get(key)
            if isinstance(value, (int, float)) and value > 0:
                current[key] = int(value)
        # TASK-1586: exact reasoning from the OpenAI proxy. TASK-2343: Anthropic
        # reports it too, as output_tokens_details.thinking_tokens (API-measured;
        # the thinking text itself is redacted).
        reasoning = usage.get("reasoning_output_tokens")
        details = usage.get("output_tokens_details")
        if not isinstance(reasoning, (int, float)) and isinstance(details, dict):
            reasoning = details.get("thinking_tokens")
        if (
            source is None and isinstance(reasoning, (int, float))
            and not isinstance(reasoning, bool) and reasoning >= 0
        ):
            self._main_reasoning[index] = int(reasoning)

    def thinking_by_message(self) -> dict[str, int]:
        """Main-thread ``{message_id: thinking_tokens}`` for requests that reported it."""
        return {
            self._main_message_ids[i]: tokens
            for i, tokens in self._main_reasoning.items()
            if i in self._main_message_ids
        }

    def request_totals(self) -> dict | None:
        """Sum of every upstream request's usage so far; None before the first.

        ``max_request_input_tokens`` is the largest single request's input
        (fresh + cached), which decides a provider's long-context price tier.
        """
        if not self.request_usages:
            return None
        fresh = sum(u.get("input_tokens", 0) for u in self.request_usages)
        cache_read = sum(u.get("cache_read_input_tokens", 0) for u in self.request_usages)
        cache_create = sum(u.get("cache_creation_input_tokens", 0) for u in self.request_usages)
        return {
            # A request cancelled before its terminal usage delta has unknown
            # final counts (GPT proxy starts are zero placeholders; native
            # starts carry input but output=1), so the sums are a lower bound.
            "unmeasured_requests": len(self.request_usages) - len(self._terminal_requests),
            # Only scoped proxy streams report write pricing coverage. Once
            # reported, a terminal request without it cannot be priced either.
            **({"unpriced_cache_write_requests": (
                len(self._terminal_requests) - sum(self._cache_write_pricing.values())
            )} if self._cache_write_pricing else {}),
            "output_tokens": sum(u.get("output_tokens", 0) for u in self.request_usages),
            "max_request_input_tokens": max(
                u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                + u.get("cache_creation_input_tokens", 0)
                for u in self.request_usages
            ),
            "requests": len(self.request_usages),
            "input_tokens": fresh + cache_read + cache_create,
            "cache_read_tokens": cache_read,
            "cache_creation_tokens": cache_create,
            "requests_with_cache_read": sum(
                1 for u in self.request_usages if u.get("cache_read_input_tokens", 0) > 0
            ),
        }

    def request_record(self) -> dict:
        """The usage fields that cover the whole turn: every request it made,
        and how they split when it moved to the fallback route."""
        totals = self.request_totals()
        if self.route_switch is not None:
            return {
                "turn_request_totals": self.route_switch.turn_totals(totals),
                "route_switch": self.route_switch.payload(totals),
            }
        return {} if totals is None else {"turn_request_totals": totals}

    def reasoning_tokens(self, output_tokens: int) -> tuple[int, str] | None:
        """The turn's reasoning share of output as ``(tokens, source)``.

        Exact when every main-thread request reported it (OpenAI via the
        proxy, or Anthropic's thinking_tokens); otherwise estimated as output
        minus visible output. Clamped to ``0..output``; None when no stream
        was observed.
        """
        if output_tokens <= 0 or not self.request_usages:
            return None
        main_requests = [i for i, src in self._request_sources.items() if src is None]
        if main_requests and all(i in self._main_reasoning for i in main_requests):
            tokens, source = sum(self._main_reasoning[i] for i in main_requests), "exact"
        else:
            tokens = output_tokens - self.visible_output_chars // CHARS_PER_TOKEN
            source = "estimated"
        return min(max(tokens, 0), output_tokens), source

    def with_totals(self, usage: dict | None) -> dict | None:
        """Attach metadata without inventing token counts or a context size."""
        result = dict((self.limits.apply(usage) if self.limits else usage) or {})
        result.update(self.request_record())
        if self.prompt_cache is not None:
            result["prompt_cache"] = self.prompt_cache.snapshot()
        return result or usage

    def publish(
        self,
        seq: int,
        *,
        assistant_usage: dict | None,
        stream_usage: dict | None = None,
    ) -> int:
        """Merge a sparse stream frame and publish a changed live snapshot."""
        if isinstance(stream_usage, dict) and stream_usage:
            self.stream_usage = {**(self.stream_usage or {}), **stream_usage}
        usage = self.bridge._compute_live_usage(
            actual_model=self.actual_model,
            model=self.requested_model,
            bot_context_window=self.context_window,
            compact_threshold=self.compact_threshold,
            latest_assistant_usage=assistant_usage,
            latest_stream_usage=self.stream_usage,
        )
        if usage is None:
            return seq
        if self.limits:
            usage = self.limits.apply(usage)
        resident = usage.get("resident_tokens")
        if isinstance(resident, int):
            self.resident_tokens = resident
        signature = tuple(
            usage.get(key)
            for key in (
                "input_tokens",
                "cache_read_tokens",
                "cache_creation_tokens",
                "output_tokens",
                "resident_tokens",
                "context_window",
                "auto_compact_threshold",
            )
        ) + tuple(sorted((self.request_totals() or {}).items()))
        if signature == self.last_signature:
            return seq
        self.last_signature = signature
        from agent_bridge.events import AgentEventKind

        seq += 1
        self.bridge._publish_event(
            self.request_id,
            self.session_key,
            seq,
            kind=AgentEventKind.USAGE_UPDATE,
            model=self.actual_model or self.requested_model,
            token_usage=self.with_totals(usage),
        )
        return seq


def apply_provider_reported_cost(proxy: ProxyRuns, request_id: str, payload: dict | None) -> dict | None:
    """TASK-2751: prefer the upstream's billed cost (e.g. OpenRouter
    ``usage.cost``) summed over this turn's proxy requests."""
    cost = proxy.reported_costs.get(request_id)
    if payload is None or cost is None:
        return payload
    return {**payload, "total_cost_usd": cost, "cost_source": "provider_reported"}


class ClaudeUsageMixin:
    """Token-usage / context-window extraction for completed and interrupted turns."""

    def _compute_live_usage(
        self,
        *,
        actual_model: str,
        model: str,
        bot_context_window: int | None,
        latest_assistant_usage: dict | None,
        latest_stream_usage: dict | None,
        compact_threshold: int | None = None,
    ) -> dict | None:
        """Build a provider-neutral usage snapshot for one live model iteration."""
        usage = self._compute_interrupted_usage(
            actual_model=actual_model,
            model=model,
            bot_context_window=bot_context_window,
            compact_threshold=compact_threshold,
            latest_assistant_usage=latest_assistant_usage,
            latest_stream_usage=latest_stream_usage,
        )
        if usage is None or int(usage.get("resident_tokens", 0) or 0) <= 0:
            return None
        return {
            **usage,
            "resident_source": "live_iteration_total_input",
            "usage_status": "partial",
        }

    def _compute_interrupted_usage(
        self,
        *,
        actual_model: str,
        model: str,
        bot_context_window: int | None,
        latest_assistant_usage: dict | None,
        latest_stream_usage: dict | None,
        compact_threshold: int | None = None,
    ) -> dict | None:
        """Build an honest usage-so-far payload from the latest model iteration.

        Interrupted turns have no cumulative ``ResultMessage``. The latest
        AssistantMessage/message_delta snapshot is still provider-reported usage,
        so preserve it for the context pill while explicitly labelling the scope
        partial. No snapshot means no payload; this never invents token counts.
        """
        proxy_model = self._model_provider_prefix(actual_model or model) is not None
        snapshot = _pick_iteration_usage(
            latest_assistant_usage,
            latest_stream_usage,
            None,
            proxy_model=proxy_model,
        )
        if not snapshot:
            return None

        input_tokens = int(snapshot.get("input_tokens", 0) or 0)
        cache_read_tokens = int(
            snapshot.get("cache_read_input_tokens", 0)
            or snapshot.get("cache_read_tokens", 0)
            or 0
        )
        cache_creation_tokens = int(
            snapshot.get("cache_creation_input_tokens", 0)
            or snapshot.get("cache_creation_tokens", 0)
            or 0
        )
        output_tokens = int(snapshot.get("output_tokens", 0) or 0)
        resident_tokens = input_tokens + cache_read_tokens + cache_creation_tokens
        if resident_tokens == 0 and output_tokens == 0:
            return None

        usage_for_cost = {
            "input_tokens": input_tokens,
            "cache_read_input_tokens": cache_read_tokens,
            "cache_creation_input_tokens": cache_creation_tokens,
            "output_tokens": output_tokens,
        }
        cost = (
            _estimate_proxy_cost_usd(actual_model or model, usage_for_cost)
            if proxy_model
            else None
        )
        return {
            "input_tokens": input_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            "output_tokens": output_tokens,
            "resident_tokens": resident_tokens,
            "resident_source": "interrupted_iteration_total_input",
            "context_window": effective_context_window(bot_context_window, compact_threshold),
            "total_cost_usd": cost,
            "usage_status": "partial",
        }

    @staticmethod
    async def _read_native_context_usage(sdk_client) -> dict | None:
        if sdk_client is None:
            return None
        started = time.monotonic()
        for attempt in range(1, NATIVE_CONTEXT_READ_ATTEMPTS + 1):
            try:
                # The session lock stays held until teardown: never delay a queued
                # successor by more than these bounded post-DONE control requests.
                usage = dict(await asyncio.wait_for(
                    sdk_client.get_context_usage(), timeout=NATIVE_CONTEXT_READ_TIMEOUT_S
                ))
            except TimeoutError:
                # INFO: these lines are the only view of the tail past the cap.
                logger.info("Native context usage attempt %d/%d timed out after %.0f ms",
                            attempt, NATIVE_CONTEXT_READ_ATTEMPTS,
                            (time.monotonic() - started) * 1000)
                continue
            except Exception as context_error:
                # Errors are not slowness: retrying would only extend the hold.
                logger.info("Native context usage unavailable after %.0f ms: %s: %s",
                            (time.monotonic() - started) * 1000,
                            type(context_error).__name__, context_error)
                return None
            if attempt > 1:
                logger.info("Native context usage recovered on attempt %d after %.0f ms",
                            attempt, (time.monotonic() - started) * 1000)
            return usage
        return None

    def _compute_result_usage(
        self,
        msg,
        *,
        actual_model: str,
        model: str,
        bot_context_window: int | None,
        latest_assistant_usage: dict | None,
        latest_stream_usage: dict | None,
        cost_baseline_usd: float | None,
        compact_threshold: int | None = None,
    ) -> tuple[dict | None, object, object]:
        """Return ``(token_usage_payload, ctx_window, max_output)``.

        ``cost_baseline_usd`` is the session cost before this turn
        (:func:`turn_session_ledger`); ``total_cost_usd`` is this turn's
        cost, never the CLI's running session total (TASK-1054).

        Mirrors the monolith exactly: a failure mid-extraction is swallowed and
        whatever partial ``ctx_window`` / ``max_output`` were resolved (plus a
        ``None`` payload) are returned, so the caller's downstream compact
        override sees the same values it did before the split.
        """
        # Extract token usage + context window for UI surfacing.
        #
        # IMPORTANT: ResultMessage.usage is CUMULATIVE across all
        # internal API iterations in the turn — for a multi-tool-use
        # turn that re-reads cached context on each call, the summed
        # cache_read_input_tokens can exceed the context_window itself
        # and produce nonsense >100% counters in the UI. We instead
        # use the LAST AssistantMessage's per-iteration usage, which
        # represents the model's final view of the context (what the
        # user actually wants to see as "context fullness"). Cumulative
        # output_tokens still come from ResultMessage since they genuinely
        # accumulate across the turn. ResultMessage.total_cost_usd is the
        # whole SESSION's running total, so it is reduced to a turn delta.
        #
        # ResultMessage.model_usage is keyed by model id and exposes
        # the model's contextWindow + maxOutputTokens.
        token_usage_payload: dict | None = None
        ctx_window = None
        max_output = None
        try:
            cumulative_usage = getattr(msg, "usage", None) or {}
            proxy_model = self._model_provider_prefix(
                actual_model or model
            ) is not None
            # Prefer stream message_delta for proxy providers
            # (xAI/ChatGPT/z.ai) — AssistantMessage often keeps
            # message_start zeros or a partial merge.
            iter_usage = _pick_iteration_usage(
                latest_assistant_usage,
                latest_stream_usage,
                cumulative_usage,
                proxy_model=proxy_model,
            )
            # Only an actual AssistantMessage/message_delta snapshot represents
            # one model invocation's resident prompt. ResultMessage.usage is a
            # turn-wide aggregate across tool iterations and must never become a
            # context gauge merely because it was the only available fallback.
            has_iteration_snapshot = any(
                iter_usage is candidate
                for candidate in (latest_assistant_usage, latest_stream_usage)
                if isinstance(candidate, dict)
            )
            model_usage = getattr(msg, "model_usage", None) or {}
            ctx_window = None
            max_output = None
            if isinstance(model_usage, dict):
                # Prefer the actual model we ran on; fall back to any entry.
                mu_entry = (
                    model_usage.get(actual_model)
                    if actual_model
                    else None
                )
                if mu_entry is None and model_usage:
                    mu_entry = next(iter(model_usage.values()), None)
                if isinstance(mu_entry, dict):
                    ctx_window = mu_entry.get("contextWindow")
                    max_output = mu_entry.get("maxOutputTokens")
            # TASK-609: Claude Code defaults unknown (proxy-routed)
            # models to 200k. Override with the app-resolved catalog
            # window for proxy providers only — the CLI never knows
            # xAI/OpenAI/z.ai windows. Direct-Anthropic models keep the
            # SDK's own contextWindow (the app value would agree, and
            # the SDK is authoritative for its native models). On a small
            # window the CLI reports the padded one it was told (TASK-4633).
            if bot_context_window and proxy_model:
                ctx_window = bot_context_window
            ctx_window = effective_context_window(
                int(ctx_window) if ctx_window else None, compact_threshold,
            )
            if iter_usage or ctx_window:
                # z.ai reports input_tokens only in message_delta, so the
                # per-iteration AssistantMessage.usage (iter_usage) carries
                # the message_start value (0). Fall back to the cumulative
                # ResultMessage.usage, which via the SDK's last-non-zero merge
                # holds the real final-context input. No-op for Anthropic,
                # where iter_usage.input_tokens is already >0 (its
                # message_delta sends explicit 0s that updateUsage ignores).
                _input_tokens = int(iter_usage.get("input_tokens", 0) or 0)
                _cache_read = int(
                    iter_usage.get("cache_read_input_tokens", 0) or 0
                )
                _cache_create = int(
                    iter_usage.get("cache_creation_input_tokens", 0) or 0
                )
                # TASK-2272: zero fresh input with cached input is a valid,
                # fully cached final request; only an all-zero snapshot is a
                # placeholder that needs the cumulative fallback.
                if _input_tokens == 0 and _cache_read == 0 and _cache_create == 0:
                    _input_tokens = int(
                        cumulative_usage.get("input_tokens", 0) or 0
                    )
                # If the chosen snapshot still has zero total input but
                # cumulative does not, take cache fields from cumulative too.
                if (
                    _input_tokens + _cache_read + _cache_create
                ) == 0 and isinstance(cumulative_usage, dict):
                    _cache_read = int(
                        cumulative_usage.get(
                            "cache_read_input_tokens", 0
                        )
                        or 0
                    )
                    _cache_create = int(
                        cumulative_usage.get(
                            "cache_creation_input_tokens", 0
                        )
                        or 0
                    )
                _out_tokens = int(
                    cumulative_usage.get("output_tokens", 0) or 0
                )
                if _out_tokens == 0:
                    _out_tokens = int(
                        iter_usage.get("output_tokens", 0) or 0
                    )
                # Cost must be CUMULATIVE across the turn
                # (every internal API iteration billed). Context
                # fullness above is last-iteration only.
                if isinstance(cumulative_usage, dict) and (
                    _usage_input_total(cumulative_usage) > 0
                    or int(cumulative_usage.get("output_tokens", 0) or 0) > 0
                ):
                    usage_for_cost = {
                        "input_tokens": int(
                            cumulative_usage.get("input_tokens", 0) or 0
                        ),
                        "cache_read_input_tokens": int(
                            cumulative_usage.get(
                                "cache_read_input_tokens", 0
                            )
                            or 0
                        ),
                        "cache_creation_input_tokens": int(
                            cumulative_usage.get(
                                "cache_creation_input_tokens", 0
                            )
                            or 0
                        ),
                        "output_tokens": int(
                            cumulative_usage.get("output_tokens", 0)
                            or 0
                        ),
                    }
                else:
                    usage_for_cost = {
                        "input_tokens": _input_tokens,
                        "cache_read_input_tokens": _cache_read,
                        "cache_creation_input_tokens": _cache_create,
                        "output_tokens": _out_tokens,
                    }
                # Prefer provider-accurate cost for proxy models;
                # CLI prices unknowns as Opus-tier ($5/$25).
                cost = _estimate_proxy_cost_usd(
                    actual_model or model, usage_for_cost
                )
                session_cost = getattr(msg, "total_cost_usd", None)
                # The CLI's default price for an unrecognized proxy model is
                # not that provider's cost. Only native Anthropic can use the
                # CLI ledger delta; unpriced proxy turns remain unknown.
                if cost is None and not proxy_model:
                    cost = native_turn_cost_usd(session_cost, cost_baseline_usd)
                token_usage_payload = {
                    "input_tokens": _input_tokens,
                    "cache_read_tokens": _cache_read,
                    "cache_creation_tokens": _cache_create,
                    # Output is still the cumulative turn total — that's
                    # what the user generated overall, regardless of how
                    # many internal iterations produced it.
                    "output_tokens": _out_tokens,
                    "context_window": ctx_window,
                    "max_output_tokens": max_output,
                    "total_cost_usd": cost,
                    # Raw CLI running total, kept for audit; never summed.
                    "session_cost_usd": session_cost
                    if isinstance(session_cost, (int, float))
                    else None,
                }
                if has_iteration_snapshot:
                    token_usage_payload["resident_tokens"] = (
                        _input_tokens + _cache_read + _cache_create
                    )
                    token_usage_payload["resident_source"] = (
                        "final_iteration_total_input"
                    )
                if actual_model and str(actual_model).startswith(
                    ("zai/", "xai/", "moonshot/", "kimi_coding/")
                ):
                    logger.info(
                        "proxy usage: model=%s iter_in=%s stream_in=%s "
                        "cum_in=%s out=%s ctx=%s cost=%s",
                        actual_model,
                        (latest_assistant_usage or {}).get(
                            "input_tokens"
                        )
                        if isinstance(
                            latest_assistant_usage, dict
                        )
                        else None,
                        (latest_stream_usage or {}).get(
                            "input_tokens"
                        )
                        if isinstance(latest_stream_usage, dict)
                        else None,
                        cumulative_usage.get("input_tokens")
                        if isinstance(cumulative_usage, dict)
                        else None,
                        _out_tokens,
                        ctx_window,
                        cost,
                    )
        except Exception:
            logger.warning("This turn is stored without its usage and cost", exc_info=True)

        return token_usage_payload, ctx_window, max_output
