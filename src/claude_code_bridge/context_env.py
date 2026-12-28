"""Context-window env hints for proxy-routed Claude Code turns.

Claude Code sizes its auto-compaction from the model's context window. Native
Claude defaults are model-specific (CLI 2.1.317: bare Opus/Sonnet 5/5.5 and
Fable 5.1 use 1M, Haiku 4.5 uses 200k), independently of our compact policy.
For a model name it doesn't recognise (every proxy-routed upstream:
``local/…``, ``openai_chatgpt/…``, ``xai/…``) it falls back to 200k and
reserves 32k of that for output. When the real window is smaller — a local
Ollama/llama-server model at 64k, say — the CLI never compacts: the upstream
silently drops the oldest messages instead (Ollama ``chatPrompt`` truncation,
verified live on qwen3.8:27b-64k: a 78,332-token prompt went in, 51,516 came
out, no error anywhere, and the model confabulated the dropped tool result).

The CLI honours two env knobs for exactly this case (both verified in the
bundled CLI source):

* ``CLAUDE_CODE_MAX_CONTEXT_TOKENS`` — the real window, applied only to model
  names that don't start with ``claude-``.
* ``CLAUDE_CODE_MAX_OUTPUT_TOKENS`` — the output reserve. It matters because the
  auto-compact threshold is ``min(0.8 * eff, eff - 13000)`` where
  ``eff = window - max_output``. Left at the 32k default on a 64k window the
  threshold lands at ~20k, i.e. compaction every turn; at 8k it lands at ~44k.

The fixed 13000 is too much for a small window (TASK-4633): at 32k it put the
threshold at 15.7k, which an empty chat's own instructions already fill. There
the window we state is padded so the threshold lands on 80% of the usable space,
and ``CLAUDE_CODE_BLOCKING_LIMIT_OVERRIDE`` keeps the CLI's hard stop at the real
limit. Verified on CLI 2.1.357 (``tests/test_small_window_compact_sdk.py``).

``CLAUDE_CODE_AUTO_COMPACT_WINDOW`` is NOT usable for the window itself — the
CLI floors it at 100k. It is used separately (``compact_window_env``) for the
configurable compact threshold, where the CLI takes ``min(model window,
max(100k, value))`` as its auto-compact window on every path, native or proxy.
Thus a capped ``/context`` denominator is not evidence of the model's limit.

The app resolves the true window from the model catalog and sends it down with
every command (TASK-609); this module turns that scalar into env hints. The hint
must be sent for every resolved proxy model, including windows above 200k:
otherwise the CLI's unknown-model fallback compacts large-context models early.
"""

from __future__ import annotations

from agent_bridge.prompt_cache import normalize_prompt_cache_ttl

#: Output reserve = window / OUTPUT_RESERVE_DIVISOR, clamped to the bounds.
OUTPUT_RESERVE_DIVISOR = 8
MIN_OUTPUT_TOKENS = 4_096
MAX_OUTPUT_TOKENS = 16_384

#: The CLI's own margins: it compacts at min(80%, usable - 13000) and refuses to
#: send a prompt within 3000 of the usable space.
CLI_COMPACT_MARGIN = 13_000
CLI_BLOCKING_MARGIN = 3_000
#: Low on purpose, so a character cap stays inside its token room.
BASH_CHARS_PER_TOKEN = 3

MAX_CONTEXT_TOKENS_ENV = "CLAUDE_CODE_MAX_CONTEXT_TOKENS"
MAX_OUTPUT_TOKENS_ENV = "CLAUDE_CODE_MAX_OUTPUT_TOKENS"
BLOCKING_LIMIT_ENV = "CLAUDE_CODE_BLOCKING_LIMIT_OVERRIDE"
MCP_OUTPUT_ENV = "MAX_MCP_OUTPUT_TOKENS"
FILE_READ_OUTPUT_ENV = "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS"
BASH_OUTPUT_ENV = "BASH_MAX_OUTPUT_LENGTH"
AUTO_COMPACT_WINDOW_ENV = "CLAUDE_CODE_AUTO_COMPACT_WINDOW"


def output_reserve_for_window(context_window: int) -> int:
    """Output-token reserve that leaves a usable auto-compact threshold."""
    return max(MIN_OUTPUT_TOKENS, min(MAX_OUTPUT_TOKENS, context_window // OUTPUT_RESERVE_DIVISOR))


def _room_after_compact_point(context_window: int) -> int:
    """Usable tokens left past the compact point, which sits at 80% of them."""
    usable = max(0, context_window - output_reserve_for_window(context_window))
    return usable - usable * 4 // 5


def small_window_padding(context_window: int | None) -> int:
    """Tokens added to the window stated to the CLI; 0 once its margin fits in 20%."""
    if context_window is None or context_window <= 0:
        return 0
    return max(0, CLI_COMPACT_MARGIN - _room_after_compact_point(context_window))


def proxy_context_window_env(context_window: int | None) -> dict[str, str]:
    """Env hints for a resolved proxy model, or ``{}`` when unresolved.

    Claude Code does not recognize provider-qualified proxy model names, so its
    200k fallback is wrong in both directions. Propagate every positive catalog
    window: smaller models must compact before truncation, while larger models
    must not compact prematurely at the fallback threshold.
    """
    if context_window is None or context_window <= 0:
        return {}
    reserve = output_reserve_for_window(context_window)
    padding = small_window_padding(context_window)
    env = {
        MAX_CONTEXT_TOKENS_ENV: str(context_window + padding),
        MAX_OUTPUT_TOKENS_ENV: str(reserve),
    }
    if padding:
        room = _room_after_compact_point(context_window)
        env |= {
            BLOCKING_LIMIT_ENV: str(max(1, context_window - reserve - CLI_BLOCKING_MARGIN)),
            # One tool result must fit in the room left past the compact point.
            MCP_OUTPUT_ENV: str(room),
            FILE_READ_OUTPUT_ENV: str(room),
            BASH_OUTPUT_ENV: str(room * BASH_CHARS_PER_TOKEN),
        }
    return env


def effective_context_window(
    context_window: int | None, compact_threshold: int | None,
) -> int | None:
    """Mirror the CLI's compact-window cap for usage without a native snapshot.

    This is the percentage denominator, not the auto-compact trigger (which
    additionally reserves output space). Unknown model windows stay unknown.
    """
    if context_window is None or context_window <= 0:
        return None
    if compact_threshold is None or compact_threshold <= 0:
        return context_window
    return min(context_window, max(100_000, compact_threshold))


def compact_window_env(compact_threshold: int | None) -> dict[str, str]:
    """Auto-compact window hint for any Claude Code turn, or ``{}`` when unset.

    The app resolves the value (``resolve_compact_threshold``: the bot's own
    size, else its model's, else the global one). The CLI floors it at 100k and caps it at
    the model's context window, so no clamping is duplicated here.
    """
    if compact_threshold is None or compact_threshold <= 0:
        return {}
    return {AUTO_COMPACT_WINDOW_ENV: str(compact_threshold)}


#: Prompt-cache lifetime knob; the bundled CLI accepts exactly "5m" and "1h"
#: and lets it override the subscription/API-key default.
PROMPT_CACHE_TTL_ENV = "CLAUDE_CODE_PROMPT_CACHE_TTL"


def prompt_cache_ttl_env(prompt_cache_ttl: str | None) -> dict[str, str]:
    """Prompt-cache TTL hint for a native turn, or ``{}`` when unset/invalid."""
    ttl = normalize_prompt_cache_ttl(prompt_cache_ttl)
    return {PROMPT_CACHE_TTL_ENV: ttl} if ttl else {}
