"""How much of a model's window a Claude Code session can really use.

Shared by the bridge, which states these limits to the CLI, and the app, which
must not resume or seed a chat that breaks them.
"""

from __future__ import annotations

#: Output reserve = window / OUTPUT_RESERVE_DIVISOR, clamped to the bounds.
OUTPUT_RESERVE_DIVISOR = 8
MIN_OUTPUT_TOKENS = 4_096
MAX_OUTPUT_TOKENS = 16_384

#: The CLI refuses to send a prompt within this many tokens of the usable space.
CLI_BLOCKING_MARGIN = 3_000

#: An agent session's own instructions and tools before anyone has written
#: (15,350 measured on a new install, TASK-4633).
AGENT_BASE_TOKENS = 16_000
MIN_SEED_TOKENS = 1_000

#: A local model with less than this has room for the instructions and a chat only
#: when the long optional parts are left out: skills and the full tour (TASK-5044).
ROOMY_LOCAL_WINDOW = 64 * 1024


def short_on_room(context_window: int | None) -> bool:
    """Whether a local model's window is too small for those; an unknown one is not."""
    return 0 < (context_window or 0) < ROOMY_LOCAL_WINDOW


def output_reserve_for_window(context_window: int) -> int:
    """Output-token reserve that leaves a usable auto-compact threshold."""
    return max(MIN_OUTPUT_TOKENS, min(MAX_OUTPUT_TOKENS, context_window // OUTPUT_RESERVE_DIVISOR))


def usable_tokens(context_window: int) -> int:
    return max(0, context_window - output_reserve_for_window(context_window))


def compact_point(context_window: int) -> int:
    """Where a session compacts: 80% of the usable space."""
    return usable_tokens(context_window) * 4 // 5


def largest_prompt(context_window: int) -> int:
    """The biggest prompt the model can take and still have room to answer."""
    return max(1, usable_tokens(context_window) - CLI_BLOCKING_MARGIN)


def largest_agent_seed(context_window: int) -> int:
    """History a new agent session may start from: half of what the instructions
    leave before the compact point, so the chat has room to go on."""
    return max(MIN_SEED_TOKENS, (compact_point(context_window) - AGENT_BASE_TOKENS) // 2)
