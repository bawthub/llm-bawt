"""The line that ends a reply the model had to stop at its limit (TASK-4323).

Such a reply is finished, not failed: its text stays and this note follows it.
The note is ordinary reply text, so the live chat, the saved message and another
bot reading the reply all get the same words. The bot's own model never reads it
back (``memory.cut_off_text``). Every reply goes through here; the
client, or the local model bridge, only reports why it stopped. The coding agents
report nothing, so they get no note.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Iterator

from ..clients.usage_hook import last_finish_reason, ran_out_of_room
from ..memory.cut_off_text import CUT_OFF_NOTE
from .blank_reply import is_blank
from .tool_round import TOOL_LIMIT_REPLY

_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")


def _open_fence(text: str) -> str | None:
    """The marker of a code block ``text`` leaves open, or None."""
    marker = None
    for line in text.splitlines():
        match = _FENCE.match(line)
        if match is None:
            continue
        run, rest = match.groups()
        if marker is None:
            if run[0] == "~" or "`" not in rest:  # else it is inline code
                marker = run
        elif run[0] == marker[0] and len(run) >= len(marker) and not rest.strip():
            marker = None
    return marker


def cut_off_ending(text: str, note: str = CUT_OFF_NOTE) -> str:
    """What follows ``text`` when it stopped early; empty when it says nothing."""
    if is_blank(text):
        return ""
    # Inside an open code block the note would read as code.
    fence = _open_fence(text)
    return f"\n{fence}\n\n{note}" if fence else f"\n\n{note}"


def with_cut_off_note(stream: Iterable[Any]) -> Iterator[Any]:
    """``stream``, then the note if its last reply has text and stopped at its limit."""
    last_finish_reason.set(None)
    text = last = ""
    try:
        for item in stream:
            if isinstance(item, str):
                text += item
                last = item
            yield item
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
    # The tool-limit reply is ours and complete, whatever the model's last call did.
    if last != TOOL_LIMIT_REPLY and ran_out_of_room() and (note := cut_off_ending(text)):
        yield note
