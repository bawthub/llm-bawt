"""Whether a turn has only handled a provider key so far (TASK-4695).

An admin's plain request lets a bot add a key without an Approve card. A web
page, email or file the bot read on the way could have picked the key, and a
shell can read any of them, so the list of tools that keep the request is
closed: each of these returns BawtHub's own words or nothing.
"""

from __future__ import annotations

import re
import shlex
from typing import Any

KEY_TOOL = "mcp__bawthub__provider_key"
_TOOLS = frozenset({KEY_TOOL, "mcp__bawthub__secret_request", "mcp__bawthub__tasks_associate_current", "Skill"})
_OWN_TOOLS = re.compile(r"select:mcp__bawthub__\w+(?:,mcp__bawthub__\w+)*")
# Password managers, and cat for a key in a file. Only their errors reach the
# bot; a shell, an interpreter or curl could print what it fetched there.
_READERS = frozenset({"bw-secret", "bw", "op", "pass", "gopass", "rbw", "cat"})
_SHELL = re.compile(r"[$`;&<>()#\\\r\n]")


def _shares_a_secret(command: Any) -> bool:
    """Exactly ``<password manager> ... | bawt-secret --share [MINUTES]``: the key never shows."""
    if not isinstance(command, str) or _SHELL.search(command) or command.count("|") != 1:
        return False
    try:
        # A quoted "|" leaves a quote open on each side, which shlex refuses.
        reader, share = (shlex.split(part) for part in command.split("|"))
    except ValueError:
        return False
    return (bool(reader) and reader[0] in _READERS and share[:2] == ["bawt-secret", "--share"]
            and (len(share) == 2 or (len(share) == 3 and share[2].isdecimal())))


class KeySteps:
    """One turn's answer; the first other tool ends it for good."""

    def __init__(self) -> None:
        self.only = True

    def note(self, tool_name: Any, tool_input: Any) -> None:
        """Count a tool that is about to run."""
        asked = tool_input if isinstance(tool_input, dict) else {}
        if tool_name == "Bash":
            fine = _shares_a_secret(asked.get("command"))
        elif tool_name == "ToolSearch":
            # Another server's tool descriptions are its own words.
            fine = bool(_OWN_TOOLS.fullmatch(str(asked.get("query") or "").strip()))
        else:
            fine = tool_name in _TOOLS
        self.only = self.only and fine


__all__ = ["KEY_TOOL", "KeySteps"]
