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
# The exact ways to read one value: the command's words, then the options it may
# carry (True when one takes a value). Only its errors reach the bot. A password
# manager's other subcommands can run programs ("op run") and print their output.
_READERS: tuple[tuple[tuple[str, ...], dict[str, bool]], ...] = (
    (("bw-secret",), {"--pass": False, "--user": False, "--uri": False, "--field": True}),
    (("bw", "get", "password"), {}),
    (("bw", "get", "notes"), {}),
    (("op", "read"), {}),
    (("pass", "show"), {}),
    (("gopass", "show"), {"-o": False}),
    (("rbw", "get"), {"--field": True}),
    (("cat",), {}),
)
_SHELL = re.compile(r"[$`;&<>()#\\\r\n]")


def _reads_one_value(words: list[str]) -> bool:
    for command, options in _READERS:
        if tuple(words[:len(command)]) != command:
            continue
        names, rest = [], iter(words[len(command):])
        for word in rest:
            if not word.startswith("-"):
                names.append(word)
            elif word not in options:
                return False
            elif options[word] and next(rest, "-").startswith("-"):
                return False
        return len(names) == 1
    return False


def _shares_a_secret(command: Any) -> bool:
    """Exactly ``<one of _READERS> | bawt-secret --share [MINUTES]``: the key never shows."""
    if not isinstance(command, str) or _SHELL.search(command) or command.count("|") != 1:
        return False
    try:
        # A quoted "|" leaves a quote open on each side, which shlex refuses.
        reader, share = (shlex.split(part) for part in command.split("|"))
    except ValueError:
        return False
    return (_reads_one_value(reader) and share[:2] == ["bawt-secret", "--share"]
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
