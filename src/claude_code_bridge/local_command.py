"""Reply text from Claude Code's local slash commands (TASK-3539).

A built-in command such as ``/recap`` runs inside the CLI and prints its
result as ``<local-command-stdout>…</local-command-stdout>`` instead of
streaming an assistant message. Without this the turn ends with no text
and the app records it as "no output".
"""

from __future__ import annotations

import re

_STDOUT = re.compile(
    r"<local-command-stdout>(.*?)</local-command-stdout>", re.DOTALL,
)


def stdout_text(raw: object) -> str:
    """The command's stdout from a ``<local-command-stdout>`` payload."""
    if not isinstance(raw, str):
        return ""
    found = _STDOUT.findall(raw)
    return "\n\n".join(part.strip() for part in found if part.strip())


def local_command_text(msg: object) -> str:
    """Stdout carried by an SDK message, or "" when it carries none.

    The CLI reports it as a ``system``/``local_command`` message, or as a
    user message whose string content holds the tagged stdout.
    """
    data = getattr(msg, "data", None)
    if isinstance(data, dict) and data.get("subtype") == "local_command":
        return stdout_text(data.get("content"))
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        return stdout_text(content)
    return ""


def result_fallback_text(msg: object) -> str:
    """A terminal ``ResultMessage.result`` used only when nothing streamed."""
    raw = getattr(msg, "result", None)
    if not isinstance(raw, str):
        return ""
    return stdout_text(raw) or raw.strip()
