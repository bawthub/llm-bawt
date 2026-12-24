"""Every private part of the Claude Agent SDK the bridge reaches into.

The SDK's public API cannot tell the bridge what happened to a message queued
into a running turn, or which process to kill when a Stop hangs. Those need
the SDK's raw frame reader and its CLI process, and an SDK update may move
either. Keep every such access here, so :func:`log_sdk_layout` can name what
moved as soon as the bridge starts.
"""

from __future__ import annotations

import logging
from importlib import metadata
from typing import Any

logger = logging.getLogger(__name__)

# claude-agent-sdk versions whose private layout this module was verified
# against (``client._transport._process``, ``close()`` escalation). The
# claude-code-bridge image floor and uv.lock must agree; the dependency-lock
# test enforces this (TASK-1269). 0.2.189, 0.2.190 (argv --flag=value only) 0.2.193 (sandbox settings merge, --await-initialize on resume), 0.2.194 (opt-in wait_for_background_agents; close() only adds a warning before SIGTERM), 0.2.195 (set_permission_mode returns the mode; transport untouched), 0.2.198 (close() also stops the CLI when a raw asyncio cancel hits it; _transport._process unchanged, our SIGKILL backstop still wins) 0.2.199, 0.2.200 and 0.2.202 (bundled CLI bumps only; Python identical to 0.2.198), 0.2.204 (sandbox-option settings merge only; transport close and _process untouched) leave teardown unchanged.
VERIFIED_SDK_VERSIONS = frozenset(
    {
        "0.2.160",
        "0.2.176",
        "0.2.177",
        "0.2.180",
        "0.2.183",
        "0.2.186",
        "0.2.187",
        "0.2.189",
        "0.2.190",
        "0.2.193",
        "0.2.194",
        "0.2.195",
        "0.2.198",
        "0.2.199",
        "0.2.200",
        "0.2.202",
        "0.2.204",
    }
)


def loaded_sdk_version() -> str | None:
    """Return the installed claude-agent-sdk version, or ``None``."""
    try:
        return metadata.version("claude-agent-sdk")
    except metadata.PackageNotFoundError:
        return None


def missing_sdk_parts() -> list[str]:
    """The private parts this module uses that the installed SDK lacks.

    Builds the SDK's own objects without connecting them: nothing is spawned.
    """
    missing: list[str] = []

    def check(name: str, probe: Any) -> None:
        try:
            present = probe()
        except Exception:
            present = False
        if not present:
            missing.append(name)

    def client_part(name: str) -> bool:
        from claude_agent_sdk import ClaudeSDKClient

        return hasattr(ClaudeSDKClient(), name)

    def query() -> Any:
        from claude_agent_sdk._internal.query import Query

        return Query(transport=None, is_streaming_mode=True)

    def cli_transport() -> Any:
        from claude_agent_sdk import ClaudeAgentOptions
        from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

        return SubprocessCLITransport(prompt="", options=ClaudeAgentOptions())

    def parser() -> bool:
        return parse_frame({"type": "system", "subtype": "init"}) is not None

    check("ClaudeSDKClient._query", lambda: client_part("_query"))
    check("ClaudeSDKClient._transport", lambda: client_part("_transport"))
    check("Query.receive_messages", lambda: callable(query().receive_messages))
    check("Query._send_control_request", lambda: callable(query()._send_control_request))
    check("Query._message_receive", lambda: (
        buffered_frames(query()) == 0 and clone_receive(query()) is not None))
    check("SubprocessCLITransport._process", lambda: hasattr(cli_transport(), "_process"))
    check("message_parser.parse_message", parser)
    return missing


def log_sdk_layout() -> None:
    """Say at startup whether this SDK is one the bridge can steer and stop."""
    version = loaded_sdk_version()
    missing = missing_sdk_parts()
    if missing:
        logger.error(
            "claude-agent-sdk %s lacks parts the bridge needs: %s. Turns, queued "
            "messages or Stop will fail until sdk_internals.py matches this version.",
            version, ", ".join(missing),
        )
    elif version in VERIFIED_SDK_VERSIONS:
        logger.info("claude-agent-sdk %s loaded; its private layout is verified", version)
    else:
        logger.warning(
            "claude-agent-sdk %s loaded; the parts the bridge needs exist, but "
            "run teardown was verified only on %s.",
            version, ", ".join(sorted(VERIFIED_SDK_VERSIONS)),
        )


def query_handle(client: Any) -> Any | None:
    """Return the raw frame ``Query`` of a connected ``ClaudeSDKClient``."""
    try:
        from claude_agent_sdk._internal.query import Query
    except Exception:  # pragma: no cover - SDK layout changed
        return None
    handle = getattr(client, "_query", None)
    return handle if isinstance(handle, Query) else None


def parse_frame(frame: dict[str, Any]) -> Any | None:
    """Parse one raw CLI frame; ``None`` for a type the SDK does not model."""
    from claude_agent_sdk._internal.message_parser import parse_message

    return parse_message(frame)


async def send_control_request(handle: Any, request: dict[str, Any], *, timeout: float) -> Any:
    """Send a CLI control request the SDK has no public method for."""
    return await handle._send_control_request(request, timeout=timeout)


def buffered_frames(handle: Any) -> int | None:
    """Frames the SDK reader has queued but ``messages()`` has not taken yet.

    The SDK has one stdout reader. It awaits every non-control frame into this
    memory stream before it reads the next line, and a ``control_response``
    only wakes its waiter. So when a control receipt resolves, every frame the
    CLI wrote before it has either been taken or is counted here.
    """
    try:
        return int(handle._message_receive.statistics().current_buffer_used)
    except Exception:
        return None


def clone_receive(handle: Any) -> Any | None:
    """A second reader on the SDK's frame buffer, or ``None``.

    ``disconnect()`` closes the SDK's receive side. anyio keeps a shared
    buffer readable while any clone is open, so frames the reader buffered
    before it was cancelled survive the teardown.
    """
    try:
        return handle._message_receive.clone()
    except Exception:
        return None


def cli_process(client: Any) -> Any | None:
    """Return the SDK client's CLI ``Process``; read it before ``disconnect()``."""
    transport = getattr(client, "_transport", None)
    return getattr(transport, "_process", None) if transport is not None else None
