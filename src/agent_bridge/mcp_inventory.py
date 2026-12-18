"""Which MCP servers this bridge's agents actually load (TASK-2845).

Built-in servers (and any added by hand to the harness config) connect
directly, not through the remote MCP gateway, so they never appear as
``mcp_servers`` rows. Each bridge reads its harness config, the same file the
agent loads at session start, and reports a public description of every
server to Redis; Settings > MCP servers shows them read-only.

A description carries a server's name, transport and where it points: a URL's
origin, a local command's file name, or the host an ``ssh`` command reaches.
Never headers, tokens, environment, paths, queries or other arguments.
"""

from __future__ import annotations

import json
import logging
import os
import tomllib
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

SCHEMA = 1
MANSION = "mansion"
#: The name both bridge bootstraps register the BawtHub MCP server under.
BAWTHUB_SERVER = "bawthub"
#: Servers the bridge bootstrap writes itself; anything else was added by hand.
MANAGED = {
    "claude": frozenset({BAWTHUB_SERVER, "playwright", "crawl4ai"}),
    "codex": frozenset({BAWTHUB_SERVER, "crawl4ai"}),
}
MAX_SERVERS = 100
_SSH_OPTS_WITH_VALUE = frozenset("bcDEeFIiJLlmOopQRSWw")


def tool_prefix(server: str = BAWTHUB_SERVER) -> str:
    """What the agent harness puts before an MCP server's tool names (TASK-3475).

    Claude Code and Codex both expose a server's tools as
    ``mcp__<server>__<tool>``; skills write the prefix as ``<mcp>``.
    """
    return f"mcp__{server}__"


def tool_names_rule(prefix: str | None = None) -> str:
    """The harness fact behind ``<mcp>``; added to every tool context, override or not."""
    p = prefix or tool_prefix()
    return (
        f"Tool names: here every bawthub tool is named `{p}<tool>`. Skills and "
        f"prompts write that prefix as `<mcp>` (`<mcp>tasks_update`) or leave it off "
        f"(`tasks_update`); either way call `{p}tasks_update`. A bare name fails "
        f"with \"No such tool available\"."
    )


def render_tool_context(body: str, bot_slug: str, user_id: str) -> str:
    """Fill the MCP tool context template and add the tool-name rule (TASK-3475).

    Literal replace: overrides may hold braces. The rule goes after the first
    line (the heading) so a tenant override keeps its text and still gets it.
    """
    filled = body.replace("{bot_slug}", bot_slug).replace("{user_id}", user_id or "the user")
    head, sep, rest = filled.partition("\n")
    if not sep:
        return f"{filled}\n{tool_names_rule()}"
    return f"{head}\n{tool_names_rule()}\n{rest}"


def inventory_key(slot: str, backend: str) -> str:
    return f"agent:mcp_inventory:{slot}:{backend}"


def harness_of(backend: str) -> str:
    return "codex" if backend.startswith("codex") else "claude"


def _origin(url: object) -> str | None:
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    return f"{parts.scheme}://{host}{f':{port}' if port else ''}"


def _ssh_host(args: list) -> str | None:
    """The destination of ``ssh [options] [user@]host [command...]``, host only."""
    skip = False
    for arg in args:
        if not isinstance(arg, str):
            return None
        if skip:
            skip = False
            continue
        if arg.startswith("-"):
            # ``-p 22`` takes the next argument; ``-p22`` and flag clusters don't.
            skip = len(arg) == 2 and arg[1] in _SSH_OPTS_WITH_VALUE
            continue
        host = arg.removeprefix("ssh://").rsplit("@", 1)[-1]
        return host.split(":", 1)[0].split("/", 1)[0] or None
    return None


def describe(name: str, entry: object, harness: str) -> dict | None:
    """One public row, or None for an entry the harness couldn't load either."""
    if not isinstance(entry, dict):
        return None
    if entry.get("enabled") is False or entry.get("disabled") is True:
        return None
    url = entry.get("url")
    command = entry.get("command")
    kind = str(entry.get("type") or "").lower()
    if url is not None:
        target = _origin(url)
        if target is None:
            return None
        transport = "sse" if kind == "sse" or str(url).rstrip("/").endswith("/sse") else "streamable_http"
    elif isinstance(command, str) and command.strip():
        program = PurePath(command.strip()).name
        args = entry.get("args") if isinstance(entry.get("args"), list) else []
        if program == "ssh":
            host = _ssh_host(args)
            target = f"ssh {host}" if host else "ssh"
        else:
            target = program
        transport = "stdio"
    else:
        return None
    return {"name": name[:64], "transport": transport, "target": target,
            "built_in": name in MANAGED[harness]}


def read_entries(harness: str, home: Path | None = None) -> dict:
    """The raw ``{name: entry}`` map from the harness's own config file."""
    if harness == "codex":
        path = Path(os.getenv("CODEX_HOME") or (home or Path.home()) / ".codex") / "config.toml"
        try:
            data = tomllib.loads(path.read_text())
        except FileNotFoundError:
            return {}
        servers = data.get("mcp_servers")
    else:
        path = (home or Path.home()) / ".claude" / "settings.json"
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            return {}
        servers = data.get("mcpServers") if isinstance(data, dict) else None
    return servers if isinstance(servers, dict) else {}


def collect(backend: str, home: Path | None = None) -> dict:
    harness = harness_of(backend)
    rows = [row for name, entry in sorted(read_entries(harness, home).items())
            if isinstance(name, str) and (row := describe(name, entry, harness))]
    return {"schema": SCHEMA, "harness": harness, "servers": rows[:MAX_SERVERS],
            "reported_at": datetime.now(UTC).isoformat()}


async def publish(redis: Any, slot: str, backend: str, ttl_s: int | None) -> None:
    """Report this bridge's servers; a house's report lapses with its lease."""
    import asyncio

    record = await asyncio.to_thread(collect, backend)
    await redis.set(inventory_key(slot, backend), json.dumps(record), ex=ttl_s)
