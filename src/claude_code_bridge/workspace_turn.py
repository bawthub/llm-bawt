"""Runs a turn's CLI in the bots' workspace instead of in this container.

The turn is set up as usual, then :func:`at_the_door` changes where it goes: the CLI is a
relay to the program over there, and everything it calls is an address at the door. What
says who is asking and who pays moves from the CLI's settings to the door's side, so the
bot's commands only ever see a token that ends with the turn.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from pathlib import Path

from claude_agent_sdk import ClaudeAgentOptions

from agent_bridge import deleted_chats
from agent_bridge.bot_workspace import gone as deleted_bots
from agent_bridge.bot_workspace import relay
from agent_bridge.bot_workspace.door_pass import (
    MCP_CALLS,
    TOKEN_HEADER,
    Opening,
    Pass,
    WorkspaceUnavailable,
    serve_passes,
)
from agent_bridge.bot_workspace.hub import WorkspaceHub, load_or_make_secret
from agent_bridge.bot_workspace.users import home_of, private_digest, project_of

from .native_auth import GATEWAY_API_KEY, GATEWAY_LOGIN, PROXY_LOGIN
from .proxy.turn_pass import MODEL_CALLS, MODEL_ENV, turn_headers, turn_models
from .turn_activity import WorkspaceActivityProbe
from .workspace_door import DOOR_PORT, Door
from .workspace_sessions import WorkspaceSessions, forget_bots, project_folder

SECRET_FILE_ENV = "BAWT_WORKSPACE_SECRET_FILE"
_LOGINS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")
_STAND_INS = frozenset({GATEWAY_LOGIN, GATEWAY_API_KEY, PROXY_LOGIN})
#: The variables that may cross. A new one stays here until it is named.
CROSSING = (
    *_LOGINS, *MODEL_ENV,
    "ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS", "BASH_MAX_OUTPUT_LENGTH",
    "CLAUDE_AGENT_SDK_VERSION", "CLAUDE_CODE_AUTO_COMPACT_WINDOW", "CLAUDE_CODE_BLOCKING_LIMIT_OVERRIDE",
    "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE", "CLAUDE_CODE_ENABLE_TELEMETRY",
    "CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS", "CLAUDE_CODE_ENABLE_FINE_GRAINED_TOOL_STREAMING",
    "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_PROMPT_CACHE_TTL",
    "CLAUDE_CODE_SDK_READS_SESSION_STATE", "CLAUDE_CODE_THRIFTY_SONIC",
    "CLAUDE_CONFIG_DIR", "DISABLE_ERROR_REPORTING", "DISABLE_TELEMETRY", "MAX_MCP_OUTPUT_TOKENS",
    "MCP_TOOL_TIMEOUT",
)


def openings_for(options: ClaudeAgentOptions) -> dict[str, Opening]:
    """What this turn may call, taken from the settings it would have had in the bridge."""
    env = options.env
    base = env.get("ANTHROPIC_BASE_URL")
    if not base:
        raise RuntimeError("this bridge's local proxy isn't running, and a turn in the workspace needs it")
    headers = turn_headers(env)
    openings = {"model": Opening(
        base.rstrip("/"), MODEL_CALLS, headers,
        # The proxy picks the account by the model's name; a native address is one account's own.
        models=turn_models(options) if headers else None,
    )}
    for name, server in _servers(options).items():
        openings[f"mcp-{name}"] = Opening(server["url"].rstrip("/"), MCP_CALLS, server.get("headers") or {})
    return openings


def _servers(options: ClaudeAgentOptions) -> dict[str, dict]:
    servers = options.mcp_servers
    if not isinstance(servers, dict) or any(server.get("type") != "http" for server in servers.values()):
        raise RuntimeError("only MCP servers with an http address work from the workspace")
    return servers


def at_the_door(options: ClaudeAgentOptions, *, key: str, door: str, token: str, program: Path,
                copy: Path | None = None) -> ClaudeAgentOptions:
    """``options`` for the CLI in the workspace, as the user of ``key``.

    ``copy``: the bridge's copy of the session to resume, when the workspace may not have it.
    """
    project = project_of(key)
    private_home = Path(options.env["CLAUDE_CONFIG_DIR"]) if private_digest(key) else None
    config = home_of(key) / ".claude"
    env = {
        **options.env,
        # Anything but a stand-in is a real login, and stays here.
        **{name: value if (value := options.env.get(name, "")) in _STAND_INS else "" for name in _LOGINS},
        "ANTHROPIC_BASE_URL": f"{door}/model",
        "ANTHROPIC_CUSTOM_HEADERS": f"{TOKEN_HEADER}: {token}",
        "CLAUDE_CONFIG_DIR": str(config),
        relay.PROGRAM: "claude",
        relay.SESSION_KEY: key,
        relay.PASSED: ",".join(CROSSING),
        relay.SESSION_FROM: str(copy or ""),
        relay.SESSION_TO: f".claude/projects/{project_folder(project)}/{options.resume}.jsonl",
    }
    return replace(
        options,
        env=env,
        cli_path=program,
        cwd=None,  # the folder is over there; the workspace starts the program in it
        add_dirs=[],
        mcp_servers={name: {"type": "http", "url": f"{door}/mcp-{name}", "headers": {TOKEN_HEADER: token}}
                     for name in _servers(options)},
        session_store=WorkspaceSessions(key, private_home),
        # The SDK sends this only to the CLI it knows. Without it, a tool call left over
        # from the last turn can run before our hooks are in place.
        extra_args={**options.extra_args, **({"await-initialize": None} if options.resume else {})},
    )


class Workspace:
    """This bridge's side of the bots' workspace."""

    def __init__(self, hub: WorkspaceHub, door: Door, *, door_port: int = DOOR_PORT,
                 gone: Path | None = None) -> None:
        self._gone = gone
        self._hub = hub
        self._door = door
        self._door_port = door_port
        self._programs: Path | None = None
        self._passes: asyncio.Server | None = None

    @classmethod
    def from_env(cls) -> Workspace:
        secret = Path(os.environ[SECRET_FILE_ENV])
        return cls(WorkspaceHub(load_or_make_secret(secret)), Door(), gone=secret.with_name(deleted_bots.FILE))

    def forget(self, names: frozenset[str]) -> None:
        """Delete what these bots left, here now and there within seconds of being up."""
        assert self._gone is not None
        deleted_bots.keep(names, self._gone)
        forget_bots(names)

    def forget_chats(self, ids: frozenset[str]) -> None:
        """Have the workspace delete its own transcripts of these chats."""
        if self._gone is not None:
            deleted_bots.keep(ids, self._gone.with_name(deleted_chats.FILE))

    def forgot_chats(self, ids: frozenset[str]) -> bool:
        """Whether the workspace says it has."""
        return self._gone is None or self._hub.forgotten_chats == deleted_chats.digest(ids)

    async def start(self) -> None:
        if self._gone:  # take no copies of theirs before the next list comes
            await asyncio.to_thread(forget_bots, deleted_bots.read(self._gone))
        # The SDK takes one path, so the relay gets a file of its own to start from.
        self._programs = Path(tempfile.mkdtemp(prefix="bawt-relay-"))
        program = self._program
        program.write_text(f"#!{sys.executable} -P\nfrom agent_bridge.bot_workspace.relay import main\n\nmain()\n")
        program.chmod(0o700)
        self._door_port = await self._door.start(port=self._door_port)
        await self._hub.start()
        self._passes = await serve_passes(self._pass)

    async def close(self) -> None:
        if self._passes:
            self._passes.close()
        await self._hub.close()
        await self._door.close()
        if self._programs:
            shutil.rmtree(self._programs, ignore_errors=True)

    def activity(self, key: str) -> WorkspaceActivityProbe:
        """What tells a working turn of ``key`` from a stuck one."""
        return WorkspaceActivityProbe(lambda: self._hub.work.get(key))

    async def ready(self) -> None:
        if not await self._hub.wait():
            raise WorkspaceUnavailable

    @contextmanager
    def turn(self, options: ClaudeAgentOptions, key: str, copy: Path | None = None) -> Iterator[ClaudeAgentOptions]:
        """The options for one run there. Its token stops working when the block ends."""
        with self._door.grant(openings_for(options)) as token:
            yield at_the_door(options, key=key, token=token, copy=copy, program=self._program, door=self._address)

    @asynccontextmanager
    async def _pass(self, openings: Mapping[str, Opening]) -> AsyncIterator[Pass]:
        """The same for a turn of the Codex bridge."""
        await self.ready()
        with self._door.grant(openings) as token:
            yield Pass(token, self._address, str(self._program))

    @property
    def _program(self) -> Path:
        assert self._programs is not None
        return self._programs / "relay"

    @property
    def _address(self) -> str:
        return f"http://{self._hub.address}:{self._door_port}"


__all__ = ["Workspace", "WorkspaceUnavailable", "at_the_door", "openings_for"]
