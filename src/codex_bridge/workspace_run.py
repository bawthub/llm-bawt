"""One Codex run in the bots' workspace instead of in this bridge.

Codex runs there without a login: its model calls and tool servers go to the door, which
adds the account and the turn's identity on this side.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

from agent_bridge.bot_workspace import relay
from agent_bridge.bot_workspace.door_pass import MCP_CALLS, TOKEN_HEADER, Opening, door_pass
from agent_bridge.bot_workspace.users import home_of, project_of
from agent_bridge.computer_lock import CODEX_DESKTOP_FEATURES
from agent_bridge.mcp_call_context import (
    MCP_REQUEST_CONTEXT_ENV,
    MCP_REQUEST_CONTEXT_HEADER,
    MCP_TASK_TURN_CONTEXT_ENV,
)
from agent_bridge.mcp_inventory import BAWTHUB_SERVER
from agent_bridge.remote_mcp import TURN_HEADER, gateway_url

from .local_plugins import bawthub_mcp_url
from .transport import ORIGINATOR_ENV, codex_executable, codex_process_env, validate_auth_json

logger = logging.getLogger(__name__)

_ACCOUNT = "https://chatgpt.com/backend-api/codex"
_MODEL_CALLS = frozenset({("POST", "responses"), ("POST", "responses/compact")})
_TOKEN_ENV = "BAWT_DOOR_TOKEN"
_MODELS_FILE = ".codex/models.json"


@dataclass(frozen=True)
class WorkspaceRun:
    program: str
    environment: dict[str, str]
    overrides: tuple[str, ...]
    #: The folder over there that the thread works in.
    cwd: str


def openings_for(environment: Mapping[str, str], remote_mcp: Iterable[str]) -> dict[str, Opening]:
    """What this turn may call, as the account and the turn it would have been in the bridge."""
    login = validate_auth_json()
    tokens = login.get("tokens") or {}
    headers = {"Authorization": f"Bearer {tokens.get('access_token') or login.get('access_token')}"}
    if account := tokens.get("account_id"):
        headers["chatgpt-account-id"] = account
    turn = {header: environment[name] for header, name in (
        (TURN_HEADER, MCP_TASK_TURN_CONTEXT_ENV), (MCP_REQUEST_CONTEXT_HEADER, MCP_REQUEST_CONTEXT_ENV),
    ) if name in environment}
    bawthub = bawthub_mcp_url()
    openings = {
        "model": Opening(_ACCOUNT, _MODEL_CALLS, headers),
        f"mcp-{BAWTHUB_SERVER}": Opening(bawthub, MCP_CALLS, turn),
    }
    for slug in remote_mcp:
        openings.setdefault(f"mcp-{slug}", Opening(
            gateway_url(bawthub, slug), MCP_CALLS, {k: v for k, v in turn.items() if k == TURN_HEADER}))
    return openings


def overrides_for(openings: Iterable[str], door: str, models_file: str | None) -> tuple[str, ...]:
    """The ``--config`` values that send every call of this run to the door."""
    at_the_door = f'{{"{TOKEN_HEADER}"="{_TOKEN_ENV}"}}'
    out = [
        'model_provider="bawthub"',
        # Codex treats a provider with this name as OpenAI's own.
        f'model_providers.bawthub={{name="OpenAI",base_url="{door}/model",wire_api="responses",'
        "requires_openai_auth=false,supports_websockets=false,"
        f'http_headers={{version="{_codex_version()}"}},env_http_headers={at_the_door}}}',
        # Nothing listens there: codex's side calls for an account end at the door.
        f'chatgpt_base_url="{door}/closed"',
        f'shell_environment_policy.filters={{{_TOKEN_ENV}="exclude"}}',
        *(f"features.{name}=false" for name in CODEX_DESKTOP_FEATURES),
    ]
    for name in openings:
        if name.startswith("mcp-"):
            server = f"mcp_servers.{name.removeprefix('mcp-')}"
            out += [f'{server}.url="{door}/{name}"', f"{server}.env_http_headers={at_the_door}"]
    if models_file:
        out.append(f"model_catalog_json={json.dumps(models_file)}")
    return tuple(out)


def _codex_version() -> str:
    try:
        return version("openai-codex-cli-bin")
    except PackageNotFoundError:
        return "0.0.0"


async def _models(environment: Mapping[str, str]) -> bytes | None:
    """The account's model list, which codex can't fetch without a login."""
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            codex_executable(), "debug", "models", env=codex_process_env(environment),
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(process.communicate(), 15)
        if process.returncode == 0 and json.loads(out).get("models"):
            return out
    except (OSError, ValueError, TimeoutError):
        pass
    finally:
        if process and process.returncode is None:
            process.kill()
            await process.wait()
    logger.warning("no model list for the workspace; codex uses the one it came with")
    return None


@asynccontextmanager
async def workspace_run(
    key: str, environment: Mapping[str, str], *, remote_mcp: Iterable[str] = (), overrides: Iterable[str] = (),
) -> AsyncIterator[WorkspaceRun]:
    """How to start codex as the user of ``key``. What it may call ends with the block."""
    openings = openings_for(environment, remote_mcp)
    async with door_pass(openings) as given:
        models = await _models(environment)
        with tempfile.NamedTemporaryFile(prefix="bawt-models-") as file:
            file.write(models or b"")
            file.flush()
            yield WorkspaceRun(
                program=given.program,
                environment={
                    **environment,
                    _TOKEN_ENV: given.token,
                    relay.PROGRAM: "codex",
                    relay.SESSION_KEY: key,
                    relay.PASSED: f"{ORIGINATOR_ENV},{_TOKEN_ENV}",
                    relay.SESSION_FROM: file.name if models else "",
                    relay.SESSION_TO: _MODELS_FILE,
                },
                overrides=(*overrides, *overrides_for(
                    openings, given.door, os.path.join(home_of(key), _MODELS_FILE) if models else None)),
                cwd=str(project_of(key)),
            )


__all__ = ["WorkspaceRun", "openings_for", "overrides_for", "workspace_run"]
