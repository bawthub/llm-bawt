"""A turn's pass to the local proxy: its own account, and only while it runs (TASK-4898).

The proxy listens on this container's loopback, which every bot's shell shares, and the
address, model and headers of a request pick the account that pays. So the server on the
port takes model calls only under ``/turn/<token>``. The token stands for one turn's
account; the headers that choose who pays come from the pass, whatever the caller sends.

The turn's own shell can read its token, and spend on the account it was given anyway.
Turns share one system user, so a shell that reads another running turn's environment can
use that turn's pass too. Bots' workspace turns can't: they hold a token for the door.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

if TYPE_CHECKING:
    from claude_agent_sdk import ClaudeAgentOptions

MODEL_CALLS = frozenset({("POST", "v1/messages"), ("POST", "v1/messages/count_tokens")})
#: The variables that name a model the CLI may ask for besides the turn's own.
MODEL_ENV = (
    "ANTHROPIC_SMALL_FAST_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_FABLE_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
)
_PREFIX = "/turn/"
_OWN_HEADERS = b"x-llm-bawt-"
#: Served without a pass: neither reaches a model account.
_OPEN = ("/healthz", "/browser/")
_SCOPE_KEY = "bawt_turn_pass"


def turn_headers(env: Mapping[str, str]) -> dict[str, str]:
    """The headers this turn's CLI was given for its model calls."""
    return dict(line.split(": ", 1) for line in env.get("ANTHROPIC_CUSTOM_HEADERS", "").splitlines())


def turn_models(options: ClaudeAgentOptions) -> frozenset[str]:
    return frozenset({options.model or "", *(options.env[name] for name in MODEL_ENV if name in options.env)})


@dataclass(frozen=True)
class TurnPass:
    #: The path of the turn's account: ``/claude-oauth/account/2``, or empty for a model by name.
    route: str
    #: The providers a model may name on the empty route.
    providers: frozenset[str] = frozenset()
    headers: Mapping[str, str] = field(default_factory=dict)
    local_answer_only: bool = False


def local_answer_only(request: Request) -> bool:
    given: TurnPass | None = getattr(request, "scope", {}).get(_SCOPE_KEY)
    return given is not None and given.local_answer_only


def allows_provider(request: Request, provider: str) -> bool:
    """Whether this request's turn may use ``provider``'s account."""
    given: TurnPass | None = getattr(request, "scope", {}).get(_SCOPE_KEY)
    return given is None or provider in given.providers


class TurnPasses:
    """The proxy app as the port serves it. An ASGI app."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app
        self._passes: dict[str, TurnPass] = {}

    @contextmanager
    def issue(self, given: TurnPass) -> Iterator[str]:
        """The path that stands for this pass until the block ends."""
        token = secrets.token_urlsafe(32)
        self._passes[token] = given
        try:
            yield f"{_PREFIX}{token}"
        finally:
            del self._passes[token]

    @contextmanager
    def turn(self, options: ClaudeAgentOptions, base_url: str, *, local_answer_only: bool = False) -> Iterator[ClaudeAgentOptions]:
        """``options`` with a pass in the address, for a CLI that calls the proxy at ``base_url``."""
        address = options.env.get("ANTHROPIC_BASE_URL") or ""
        if not address.startswith(base_url):
            yield options  # a standalone bridge's own login goes straight to Anthropic
            return
        route = address.removeprefix(base_url)
        given = TurnPass(
            route,
            frozenset() if route else frozenset(model.partition("/")[0] for model in turn_models(options)),
            turn_headers(options.env),
            local_answer_only=local_answer_only,
        )
        with self.issue(given) as path:
            yield replace(options, env={**options.env, "ANTHROPIC_BASE_URL": f"{base_url}{path}{route}"})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and not scope["path"].startswith(_OPEN):
            allowed = self._allowed(scope)
            if allowed is None:
                await _refused()(scope, receive, send)
                return
            scope = allowed
        await self._app(scope, receive, send)

    def _allowed(self, scope: Scope) -> Scope | None:
        """The request as the proxy should see it, or None without a pass for it."""
        path: str = scope["path"]
        if not path.startswith(_PREFIX):
            return None
        token, _, rest = path.removeprefix(_PREFIX).partition("/")
        given = self._passes.get(token)
        if given is None or (scope["method"], rest) not in {
                (method, f"{given.route}/{call}".removeprefix("/")) for method, call in MODEL_CALLS}:
            return None
        headers = [(name, value) for name, value in scope["headers"] if not name.lower().startswith(_OWN_HEADERS)]
        headers += [(name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in given.headers.items()]
        return {**scope, "path": f"/{rest}", "raw_path": f"/{rest}".encode(), "headers": headers, _SCOPE_KEY: given}


def _refused() -> JSONResponse:
    return JSONResponse(status_code=403, content={"type": "error", "error": {
        "type": "permission_error",
        "message": "This turn has ended, or was not given that model account.",
    }})
