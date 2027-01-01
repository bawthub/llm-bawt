"""The service-bearer dependency for BawtHub-only routes (TASK-1472).

Routes BawtHub's server calls with the exported service token. The bridges don't
mount the token, so a bot can't present it; a bot reaches only the routes listed
in ``llm_bawt/bot_admin_access``, by its signed turn (TASK-3840). Use as a router
dependency so the bearer is checked before anything else, including body
parsing (parse bodies in the handler, not as declared parameters).
"""

from __future__ import annotations

from typing import Annotated, TypeVar

from fastapi import Depends, Header, HTTPException, Request
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool

from llm_bawt.api_auth.middleware import WEB_SERVER
from llm_bawt.bawthub_auth import TokenCheck, service_token_source
from llm_bawt import bot_admin_access
from llm_bawt.task_turn_context import (
    TASK_TURN_CONTEXT_HEADER,
    TaskTurnContextError,
    open_task_turn_context,
)

NO_STORE = {"Cache-Control": "no-store"}
WEB_USER_HEADER = "X-BawtHub-User"
WEB_ADMIN_HEADER = "X-BawtHub-Admin"

Body = TypeVar("Body", bound=BaseModel)


def web_user(request: Request) -> str | None:
    """The user BawtHub's web server checked this request belongs to, or None.

    Believed only with the web server's own API key, so a ``user_id`` any other
    caller names, a bot's turn, or an install with API auth off gives None.
    """
    if getattr(request.state, "api_principal", None) != WEB_SERVER:
        return None
    named = request.headers.getlist(WEB_USER_HEADER)
    return (named[0].strip() or None) if len(named) == 1 else None


def limited_to(request: Request) -> str | None:
    """The one person whose records this request may reach; None is not limited.

    A signed-in person is kept to their own records unless BawtHub says they are
    an admin. Bots and internal callers are not signed-in people (``web_user``).
    """
    user = web_user(request)
    return None if user and request.headers.getlist(WEB_ADMIN_HEADER) == ["1"] else user


def media_admin(request: Request) -> str | None:
    """An unrestricted service or bot is not a signed-in admin."""
    return web_user(request) if limited_to(request) is None else None


#: The ``limited_to`` person, as a route parameter: ``limited: LimitedTo = None``.
LimitedTo = Annotated[str | None, Depends(limited_to)]


def refuse_non_admin(limited: LimitedTo = None) -> None:
    """A route dependency for a read whose whole reply is an admin's."""
    if limited is not None:
        raise HTTPException(403, {"code": "admin_required", "message": "Only an admin can open this."},
                            headers=NO_STORE)


def change_limited_to(request: Request) -> str | None:
    """:func:`limited_to` for a change behind the service bearer.

    That bearer already proves BawtHub sent it, so a named person who isn't an
    admin is kept to their own even where ``web_user`` can't tell: with API auth
    off, or before the web server has its own key.
    """
    named = request.headers.getlist(WEB_USER_HEADER)
    return None if not named or request.headers.getlist(WEB_ADMIN_HEADER) == ["1"] else ",".join(named)


def check_service_bearer(authorization: str | None) -> None:
    """Refuse unless ``authorization`` is BawtHub's service bearer."""
    result = service_token_source().check(authorization)
    if result is TokenCheck.OK:
        return
    if result is TokenCheck.UNCONFIGURED:
        raise HTTPException(503, "service_token_unconfigured", headers=NO_STORE)
    raise HTTPException(401, "unauthorized", headers={**NO_STORE, "WWW-Authenticate": "Bearer"})


async def require_service_token(request: Request, authorization: str | None = Header(default=None)) -> None:
    """BawtHub's service bearer, or a bot's signed turn on a route opened to bots.

    The second caller exists only where ``bot_admin_access.runs_unasked`` allows
    it (TASK-3840, TASK-5139); ``llm_bawt/bot_admin_access`` lists its routes.
    Otherwise those routes tell the bot how to ask for the one change.
    """
    capability = request.headers.get(TASK_TURN_CONTEXT_HEADER)
    if authorization is None and capability and await _bot_admitted(request, capability):
        return
    await run_in_threadpool(check_service_bearer, authorization)


async def _bot_admitted(request: Request, capability: str) -> bool:
    try:
        turn = open_task_turn_context(capability)
    except TaskTurnContextError:
        return False
    if not await run_in_threadpool(bot_admin_access.runs_unasked, turn.user_id, request.method, request.scope["path"]):
        if ask := bot_admin_access.ask_first(request.method, request.scope["path"]):
            raise ask
        return False
    await run_in_threadpool(bot_admin_access.authorize, turn, request.method, request.scope["path"],
                            request.query_params.multi_items(), await request.body())
    return True


async def require_mutation_service_token(
    request: Request, authorization: str | None = Header(default=None),
) -> None:
    """History/memory mutations need BawtHub's service bearer (TASK-2279)."""
    await require_service_token(request, authorization)


async def read_body(request: Request, model: type[Body]) -> Body:
    """The request body as ``model``, parsed after the caller's auth check.

    Parsed in the handler, not as a declared body parameter: FastAPI decodes a
    declared body before router dependencies run, so a malformed body would
    answer 422 ahead of the bearer check.
    """
    try:
        return model.model_validate_json(await request.body())
    except ValidationError as error:
        detail = error.errors(include_url=False, include_input=False, include_context=False)
        raise HTTPException(422, detail, headers=NO_STORE) from None


__all__ = [
    "NO_STORE", "LimitedTo", "check_service_bearer", "limited_to", "read_body", "refuse_non_admin", "require_mutation_service_token", "require_service_token",
]
