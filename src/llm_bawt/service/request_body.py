"""Refuse an oversized request while it is still arriving (TASK-3998, F259)."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from fastapi import HTTPException, Request
from fastapi.routing import APIRoute


def capped_route(limit: int | Callable[[], int], detail: str,
                 headers: Mapping[str, str] | None = None) -> type[APIRoute]:
    """A route class that answers 413 once a request body passes ``limit`` bytes.

    It counts what the server hands over, so the cap holds for every reader of
    the body: the auth check, FastAPI's JSON and multipart parsing, the handler.
    """

    class CappedRoute(APIRoute):
        def get_route_handler(self):
            handler = super().get_route_handler()

            async def capped(request: Request):
                allowed = limit() if callable(limit) else limit
                received = 0

                async def receive():
                    nonlocal received
                    message = await request.receive()
                    received += len(message.get("body") or b"")
                    if received > allowed:
                        raise HTTPException(413, detail, headers=dict(headers) if headers else None)
                    return message

                return await handler(Request(request.scope, receive))

            return capped

    return CappedRoute
