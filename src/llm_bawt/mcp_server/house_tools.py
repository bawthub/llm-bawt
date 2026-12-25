"""``self_house``: a bot lists houses, moves itself in or out, and pins its own (TASK-2118).

A thin forwarder of the signed turn capability to ``/v1/houses/self``
(``service/routes/houses.py``), which decides everything. There is no bot
argument: the caller can only move or pin itself, and an occupied house is refused.
"""
from __future__ import annotations

from typing import Literal

from .bot_grant_tools import _error, _forward
from .registry import mcp
from .tool_access import Access
from mcp.types import ToolAnnotations


@mcp.tool(
    name="self_house",
    access=Access.SELF,  # TASK-2118: signed caller only, no bot argument
    description=(
        "Houses are optional private work containers for bots, each with its own web preview. List "
        "them, move yourself into a free one, pin it, or move out. Unpinned, /new or idling moves "
        "you out; to stay, move_in with pin=true. move_in ends this turn; a new one resumes there."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def self_house(action: Literal["list", "move_in", "move_out", "pin", "unpin"] = "list",
                     house: str | None = None, pin: bool = False) -> str:
    """List houses, move yourself into a free one, pin or unpin it, or move out.

    An occupied house is always refused. After a move_in your turn ends and a
    new one starts by itself in the house to carry on your work; move_out
    applies next turn; pinning changes nothing about the current turn.

    Args:
        action: list | move_in | move_out | pin | unpin (your own house).
        house: move_in only: the house id, or omit for any free house.
        pin: move_in only: keep the house through /new and idling.
    """
    if action not in ("list", "move_in", "move_out", "pin", "unpin"):
        return _error("invalid_request", "action must be list, move_in, move_out, pin or unpin")
    if action not in ("list", "move_in") and house:
        return _error("invalid_request", f"{action} takes no house; it applies to your own")
    if pin and action not in ("move_in", "pin"):
        return _error("invalid_request", "pin=true goes with move_in; otherwise use action pin or unpin")
    if action == "list":
        return await _forward("GET", "/v1/houses/self", None,
                              unknown="house state is unavailable; try again")
    if action == "move_in":
        body = {**({"house": house.strip()} if house and house.strip() else {}),
                **({"pin": True} if pin else {})}
        return await _forward("POST", "/v1/houses/self/move-in", body,
                              unknown="the move's outcome is unknown; check action=list")
    if action == "move_out":
        return await _forward("POST", "/v1/houses/self/move-out", None,
                              unknown="the move's outcome is unknown; check action=list")
    return await _forward("POST", "/v1/houses/self/pin", {"pinned": action == "pin"},
                          unknown="the pin's outcome is unknown; check action=list")
