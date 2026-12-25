"""Thin trusted-caller adapter for bounded historical tool-call lookup."""
from __future__ import annotations

import asyncio
import json
import logging
from functools import lru_cache
from typing import Annotated

from mcp.types import ToolAnnotations
from pydantic import Field
from sqlalchemy.exc import OperationalError

from llm_bawt.bot_access import BotAccessError, BotPolicyResolver
from llm_bawt.retrieval.find import failure, serialize
from llm_bawt.retrieval.tool_calls import CallRequest, ToolCallLookup
from .find_tools import TOOL_SECONDS, InvalidTime, _caller, invalid_time, parse_find_time
from .registry import mcp
from .tool_access import Access

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _runtime():
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine
    engine = get_shared_engine(Config())
    return BotPolicyResolver(engine), ToolCallLookup(engine)


# Models guess ids (1, 2, 999999999) or pass one alongside list filters; tell them once, in-turn.
ID_HINT = ("id is a record id copied from a list result, never a guess or counter. "
           "To list, call again without id; id cannot be combined with list filters.")


@mcp.tool(
    access=Access.SCOPES_ITSELF,
    description=(
        "List calls by readable bot/turn (omit id), or inspect an id copied from a list "
        "result; never guess ids. Args/results are bounded with best-effort secret "
        "scrubbing, not a secrecy guarantee. Results require id+include_result. List "
        "defaults to 24h; next plus same filters pages. NULL is_error is not an error; "
        "unreadable-trigger turns omitted."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def tool_calls(
    bot: str | None = None,
    turn_id: str | None = None,
    id: Annotated[int | None, Field(gt=0)] = None,
    since: str | float | None = None,
    until: str | float | None = None,
    tool_name: str | None = None,
    errors_only: bool = False,
    limit: Annotated[int, Field(ge=1, le=25)] = 10,
    before: str | None = None,
    include_result: bool = False,
    max_chars: Annotated[int, Field(ge=1000, le=8000)] = 4000,
) -> str:
    """List readable bots' calls by recent turn, or inspect one id.

    Arguments/results use best-effort secret scrubbing, not a secrecy guarantee.
    Results require id and explicit include_result. List defaults to 24h;
    continue with next plus the same filters. NULL is_error is not an error.
    Turns with no readable trigger message are omitted.
    """
    arguments = dict(bot=bot, turn_id=turn_id, id=id, since=since, until=until,
                     tool_name=tool_name, errors_only=errors_only, limit=limit,
                     before=before, include_result=include_result, max_chars=max_chars)
    try:
        async with asyncio.timeout(TOOL_SECONDS):
            caller, trigger_id = _caller()
            request = CallRequest(**{**arguments, "since": parse_find_time("since", since),
                                     "until": parse_find_time("until", until)})
            resolver, lookup = _runtime()
            access = await resolver.resolve(caller)
            result = await asyncio.to_thread(lookup.lookup, access, request, trigger_id=trigger_id)
            if id is not None and json.loads(result).get("status") == "not_found":
                return serialize({"status": "not_found", "hint": ID_HINT})
            return result
    except InvalidTime as error:
        return invalid_time(error.field)
    except BotAccessError as error:
        return failure(error.code)
    except (ValueError, OverflowError):
        if id is not None:
            return serialize({"status": "unavailable", "reason": "invalid_request", "hint": ID_HINT})
        return failure("invalid_request")
    except TimeoutError:
        return failure("timeout")
    except OperationalError as error:
        code = getattr(getattr(error, "orig", None), "pgcode", None)
        logger.warning("tool_calls query failed: %s (%s)", type(error).__name__, code)
        return failure("timeout" if code == "57014" else "source_unavailable")
    except Exception as error:
        logger.warning("tool_calls failed: %s", type(error).__name__)
        return failure("source_unavailable")
