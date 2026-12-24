"""A finished turn for tests that replace ``service.start_turn``."""

import asyncio
from types import SimpleNamespace

from llm_bawt.service.turn_handle import TurnHandle


def finished_turn(*items) -> TurnHandle:
    """A turn whose worker produced ``items`` (text, event dicts, an error)."""
    queue: asyncio.Queue = asyncio.Queue()
    for item in (*items, None):
        queue.put_nowait(item)
    return TurnHandle("fixture-model", context=SimpleNamespace(chunk_queue=queue))
