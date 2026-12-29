"""Tell a bot that the page it handed to the user is over, and hand its card back (TASK-4620).

The tool process that shows the page ends it (:mod:`llm_bawt.approvals.page_handoff`). This loop
hears of that at once. Its sweep ends a page whose tool process is gone, so no bot
waits for a page nobody holds.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from ...approvals import page_handoff as relay
from ...delivery.notice import announcer, send_system_notice, with_facts
from ...prompts.text import prompt_text
from ...redis_clients import connect_async, redis_url

log = logging.getLogger(__name__)

OVER_KEY = "agents.page_handoff_over"
NOTICE_KIND = "PAGE_HANDOFF"
SWEEP_SECONDS = 20


def _tell(dispatcher: Any, handoff_id: str, record: dict[str, str]) -> None:
    task, bot = record["task"] or None, record["bot"]
    if task:  # first, so the bot's turn finds the card as its own again
        relay.QUESTION.card_resumes(task)
    row, duplicate = send_system_notice(
        dispatcher.store, bot, with_facts(prompt_text(OVER_KEY, bot), {"site": record["site"], "ended": record["ended"]}),
        key=f"page-handoff:{handoff_id}", kind=NOTICE_KIND, user=record["user"], task_id=task,
        metadata={"page_handoff": {"id": handoff_id, "ended": record["ended"]}}, prefer_steer=True)
    announcer(dispatcher)(row, duplicate)


async def sweep(client: Any, dispatcher: Any) -> None:
    for handoff_id in await client.smembers(relay.OPEN):
        record = await relay.read(client, handoff_id)
        if record and not record.get("ended"):
            until, now = int(record["until"]), time.time()
            if now > until + relay.GRACE_SECONDS:
                await relay.finish(client, handoff_id, relay.EXPIRED)
            elif not dict(await client.pubsub_numsub(relay.input_channel(handoff_id))).get(relay.input_channel(handoff_id)):
                await relay.finish(client, handoff_id, relay.LOST)
            else:
                continue
            record = await relay.read(client, handoff_id)
        if record:
            await asyncio.to_thread(_tell, dispatcher, handoff_id, record)
        await client.srem(relay.OPEN, handoff_id)


async def run_page_handoffs(service: Any) -> str:
    from ...utils.background_loops import this_loop

    health, url = this_loop(), redis_url(service.config)
    if not url or service.dispatcher.store.engine is None:
        return "no Redis or no delivery database"
    client = connect_async(url, read_timeout=SWEEP_SECONDS + 10)
    try:
        while True:
            try:
                await sweep(client, service.dispatcher)
                health.succeeded()
                while await client.lpop(relay.ENDED):  # the sweep told about these
                    pass
                if await client.blpop([relay.ENDED], timeout=SWEEP_SECONDS):
                    continue
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - the next pass tries again
                health.failed(error)
                await asyncio.sleep(SWEEP_SECONDS)
    finally:
        await client.aclose()
