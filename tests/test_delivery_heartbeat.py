"""F050: one failed renewal must not end a running delivery's claim heartbeat."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from llm_bawt.service import inter_bot_dispatcher as module


def test_a_failed_renewal_retries_sooner_and_only_a_lost_claim_ends_it(monkeypatch):
    answers = [True, ConnectionError("database restarting"), True, False]
    waits = []

    def renew_lease(delivery_id, claim_token):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def sleep(seconds):
        waits.append(seconds)

    dispatcher = object.__new__(module.InterBotDeliveryDispatcher)
    dispatcher.store = SimpleNamespace(renew_lease=renew_lease)
    monkeypatch.setattr(module.asyncio, "sleep", sleep)
    asyncio.run(dispatcher._heartbeat("delivery-1", "claim"))
    assert answers == []
    assert waits == [60, 60, 10, 60]
