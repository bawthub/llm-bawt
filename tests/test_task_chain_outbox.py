"""The chain-check loop: one pass per burst of wakes, open breaks on the timer."""
import asyncio
from types import SimpleNamespace

from llm_bawt.service import task_chain_outbox as outbox
from llm_bawt.service.commit_wake import WakeHub


def test_a_burst_of_wakes_is_one_pass_and_leaves_open_breaks_to_the_timer(monkeypatch):
    monkeypatch.setattr(outbox, "COMBINE_SECONDS", 0.05)
    passes = []
    checker = SimpleNamespace(run_pass=lambda *, recheck_breaks: passes.append(recheck_breaks),
                              next_deadline_seconds=lambda: None)
    monkeypatch.setattr(outbox, "build_checker", lambda _service: checker)
    hub = WakeHub()

    async def reach(count):
        async with asyncio.timeout(10):
            while len(passes) < count:
                await asyncio.sleep(0.005)

    async def scenario():
        loop = asyncio.create_task(outbox.run_task_chain_outbox(SimpleNamespace(_commit_wake_hub=hub)))
        await reach(1)
        for _ in range(10):
            hub.fire()
            await asyncio.sleep(0)
        await reach(2)
        await asyncio.sleep(0.2)
        assert passes == [True, False]
        loop.cancel()
        await asyncio.gather(loop, return_exceptions=True)

    asyncio.run(scenario())
