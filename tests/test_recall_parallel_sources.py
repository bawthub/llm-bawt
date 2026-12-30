"""TASK-4935: a recall searches its sources at once and admits them in a fixed order."""
import asyncio
import logging

import pytest

from llm_bawt.recall.contracts import Evidence, RecallError, RecallRequest
from llm_bawt.recall.service import RecallService
from tests.test_isolated_recall import SCOPE, Model, Source

SOURCES = ("messages", "tasks", "tool_args")


class Timed(Source):
    """Answers after ``delay``; ``compact`` sources are admitted first."""

    def __init__(self, source, delay=0.0, *, error=None, compact=False):
        super().__init__([Evidence(source, f"{source}-1", "reviewer", "operator", f"relay {source}")], error)
        self.source, self.delay, self.compact = source, delay, compact
        self.cancelled = False

    async def search(self, *args):
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return await super().search(*args)


def ask(sources=SOURCES):
    return RecallRequest(query="relay", sources=sources)


@pytest.mark.asyncio
async def test_every_source_is_searching_before_any_has_answered():
    started, everyone = [], asyncio.Event()

    class Meets(Timed):
        async def search(self, *args):
            started.append(self.source)
            if len(started) == len(SOURCES):
                everyone.set()
            await asyncio.wait_for(everyone.wait(), 5)  # one after another would never meet
            return await super().search(*args)

    result = await RecallService([Meets(name) for name in SOURCES], Model()).recall(ask(), SCOPE)
    assert {name: item["status"] for name, item in result["coverage"].items()} == dict.fromkeys(SOURCES, "ok")


@pytest.mark.asyncio
async def test_admission_order_does_not_depend_on_which_source_answers_first():
    seen = []
    for delays in ((0.03, 0.0, 0.015), (0.0, 0.03, 0.015)):
        model = Model()
        providers = [Timed(name, delay, compact=name == "tool_args") for name, delay in zip(SOURCES, delays)]
        result = await RecallService(providers, model).recall(ask(), SCOPE)
        seen.append(([row.id for row in model.calls[0][1]], list(result["coverage"])))
    assert seen[0] == seen[1] == (["tool_args-1", "messages-1", "tasks-1"], ["tool_args", "messages", "tasks"])


@pytest.mark.asyncio
async def test_a_failed_source_keeps_the_others_and_a_policy_error_stays_fatal():
    down = Timed("tasks", error=RecallError("source_unavailable"))
    result = await RecallService([Timed("messages", 0.01), down], Model()).recall(ask(("messages", "tasks")), SCOPE)
    assert result["status"] == "ok"
    assert result["coverage"]["tasks"] == {"status": "unavailable", "records": 0, "error_code": "source_unavailable"}

    denied = Timed("tasks", error=RecallError("unauthorized"))
    model = Model()
    result = await RecallService([Timed("messages", 0.01), denied], model).recall(ask(("messages", "tasks")), SCOPE)
    assert result["error_code"] == "unauthorized" and not result["findings"] and not model.calls


@pytest.mark.asyncio
async def test_cancelling_a_recall_cancels_every_search():
    providers = [Timed(name, 30) for name in SOURCES]
    running = asyncio.create_task(RecallService(providers, Model()).recall(ask(), SCOPE))
    await asyncio.sleep(0.05)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert all(provider.cancelled for provider in providers)


@pytest.mark.asyncio
async def test_the_log_says_where_the_time_went(caplog):
    caplog.set_level(logging.INFO, logger="llm_bawt.recall.service")
    await RecallService([Timed(name) for name in SOURCES], Model()).recall(ask(), SCOPE)
    line = next(record.getMessage() for record in caplog.records if "recall finished" in record.getMessage())
    assert "status=ok total_ms=" in line
    assert all(f"{name}_ms=" in line for name in (*SOURCES, "search", "model"))
    assert "relay" not in line  # never the question or what was found
