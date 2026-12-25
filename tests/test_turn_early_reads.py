"""TASK-4250: an agent turn's task-service reads run beside its setup."""
import asyncio
import threading

from llm_bawt.working_memory import early_reads as early


def test_reads_overlap_and_neither_holds_nor_fails_the_turn(monkeypatch):
    # Passes only when the turn and both reads are there at the same time.
    together, seen = threading.Barrier(3, timeout=5), []

    def linked(bot_id, user_id):
        together.wait()
        seen.append((bot_id, user_id))

    def board():
        together.wait()
        seen.append("board")
        raise RuntimeError("board down")

    monkeypatch.setattr("llm_bawt.working_memory.service.WorkingMemoryService.__init__", lambda self, engine: None)
    monkeypatch.setattr("llm_bawt.working_memory.service.WorkingMemoryService.reconcile",
                        lambda self, bot, user, max_age: linked(bot, user))
    monkeypatch.setattr("llm_bawt.assigned_cards_notice.board_rows", board)

    async def turn():
        early.start_early_reads(object(), bot_id="b", user_id="u")
        tasks = list(early._running)
        await asyncio.to_thread(together.wait)
        assert len(tasks) == 2
        assert await asyncio.gather(*tasks) == [None, None]

    asyncio.run(turn())
    assert sorted(map(str, seen)) == ["('b', 'u')", "board"]
    assert not early._running


def test_no_database_means_no_reads():
    early.start_early_reads(None, bot_id="b", user_id="u")
    assert not early._running
