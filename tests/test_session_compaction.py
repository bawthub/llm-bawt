"""TASK-3189: chat raw history grows to a compact threshold, then compacts at turn end."""

from types import SimpleNamespace

from llm_bawt.memory.session_compaction import (
    CompactionWindow,
    bot_compacts,
    compaction_window,
    job_skipped_threads,
    raw_conversation_tokens,
    select_compaction_ids,
)
from llm_bawt.models.message import Message
from llm_bawt.service.tasks import TaskType
from llm_bawt.service.turn_lifecycle import TurnLifecycleMixin
from llm_bawt.utils.history import HistoryManager
from llm_bawt.utils.token_estimate import estimate_message_tokens


class _Client:
    console = SimpleNamespace(print=lambda *a, **k: None)


def _history(settings: dict) -> HistoryManager:
    config = SimpleNamespace(HISTORY_FILE=None, SYSTEM_MESSAGE="system", MAX_CONTEXT_MESSAGES=0)
    return HistoryManager(
        client=_Client(), config=config, bot_id="sample",
        settings_getter=lambda key, fallback: settings.get(key, fallback),
    )


def _turns(n: int, *, session: str = "t1", start: float = 100.0, words: int = 40) -> list:
    out = []
    for i in range(n):
        body = " ".join(["word"] * words)
        out.append(Message("user", f"q{i} {body}", timestamp=start + 2 * i, db_id=f"u{i}",
                           session_id=session))
        out.append(Message("assistant", f"a{i} {body}", timestamp=start + 2 * i + 1,
                           db_id=f"a{i}", session_id=session))
    return out


def _settings(threshold=70, target=40):
    values = {"session_compact_threshold_pct": threshold, "session_compact_target_pct": target}
    return lambda key, fallback: values.get(key, fallback)


def test_window_is_a_share_of_the_budget_and_off_at_zero():
    assert compaction_window(100_000, _settings()) == CompactionWindow(70_000, 40_000)
    assert compaction_window(100_000, _settings(threshold=0)) is None
    assert compaction_window(0, _settings()) is None
    # The target always sits below the threshold.
    window = compaction_window(1000, _settings(threshold=50, target=80))
    assert window.target < window.threshold


def test_compaction_lets_raw_grow_past_history_tokens_unchanged():
    pool = _turns(20)
    raw_tokens = raw_conversation_tokens(pool)
    hm = _history({"history_tokens": 200})
    hm.messages = list(pool)

    sliding = hm.get_context_messages(max_tokens=100_000)
    assert sliding[1].content != pool[0].content  # fixed window drops the start

    hm.compaction = CompactionWindow(threshold=raw_tokens + 100, target=raw_tokens // 2)
    grown = hm.get_context_messages(max_tokens=100_000)
    raw = [m for m in grown if m.role in ("user", "assistant")]
    assert raw[0].content == pool[0].content and len(raw) == len(pool)
    assert hm.last_assembly["compact_threshold"] == raw_tokens + 100


def test_nothing_selected_under_the_threshold():
    pool = _turns(6)
    window = CompactionWindow(threshold=raw_conversation_tokens(pool), target=10)
    assert select_compaction_ids(pool, window) == []


def test_over_threshold_folds_oldest_whole_turns_down_to_target():
    pool = _turns(10)
    total = raw_conversation_tokens(pool)
    window = CompactionWindow(threshold=total - 1, target=total // 2)

    ids = select_compaction_ids(pool, window, protected_recent_turns=2)

    assert ids[0] == "u0"
    assert ids[-1].startswith("a")  # never ends mid-turn
    kept = [m for m in pool if m.db_id not in ids]
    assert sum(estimate_message_tokens(m.content) for m in kept) <= window.target
    assert {"u9", "a9", "u8", "a8"}.isdisjoint(ids)


def test_recent_turns_stay_raw_even_when_target_is_tiny():
    pool = _turns(4)
    window = CompactionWindow(threshold=1, target=1)
    ids = select_compaction_ids(pool, window, protected_recent_turns=1)
    assert ids == ["u0", "a0", "u1", "a1", "u2", "a2"]


def test_current_thread_summaries_are_not_capped_by_count():
    summaries = [
        Message("summary", f"[HISTORICAL SUMMARY]\nold {i}", timestamp=10 + i, db_id=f"o{i}",
                session_id="old")
        for i in range(3)
    ] + [
        Message("summary", f"[HISTORICAL SUMMARY]\ncurrent {i}", timestamp=50 + i, db_id=f"c{i}",
                session_id="t1")
        for i in range(4)
    ]
    hm = _history({"history_tokens": 100_000, "summary_count": 2})
    hm.messages = summaries + _turns(3)

    capped = [m for m in hm.get_context_messages(max_tokens=100_000) if m.role == "summary"]
    assert len(capped) == 2

    hm.compaction = CompactionWindow(threshold=50_000, target=20_000)
    kept = [m.content for m in hm.get_context_messages(max_tokens=100_000) if m.role == "summary"]
    assert sum("current" in c for c in kept) == 4
    assert sum("old" in c for c in kept) == 0  # older threads keep the count cap


class _Service(TurnLifecycleMixin):
    def __init__(self):
        self.config = SimpleNamespace(resolve_summarization_job=lambda: {"protected_recent_turns": 1})
        self.submitted = []

    def submit_task(self, task):
        self.submitted.append(task)
        return task.task_id


def _turn(window):
    hm = _history({})
    hm.messages = _turns(8)
    hm.compaction = window
    return SimpleNamespace(history_manager=hm, _persistence=lambda: SimpleNamespace(private=False))


def test_turn_end_queues_one_compaction_per_user():
    service = _Service()
    llm = _turn(CompactionWindow(threshold=10, target=5))

    service._maybe_compact_history(llm, bot_id="sample", user_id="person")
    service._maybe_compact_history(llm, bot_id="sample", user_id="person")

    assert len(service.submitted) == 1
    task = service.submitted[0]
    assert task.task_type is TaskType.HISTORY_COMPACTION
    assert task.payload == {"session_id": None, "threshold": 10, "target": 5}


def test_turn_end_names_the_turns_explicit_thread():
    service = _Service()
    llm = _turn(CompactionWindow(threshold=10, target=5))
    llm._session_id_override = "thread-9"
    service._maybe_compact_history(llm, bot_id="sample", user_id="person")
    assert service.submitted[0].payload["session_id"] == "thread-9"


def test_turn_end_pins_the_thread_the_turn_wrote_to():
    # A /new between queueing and running must not retarget the task.
    service = _Service()
    llm = _turn(CompactionWindow(threshold=10, target=5))
    llm.history_manager._db_backend = SimpleNamespace(last_write_session_id="written-thread")
    service._maybe_compact_history(llm, bot_id="sample", user_id="person")
    assert service.submitted[0].payload["session_id"] == "written-thread"


def test_server_mode_adapter_records_the_thread_it_wrote_to():
    from llm_bawt.mcp_server.client_short_term import _MCPShortTermManager

    client = SimpleNamespace(
        add_message=lambda **kw: SimpleNamespace(id="m1", session_id="server-thread"),
        _service_principal=SimpleNamespace(bot_id="sample", user_id="person"),
    )
    adapter = _MCPShortTermManager(client)
    assert adapter.add_message("assistant", "hi") == "m1"
    assert adapter.last_write_session_id == "server-thread"


def test_turn_end_skips_a_pool_under_the_threshold():
    service = _Service()
    service._maybe_compact_history(_turn(CompactionWindow(10**9, 10)), bot_id="sample",
                                   user_id="person")
    assert service.submitted == []


def test_turn_end_does_nothing_without_a_window():
    service = _Service()
    service._maybe_compact_history(_turn(None), bot_id="sample", user_id="person")
    assert service.submitted == []


def test_raw_cap_is_the_threshold_even_when_history_tokens_is_larger():
    pool = _turns(20)
    raw_tokens = raw_conversation_tokens(pool)
    hm = _history({"history_tokens": raw_tokens * 10})
    hm.messages = list(pool)
    hm.compaction = CompactionWindow(threshold=raw_tokens // 2, target=raw_tokens // 4)

    raw = [m for m in hm.get_context_messages(max_tokens=100_000)
           if m.role in ("user", "assistant")]

    assert sum(estimate_message_tokens(m.content) for m in raw) <= raw_tokens // 2
    assert raw[-1].content == pool[-1].content


def test_newest_turn_survives_a_tiny_threshold():
    pool = _turns(3, words=400)
    hm = _history({})
    hm.messages = list(pool)
    hm.compaction = CompactionWindow(threshold=5, target=2)
    raw = [m.content for m in hm.get_context_messages(max_tokens=100_000)
           if m.role in ("user", "assistant")]
    assert pool[-1].content in raw


def test_only_compacting_chat_bots_leave_live_threads_to_turn_end(monkeypatch):
    import llm_bawt.memory.session_compaction as sc

    config = SimpleNamespace(resolve_context_budget=lambda ref: (0, 0, 100_000))
    monkeypatch.setattr(sc, "compaction_model_configured", lambda cfg: True)
    monkeypatch.setattr(sc, "live_thread_ids", lambda engine, bot: {"live"})
    summarizer = SimpleNamespace(_backend=SimpleNamespace(engine=None), bot_id="sample")
    chat = SimpleNamespace(bot_type="chat", endpoint_id=None, default_model="m")
    agent = SimpleNamespace(bot_type="agent", endpoint_id=None, default_model="m")

    assert bot_compacts(config, chat, _settings())
    assert job_skipped_threads(config, chat, _settings(), summarizer) == {"live"}
    assert job_skipped_threads(config, agent, _settings(), summarizer) == set()
    assert job_skipped_threads(config, chat, _settings(threshold=0), summarizer) == set()
    monkeypatch.setattr(sc, "compaction_model_configured", lambda cfg: False)
    assert job_skipped_threads(config, chat, _settings(), summarizer) == set()


def test_a_new_session_starts_at_the_history_tokens_window():
    """TASK-3391/3394: growth is per session; one long thread must not carry over."""
    earlier = _turns(40, start=1_000.0)
    later = _turns(1, session="t2", start=1_000.0 + 12 * 3600)
    for m in later:
        m.db_id = f"n{m.db_id}"
    hm = _history({"history_tokens": 300})
    hm.messages = earlier + later
    hm.compaction = CompactionWindow(threshold=10**6, target=10**5)

    raw = [m for m in hm.get_context_messages(max_tokens=10**6)
           if m.role in ("user", "assistant")]

    assert sum(estimate_message_tokens(m.content) for m in raw) <= 300
    assert hm.last_assembly["raw_cap"] == 300
    assert raw[-1].content == later[-1].content


def test_the_current_session_still_grows_past_history_tokens():
    earlier = _turns(10, start=1_000.0)
    current = _turns(20, session="t2", start=1_000.0 + 12 * 3600)
    hm = _history({"history_tokens": 200})
    hm.messages = earlier + current
    hm.compaction = CompactionWindow(threshold=10**6, target=10**5)

    raw = [m.content for m in hm.get_context_messages(max_tokens=10**6)
           if m.role in ("user", "assistant")]

    assert raw == [m.content for m in current]


def test_a_typed_new_session_starts_at_the_window_and_hides_its_bookkeeping():
    """A /new's session starts at the seed window; the command and receipt are not context."""
    grown = _turns(40, start=1_000.0)
    reset = [
        Message("user", "/new", timestamp=1_100.0, db_id="new", session_id="t2"),
        Message("assistant", "Session reset. Ready for a new conversation.",
                timestamp=1_100.5, db_id="receipt", session_id="t2"),
    ]
    after = _turns(1, session="t2", start=1_101.0)
    for m in after:
        m.db_id = f"n{m.db_id}"
    hm = _history({"history_tokens": 300})
    hm.messages = grown + reset + after
    hm.compaction = CompactionWindow(threshold=10**6, target=10**5)

    raw = [m for m in hm.get_context_messages(max_tokens=10**6)
           if m.role in ("user", "assistant")]

    assert hm.last_assembly["raw_cap"] == 300
    assert raw[-1].content == after[-1].content
    assert not any(m.content == "/new" or m.content.startswith("Session reset.") for m in raw)


def test_a_past_new_with_a_message_reads_as_the_message():
    hm = _history({"history_tokens": 10_000})
    hm.messages = [
        Message("user", "/new plan the trip", timestamp=1.0, db_id="n", session_id="t2"),
        Message("assistant", "Sure.", timestamp=2.0, db_id="a", session_id="t2"),
        Message("user", "and the budget?", timestamp=3.0, db_id="u", session_id="t2"),
    ]

    raw = [m.content for m in hm.get_context_messages(max_tokens=10**6)
           if m.role in ("user", "assistant")]

    assert raw == ["plan the trip", "Sure.", "and the budget?"]
    # Stored history is untouched: only the model-visible copy changes.
    assert hm.messages[0].content == "/new plan the trip"


def test_the_in_flight_new_reaches_its_turn_as_typed():
    hm = _history({"history_tokens": 10_000})
    hm.messages = [Message("user", "/new hello", timestamp=1.0, db_id="n", session_id="t2")]

    raw = [m.content for m in hm.get_context_messages(max_tokens=10**6) if m.role == "user"]

    assert raw == ["/new hello"]


def test_the_current_session_comes_from_the_active_session_when_unpinned():
    earlier = _turns(10, start=1_000.0)
    current = _turns(20, session="t2", start=5_000.0)
    in_flight = Message("user", "next", timestamp=9_000.0)  # not yet stamped
    hm = _history({"history_tokens": 200})
    hm._db_backend = SimpleNamespace(get_active_session=lambda: {"id": "t2"})
    hm.messages = earlier + current + [in_flight]
    hm.compaction = CompactionWindow(threshold=10**6, target=10**5)

    raw = [m.content for m in hm.get_context_messages(max_tokens=10**6)
           if m.role in ("user", "assistant")]

    assert raw == [m.content for m in current] + ["next"]


def test_an_earlier_conversations_summaries_keep_the_count_cap():
    earlier = [
        Message("summary", f"[HISTORICAL SUMMARY]\nearlier {i}", timestamp=10 + i,
                db_id=f"e{i}", session_id="t1")
        for i in range(4)
    ]
    hm = _history({"history_tokens": 100_000, "summary_count": 1})
    hm.messages = earlier + _turns(3, session="t2", start=10 + 12 * 3600)
    hm.compaction = CompactionWindow(threshold=50_000, target=20_000)

    kept = [m for m in hm.get_context_messages(max_tokens=100_000) if m.role == "summary"]

    assert len(kept) == 1
