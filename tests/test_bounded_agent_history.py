"""TASK-2395: agent history reads are bounded and /new reads history once."""
from types import SimpleNamespace

import pytest

from agent_bridge.maintenance import SeedSize
from llm_bawt.models.message import Message
from llm_bawt.service import core as service_core
from llm_bawt.service.core import ServiceLLMBawt
from llm_bawt.service.history_seed import build_context_seed
from llm_bawt.service.session_lifecycle.bridge_reset import BridgeSessionResetMixin
from llm_bawt.memory.history import HistoryManager
from tests.service_stub import ServiceStub
from tests.setting_doubles import settings_reader

BUDGET = 9000
SETTINGS = {"summary_count": 3, "history_reload_ttl_seconds": 2.0}


class Backend:
    def __init__(self):
        self.calls = []
        self.rows = [
            Message(role="summary", content="earlier", timestamp=1.0, db_id="s1"),
            Message(role="user", content="hi", timestamp=2.0, db_id="u1"),
            Message(role="assistant", content="hello", timestamp=3.0, db_id="a1"),
            Message(role="user", content="next", timestamp=4.0, db_id="u2"),
        ]

    def get_messages(self, since_minutes=None, *, user_id=None):
        self.calls.append(("full", since_minutes, user_id))
        return list(self.rows)

    def get_context_window(self, *, token_budget, summary_limit, user_id=None):
        self.calls.append(("window", token_budget, summary_limit, user_id))
        return list(self.rows)

    def rotate_session(self, **_kw):
        return "new-session"


def _bawt(kind="claude-code"):
    backend = Backend()
    bawt = object.__new__(ServiceLLMBawt)
    bawt.model_definition = {"type": kind}
    bawt.client = SimpleNamespace(model_alias="m")
    bawt.config = SimpleNamespace(
        resolve_context_budget=lambda _alias: (100000, 1000, BUDGET),
        HISTORY_RELOAD_TTL_SECONDS=2.0,
    )
    bawt._resolve_setting = settings_reader(SETTINGS)
    bawt.resolved_model_alias = "m"
    bawt.config_resolver = SimpleNamespace(
        resolve_scalar=lambda key: SimpleNamespace(value=SETTINGS.get(key)),
    )
    bawt.history_manager = HistoryManager(
        client=None, config=SimpleNamespace(HISTORY_FILE=None, SYSTEM_MESSAGE="sys"),
        db_backend=backend, bot_id="bot", user_id="user_a",
        settings_getter=settings_reader(SETTINGS),
    )
    bawt._last_history_load_at = 0.0
    return bawt, backend


def _service():
    service = ServiceStub(
        config=SimpleNamespace(resolve_context_budget=lambda _alias: (100000, 1000, BUDGET)),
        _default_bot="bot",
        _publish_thread_switched=lambda *a, **k: None,
    )
    service._rotate_chat_session = (
        lambda llm, bot, **kw: BridgeSessionResetMixin._rotate_chat_session(service, llm, bot, **kw)
    )
    return service


def _new_command(bawt):
    """The /new order: seed read, rotation, then the turn's history refresh."""
    service = _service()
    seed = build_context_seed("bot", None, service, llm_bawt=bawt)
    assert service._rotate_chat_session(bawt, "bot", working_memory_mode="pinned") == "new-session"
    bawt._refresh_history_if_stale()
    return seed


def test_agent_turn_reads_a_bounded_window():
    bawt, backend = _bawt()
    bawt._refresh_history_if_stale()
    assert backend.calls == [("window", BUDGET, 3 + BUDGET // 100, "user_a")]


def test_agent_window_uses_history_tokens_when_below_budget(monkeypatch):
    monkeypatch.setitem(SETTINGS, "history_tokens", 1000)
    bawt, backend = _bawt()
    assert bawt.history_window() == (1000, 13)
    _new_command(bawt)
    assert backend.calls == [("window", 1000, 13, "user_a")]


def test_non_agent_turn_keeps_the_full_read():
    bawt, backend = _bawt(kind="openai")
    bawt._refresh_history_if_stale()
    assert backend.calls == [("full", None, "user_a")]
    assert bawt.history_window() is None


def test_unbudgeted_agent_model_keeps_the_full_read():
    bawt, backend = _bawt()
    bawt.config.resolve_context_budget = lambda _alias: (0, 0, 0)
    bawt._refresh_history_if_stale()
    assert backend.calls == [("full", None, "user_a")]


def test_new_reads_history_once_and_the_turn_sees_the_same_rows():
    bawt, backend = _bawt()
    seed = _new_command(bawt)
    assert backend.calls == [("window", BUDGET, 3 + BUDGET // 100, "user_a")]
    assert [m.db_id for m in bawt.history_manager.messages] == ["s1", "u1", "a1", "u2"]
    assert [m["source_id"] for m in seed["messages"]] == ["s1", "u1", "a1", "u2"]


def test_an_unreadable_history_scope_seeds_nothing():
    """The bot may be set to "none"; guessing the default would leak old context."""
    bawt, _ = _bawt()

    def unreadable(_key):
        raise RuntimeError("settings unavailable")

    bawt.config_resolver = SimpleNamespace(resolve_scalar=unreadable)
    assert build_context_seed("bot", None, _service(), llm_bawt=bawt)["messages"] == []


@pytest.mark.parametrize("threshold, capped_at", [
    (250_000, 98_400),  # 40% of what the session can hold before it compacts
    (None, 398_400),    # no threshold: the model's own window
])
def test_a_sized_seed_on_a_1m_model_stays_below_the_compact_threshold(threshold, capped_at):
    bawt, backend = _bawt()
    bawt.client._bot_config = {"compact_threshold": threshold}
    service = _service()
    service.config.resolve_context_budget = lambda _alias: (1_000_000, 4_000, 996_000)

    seed = build_context_seed(
        "bot", None, service, llm_bawt=bawt, seed_size=SeedSize(tokens=900_000))

    assert seed["stats"]["seed_size"]["cap_tokens"] == capped_at
    read = backend.calls[0][1]
    assert read == (246_000 if threshold else 900_000)
    # The screen still shows the model's real window.
    assert seed["budget"]["context_window"] == 1_000_000


def test_seed_read_is_reused_only_once():
    bawt, backend = _bawt()
    _new_command(bawt)
    bawt.invalidate_history_cache(keep_seed_history=True)
    bawt._refresh_history_if_stale()
    assert [c[0] for c in backend.calls] == ["window", "window"]


@pytest.mark.parametrize("invalidate", [
    lambda bawt: bawt.invalidate_history_cache(),  # e.g. a summary write
    lambda bawt: setattr(service_core, "SEED_HISTORY_REUSE_SECONDS", -1.0),
    lambda bawt: setattr(bawt.config, "resolve_context_budget", lambda _a: (1, 1, 123)),
])
def test_invalidation_expiry_or_window_change_reads_again(invalidate, monkeypatch):
    monkeypatch.setattr(service_core, "SEED_HISTORY_REUSE_SECONDS", 30.0)
    bawt, backend = _bawt()
    service = _service()
    build_context_seed("bot", None, service, llm_bawt=bawt)
    service._rotate_chat_session(bawt, "bot", working_memory_mode="pinned")
    invalidate(bawt)
    bawt._refresh_history_if_stale()
    assert len(backend.calls) == 2


def test_thread_scoped_seed_is_not_reused():
    bawt, backend = _bawt()
    backend.load_session_scoped = lambda **kw: (
        backend.calls.append(("scoped",)) or list(backend.rows[1:2])
    )
    service = _service()
    build_context_seed("bot", None, service, llm_bawt=bawt, session_id="old-thread")
    service._rotate_chat_session(bawt, "bot", working_memory_mode="pinned")
    bawt._refresh_history_if_stale()
    assert [c[0] for c in backend.calls] == ["scoped", "window"]
    assert len(bawt.history_manager.messages) == 4


def test_fresh_cache_within_ttl_does_not_read():
    bawt, backend = _bawt()
    bawt._refresh_history_if_stale()
    bawt._refresh_history_if_stale()
    assert len(backend.calls) == 1


def test_failed_bounded_read_falls_back_to_the_full_read():
    bawt, backend = _bawt()

    def broken(**kw):
        backend.calls.append(("window", kw["token_budget"], kw["summary_limit"], kw["user_id"]))
        raise RuntimeError("bounded query failed")

    backend.get_context_window = broken
    bawt._refresh_history_if_stale()
    assert backend.calls == [
        ("window", BUDGET, 3 + BUDGET // 100, "user_a"), ("full", None, "user_a"),
    ]
    assert [m.db_id for m in bawt.history_manager.messages] == ["s1", "u1", "a1", "u2"]


@pytest.mark.parametrize("session_id", [None, "a-thread"])
def test_summaries_opened_into_messages_still_leave_the_summary_count(monkeypatch, session_id):
    monkeypatch.setitem(SETTINGS, "history_tokens", 4000)
    bawt, backend = _bawt()
    summaries = [Message(role="summary", content=f"summary {i}", timestamp=float(i), db_id=f"s{i}")
                 for i in range(20)]
    raw = backend.rows[1:]

    def newest(*, summary_limit, **_kw):
        return summaries[-summary_limit:] + raw

    backend.get_context_window = backend.load_session_scoped = newest
    backend.get_messages_for_summary = lambda key: [
        Message(role=role, content="word " * 300, timestamp=float(key[1:]), db_id=f"{key}-{role}")
        for role in ("user", "assistant")]

    seed = build_context_seed("bot", None, _service(), llm_bawt=bawt, session_id=session_id)

    ids = [m["source_id"] for m in seed["messages"]]
    opened = sum(i.endswith("-user") for i in ids)
    assert opened > 3  # more than summary_count were opened, and three still follow them
    assert [i for i in ids if i in {s.db_id for s in summaries}] == [
        f"s{i}" for i in range(20 - opened - 3, 20 - opened)]


@pytest.mark.parametrize("session_id", [None, "a-thread"])
@pytest.mark.parametrize("stored, kept", [(400, 3), (30, 0)])
def test_brief_summaries_read_further_back_when_opening_uses_them_up(monkeypatch, session_id, stored, kept):
    monkeypatch.setitem(SETTINGS, "history_tokens", 4000)
    bawt, backend = _bawt()
    summaries = [Message(role="summary", content=f"summary {i}", timestamp=float(i), db_id=f"s{i}")
                 for i in range(stored)]
    limits = []

    def newest(*, summary_limit, **_kw):
        limits.append(summary_limit)
        return summaries[-summary_limit:] + backend.rows[1:]

    backend.get_context_window = backend.load_session_scoped = newest
    backend.get_messages_for_summary = lambda key: [
        Message(role=role, content="word " * 13, timestamp=float(key[1:]), db_id=f"{key}-{role}")
        for role in ("user", "assistant")]

    seed = build_context_seed("bot", None, _service(), llm_bawt=bawt, session_id=session_id)

    ids = [m["source_id"] for m in seed["messages"]]
    opened = sum(i.endswith("-user") for i in ids)
    assert opened > 43 if kept else opened == stored
    assert [i for i in ids if i in {s.db_id for s in summaries}] == [
        f"s{i}" for i in range(stored - opened - kept, stored - opened)]
    # A pool that ran out is not read again.
    assert limits == ([43, 172] if kept else [43])


def test_chat_bot_seed_preview_keeps_the_full_pool():
    # Codex finding 3: previewing a chat bot's seed must not replace its
    # shared cache with a seed-only slice.
    bawt, backend = _bawt(kind="openai")
    build_context_seed("bot", None, _service(), llm_bawt=bawt)
    assert backend.calls == [("full", None, "user_a")]
    assert getattr(bawt, "_seed_history", None) is None
