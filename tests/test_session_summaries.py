"""TASK-641: session-level summaries.

Hermetic tests cover the thread-keyed windowing (``group_messages_by_thread``,
``find_budget_overflow_sessions``, chunk propagation), the ``/new``
pre-seed summarize gate (``_maybe_summarize_on_new``), and source-level
guards that (a) both dispatch paths summarize BEFORE building the seed and
(b) the background job routes thread-keyed windows through THE common
per-thread unit (``summarize_thread``) — the same function the /new path
calls.

Live-DB tests (marked ``integration``) prove ``summarize_thread`` end to
end: summary row stamped with the thread's session_id, sources flagged,
protected tail kept raw.

    uv run pytest tests/test_session_summaries.py                 # hermetic
    uv run pytest -m integration tests/test_session_summaries.py  # live-DB too
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_bawt.memory.summarization import (
    Session,
    detect_sessions,
    find_budget_overflow_sessions,
    group_messages_by_thread,
    split_session_into_chunks,
)
from llm_bawt.service.session_lifecycle.bridge_reset import BridgeSessionResetMixin

SRC = Path(__file__).resolve().parents[1] / "src"


def _msg(mid, ts, sid=None, role="user", content="hello world"):
    return {
        "id": mid, "role": role, "content": content,
        "timestamp": ts, "session_id": sid,
    }


# ──────────────────────────────────────────────────────────────────────────
# group_messages_by_thread
# ──────────────────────────────────────────────────────────────────────────

class TestGroupMessagesByThread:
    def test_groups_by_session_id_not_gaps(self):
        """Messages 5h apart in ONE thread stay one Session; interleaved
        threads split — the exact opposite of gap detection."""
        msgs = [
            _msg("a1", 100.0, "t1"),
            _msg("b1", 200.0, "t2"),
            _msg("a2", 100.0 + 5 * 3600, "t1"),  # 5h gap, same thread
            _msg("b2", 300.0, "t2"),
        ]
        sessions = group_messages_by_thread(msgs)
        assert len(sessions) == 2
        by_id = {s.session_id: s for s in sessions}
        assert by_id["t1"].message_ids == ["a1", "a2"]
        assert by_id["t2"].message_ids == ["b1", "b2"]

    def test_every_session_carries_its_thread_id(self):
        sessions = group_messages_by_thread(
            [_msg("a", 1.0, "t1"), _msg("b", 2.0, "t2")]
        )
        assert all(s.session_id for s in sessions)

    def test_null_session_rows_fall_back_to_gap_detection(self):
        msgs = [
            _msg("x1", 100.0),
            _msg("x2", 110.0),
            _msg("x3", 110.0 + 2 * 3600),  # >1h gap -> second window
        ]
        sessions = group_messages_by_thread(msgs, session_gap_seconds=3600)
        assert len(sessions) == 2
        assert all(s.session_id is None for s in sessions)

    def test_summary_rows_excluded(self):
        msgs = [
            _msg("a", 1.0, "t1"),
            _msg("s", 2.0, "t1", role="summary"),
        ]
        sessions = group_messages_by_thread(msgs)
        assert len(sessions) == 1
        assert sessions[0].message_ids == ["a"]

    def test_sorted_by_start_timestamp(self):
        msgs = [_msg("b", 500.0, "t2"), _msg("a", 100.0, "t1")]
        sessions = group_messages_by_thread(msgs)
        assert [s.session_id for s in sessions] == ["t1", "t2"]

    def test_empty(self):
        assert group_messages_by_thread([]) == []


# ──────────────────────────────────────────────────────────────────────────
# find_budget_overflow_sessions is thread-keyed now
# ──────────────────────────────────────────────────────────────────────────

class TestOverflowThreadKeyed:
    def test_overflow_windows_carry_session_id(self):
        # Tiny budget forces old messages into overflow; they span two
        # threads with NO time gap — gap detection would have merged them.
        big = "x" * 400
        msgs = [
            _msg(f"m{i}", 100.0 + i, "t1" if i < 6 else "t2", content=big)
            for i in range(12)
        ]
        sessions = find_budget_overflow_sessions(
            msgs, max_context_tokens=700, protected_recent_turns=1,
            min_messages_per_session=2,
        )
        assert sessions, "expected overflow with a tiny budget"
        assert all(s.session_id in ("t1", "t2") for s in sessions)
        for s in sessions:
            assert all(m.get("session_id") == s.session_id for m in s.messages)


# ──────────────────────────────────────────────────────────────────────────
# chunk splitting preserves the thread id
# ──────────────────────────────────────────────────────────────────────────

class TestChunkPropagation:
    def test_chunks_inherit_session_id(self):
        big = "y" * 2000
        msgs = [_msg(f"c{i}", float(i), "t9", content=big) for i in range(10)]
        session = Session(
            start_timestamp=0.0, end_timestamp=9.0, messages=msgs,
            message_ids=[m["id"] for m in msgs], session_id="t9",
        )
        chunks = split_session_into_chunks(session, max_tokens_per_chunk=1000)
        assert len(chunks) > 1
        assert all(c.session_id == "t9" for c in chunks)

    def test_gap_detected_sessions_have_no_session_id(self):
        sessions = detect_sessions([_msg("a", 1.0), _msg("b", 2.0)])
        assert len(sessions) == 1
        assert sessions[0].session_id is None


# ──────────────────────────────────────────────────────────────────────────
# Common per-thread summarizer policy
# ──────────────────────────────────────────────────────────────────────────

class TestSummarizeThreadPolicy:
    def test_per_call_minimum_allows_short_summary_only_thread(self):
        from llm_bawt.memory.summarization import HistorySummarizer

        rows = [
            SimpleNamespace(
                id="u1", role="user", content="what is next",
                timestamp=1.0, session_id="thread-short",
                author_entity_type="user", author_entity_id="u",
            ),
            SimpleNamespace(
                id="a1", role="assistant", content="TASK-702 is next",
                timestamp=2.0, session_id="thread-short",
                author_entity_type="bot", author_entity_id="b",
            ),
        ]

        class _Result:
            def fetchall(self):
                return rows

        class _Connection:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def execute(self, *_args, **_kwargs):
                return _Result()

        summarizer = HistorySummarizer.__new__(HistorySummarizer)
        summarizer._backend = SimpleNamespace(
            engine=SimpleNamespace(connect=lambda: _Connection()),
            _messages_table_name="messages_p_test",
        )
        summarizer.min_messages_per_session = 4
        summarizer.protected_recent_turns = 3
        summarizer.summarize_session = lambda session, _fallback: {
            "success": True,
            "created": True,
            "message_count": session.message_count,
        }

        baseline = summarizer.summarize_thread("thread-short")
        assert baseline["summaries_created"] == 0

        forced = summarizer.summarize_thread(
            "thread-short", min_messages=1, protect_recent_turns=False,
        )
        assert forced["summaries_created"] == 1
        assert forced["messages_summarized"] == 2


# ──────────────────────────────────────────────────────────────────────────
# /new pre-seed summarize gate
# ──────────────────────────────────────────────────────────────────────────

class _Bridge(BridgeSessionResetMixin):
    def __init__(self, bg_client=None):
        self.config = SimpleNamespace(
            DEFAULT_USER="operator", REDIS_URL="redis://localhost:6379",
            resolve_summarization_job=lambda: {"model": "job-model"},
        )
        self._bg_client = bg_client
        self.bg_client_calls = 0

    # TASK-857: the /new pre-seed summarize borrows the GLOBAL background job
    # client (InstanceManagerMixin in prod); stubbed here.
    def _get_background_client(self, model_override=None, job=None, allow_fallback=False, heuristic_fallback=False,
                               bot_id=None):
        self.bg_client_calls += 1
        return self._bg_client, ("bg-model" if self._bg_client else None)


def _llm(scope="inline+summaries", backend=...):
    if backend is ...:
        backend = SimpleNamespace(
            user_id="operator", get_active_session=lambda: {"id": "thread-1"},
        )

    def _resolve(key):
        assert key == "history_scope"
        return SimpleNamespace(value=scope)

    return SimpleNamespace(
        history_manager=SimpleNamespace(_db_backend=backend),
        config_resolver=SimpleNamespace(resolve_scalar=_resolve),
    )


class TestMaybeSummarizeOnNew:
    def test_non_new_prompt_is_noop(self):
        assert _Bridge()._maybe_summarize_on_new(_llm(), "byte", "hello") is False

    def test_thread_bound_turn_is_noop(self):
        assert _Bridge()._maybe_summarize_on_new(
            _llm(), "byte", "/new",
            thread_binding={
                "thread_session_id": "old-thread", "explicit_thread": True,
            },
        ) is False

    def test_active_thread_binding_still_summarizes_that_thread(self, monkeypatch):
        calls = {}

        class _FakeSummarizer:
            def __init__(self, config, bot_id, summarize_fn=None, **kw):
                pass

            def summarize_thread(self, session_id, protect_recent_turns=False, **kw):
                calls["session_id"] = session_id
                return {"summaries_created": 1, "messages_summarized": 2, "errors": []}

        import llm_bawt.memory.summarization as summod
        monkeypatch.setattr(summod, "HistorySummarizer", _FakeSummarizer)

        assert _Bridge()._maybe_summarize_on_new(
            _llm(), "byte", "/new",
            thread_binding={"thread_session_id": "active-bound-thread"},
        ) is True
        assert calls == {"session_id": "active-bound-thread"}

    @pytest.mark.parametrize("scope", ["inline", "none"])
    def test_summaryless_scope_is_noop(self, scope):
        """With summaries off, summarizing would only starve the seed."""
        assert _Bridge()._maybe_summarize_on_new(
            _llm(scope=scope), "byte", "/new"
        ) is False

    def test_no_active_session_is_noop(self):
        backend = SimpleNamespace(user_id="operator", get_active_session=lambda: None)
        assert _Bridge()._maybe_summarize_on_new(
            _llm(backend=backend), "byte", "/new"
        ) is False

    def test_missing_backend_is_noop(self):
        assert _Bridge()._maybe_summarize_on_new(
            _llm(backend=None), "byte", "/new"
        ) is False

    def test_new_with_summaries_scope_runs_common_unit(self, monkeypatch):
        """/new + summary scope reaches summarize_thread with the ACTIVE
        thread id and the protected tail kept raw."""
        calls = {}

        class _FakeSummarizer:
            def __init__(self, config, bot_id, summarize_fn=None, **kw):
                calls["bot_id"] = bot_id

            def summarize_thread(
                self,
                session_id,
                protect_recent_turns=False,
                min_messages=None,
                **kw,
            ):
                calls["session_id"] = session_id
                calls["protect"] = protect_recent_turns
                calls["min_messages"] = min_messages
                return {"summaries_created": 1, "messages_summarized": 4,
                        "errors": []}

        import llm_bawt.memory.summarization as summod
        monkeypatch.setattr(summod, "HistorySummarizer", _FakeSummarizer)

        assert _Bridge()._maybe_summarize_on_new(_llm(), "byte", "/new") is True
        assert calls == {
            "bot_id": "byte",
            "session_id": "thread-1",
            "protect": True,
            "min_messages": None,
        }

    def test_summary_only_scope_summarizes_short_thread_without_raw_fallback(
        self, monkeypatch
    ):
        """A summary-only /new must not lose a short outgoing thread.

        Raw messages are intentionally excluded from the seed in this scope, so
        protecting the recent tail or applying the background-job minimum would
        leave the conversation represented by neither raw nor summary context.
        """
        calls = {}

        class _FakeSummarizer:
            def __init__(self, config, bot_id, summarize_fn=None, **kw):
                calls["bot_id"] = bot_id

            def summarize_thread(
                self,
                session_id,
                protect_recent_turns=False,
                min_messages=None,
                **kw,
            ):
                calls["session_id"] = session_id
                calls["protect"] = protect_recent_turns
                calls["min_messages"] = min_messages
                return {"summaries_created": 1, "messages_summarized": 2,
                        "errors": []}

        import llm_bawt.memory.summarization as summod
        monkeypatch.setattr(summod, "HistorySummarizer", _FakeSummarizer)

        assert _Bridge()._maybe_summarize_on_new(
            _llm(scope="summaries"), "loopy", "/new"
        ) is True
        assert calls == {
            "bot_id": "loopy",
            "session_id": "thread-1",
            "protect": False,
            "min_messages": 1,
        }

# ──────────────────────────────────────────────────────────────────────────
# Source-level drift guards
# ──────────────────────────────────────────────────────────────────────────

class TestCallSiteGuards:
    def test_summarize_before_seed_in_shared_reset_execution(self):
        """The dispatch path invokes the summarize-before-seed executor."""
        executor = (SRC / "llm_bawt/service/session_lifecycle/execution.py").read_text()
        assert executor.index("service._maybe_summarize_on_new(") < executor.index(
            "seed = maybe_build_session_seed("
        )
        text = (SRC / "llm_bawt/service/chat_streaming.py").read_text()
        assert "NewSessionExecution.prepare_agent(" in text

    def test_chat_new_summarizes_before_rotation(self):
        text = (SRC / "llm_bawt/service/session_lifecycle/execution.py").read_text()
        branch = text[text.index("def prepare_chat("):text.index("def typed_follow_up(")]
        assert branch.index("_maybe_summarize_on_new") < branch.index(
            "_rotate_chat_session"
        )
        # The call is offloaded to a worker thread (TASK-2541, TASK-3761)
        # so the event loop never blocks on the summary.
        text = (SRC / "llm_bawt/service/chat_streaming.py").read_text()
        assert re.search(r"await run_in_thread\(\s*NewSessionExecution\.prepare_chat,", text)

    def test_job_routes_thread_windows_through_common_unit(self):
        """summarize_eligible_sessions must call summarize_thread for
        thread-keyed windows — the shared unit with the /new path."""
        text = (SRC / "llm_bawt/memory/summarization.py").read_text()
        body = text[text.index("def summarize_eligible_sessions"):]
        body = body[:body.index("\n    def ")]
        assert "self.summarize_thread(" in body

    def test_live_window_cutter_is_thread_keyed(self):
        """find_budget_overflow_sessions must group by thread, not call
        detect_sessions directly."""
        text = (SRC / "llm_bawt/memory/summarization.py").read_text()
        body = text[text.index("def find_budget_overflow_sessions"):]
        body = body[:body.index("\ndef ", 10)]
        assert "group_messages_by_thread(" in body
        assert "detect_sessions(" not in body


# ──────────────────────────────────────────────────────────────────────────
# Live-DB integration: summarize_thread end to end
# ──────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.usefixtures("private_app_pg")
class TestSummarizeThreadLive:
    @pytest.fixture()
    def env(self):
        from llm_bawt.memory.summarization import HistorySummarizer
        from llm_bawt.memory.postgresql import PARENT_TABLES, partition_name, PostgreSQLMemoryBackend
        from sqlalchemy import text as sql_text

        from tests.pg_isolation import require_test_db_config
        config = require_test_db_config()
        bot_id = f"_t641_{uuid.uuid4().hex[:12]}"  # test-owned partitions only
        thread_id = str(uuid.uuid4())
        backend = PostgreSQLMemoryBackend(config, bot_id)
        table = backend._messages_table_name

        msg_ids = [str(uuid.uuid4()) for _ in range(16)]
        with backend.engine.connect() as conn:
            conn.execute(sql_text(
                "INSERT INTO sessions (id, bot_id, user_id, status, started_at)"
                " VALUES (:id, :bot, 'task641-test', 'archived', NOW())"
            ), {"id": thread_id, "bot": bot_id})
            for i, mid in enumerate(msg_ids):
                conn.execute(sql_text(f"""
                    INSERT INTO {table}
                        (id, role, content, timestamp, session_id)
                    VALUES (:id, :role, :content, :ts, :sid)
                """), {
                    "id": mid,
                    "role": "user" if i % 2 == 0 else "assistant",
                    "content": f"task641 probe message {i} about testing summaries",
                    "ts": 1000000.0 + i * 60,
                    "sid": thread_id,
                })
            conn.commit()

        summarizer = HistorySummarizer(
            config, bot_id=bot_id,
            summarize_fn=lambda s: None,  # force heuristic — no LLM in tests
        )
        try:
            yield SimpleNamespace(
                summarizer=summarizer, backend=backend, table=table,
                thread_id=thread_id, msg_ids=msg_ids, sql_text=sql_text,
            )
        finally:
            with backend.engine.begin() as conn:
                for parent in PARENT_TABLES:
                    conn.execute(sql_text(f"DROP TABLE IF EXISTS {partition_name(parent, bot_id)}"))
                conn.execute(sql_text(
                    "DELETE FROM sessions WHERE id = :sid"
                ), {"sid": thread_id})

    def test_summary_row_stamped_with_thread_id(self, env):
        result = env.summarizer.summarize_thread(env.thread_id)
        assert result["success"] and result["summaries_created"] >= 1

        with env.backend.engine.connect() as conn:
            rows = conn.execute(env.sql_text(f"""
                SELECT id, session_id FROM {env.table}
                WHERE role = 'summary' AND session_id = :sid
            """), {"sid": env.thread_id}).fetchall()
            assert rows, "summary row must carry the thread's session_id"

            flagged = conn.execute(env.sql_text(f"""
                SELECT count(*) FROM {env.table}
                WHERE id = ANY(:ids) AND summarized = TRUE
            """), {"ids": env.msg_ids}).scalar()
            assert flagged == len(env.msg_ids)

    def test_protected_tail_stays_raw(self, env):
        protected = env.summarizer.protected_recent_turns * 2
        # Fixture seeds enough rows that the pre-tail candidates clear
        # min_messages_per_session — otherwise this is a legitimate no-op.
        assert len(env.msg_ids) - protected >= env.summarizer.min_messages_per_session
        result = env.summarizer.summarize_thread(
            env.thread_id, protect_recent_turns=True,
        )
        assert result["success"] and result["summaries_created"] >= 1
        with env.backend.engine.connect() as conn:
            raw = conn.execute(env.sql_text(f"""
                SELECT count(*) FROM {env.table}
                WHERE session_id = :sid AND role IN ('user','assistant')
                  AND COALESCE(summarized, FALSE) = FALSE
            """), {"sid": env.thread_id}).scalar()
            assert raw == protected

    def test_below_minimum_is_noop(self, env):
        # Summarize everything first, then a second call has nothing left.
        env.summarizer.summarize_thread(env.thread_id)
        result = env.summarizer.summarize_thread(env.thread_id)
        assert result["success"] and result["summaries_created"] == 0


class TestNewPreSeedUsesBackgroundClient:
    """TASK-857: /new summarizes with the global job client, not /v1/llm/complete."""

    def test_summarize_fn_routes_through_background_client(self, monkeypatch):
        import llm_bawt.memory.summarization as summod

        captured = {}

        class _FakeSummarizer:
            def __init__(self, config, bot_id, summarize_fn=None, **kw):
                captured["fn"] = summarize_fn

            def summarize_thread(self, session_id, **kw):
                return {"summaries_created": 1, "messages_summarized": 2, "errors": []}

        monkeypatch.setattr(summod, "HistorySummarizer", _FakeSummarizer)
        seen = {}

        def _fake_with_client(session, client, config=None, **kw):
            seen["client"] = client
            return "LLM SUMMARY"

        monkeypatch.setattr(summod, "summarize_session_with_client", _fake_with_client)

        bg = object()
        bridge = _Bridge(bg_client=bg)
        assert bridge._maybe_summarize_on_new(_llm(), "byte", "/new") is True
        assert bridge.bg_client_calls == 1
        assert captured["fn"](SimpleNamespace()) == "LLM SUMMARY"
        assert seen["client"] is bg

    def test_model_outage_still_seeds_with_the_heuristic(self, monkeypatch):
        import llm_bawt.memory.summarization as summod

        def _down(*_a, **_kw):
            raise summod.SummaryModelUnavailable("down")

        class _FakeSummarizer:
            def __init__(self, config, bot_id, summarize_fn=None, **kw):
                self.fn = summarize_fn

            def summarize_thread(self, session_id, **kw):
                assert self.fn(SimpleNamespace()) is None
                return {"summaries_created": 1, "messages_summarized": 1, "errors": []}

        monkeypatch.setattr(summod, "summarize_session_with_client", _down)
        monkeypatch.setattr(summod, "HistorySummarizer", _FakeSummarizer)
        assert _Bridge(bg_client=object())._maybe_summarize_on_new(_llm(), "byte", "/new") is True

    def test_no_background_client_still_runs_heuristic_path(self, monkeypatch):
        import llm_bawt.memory.summarization as summod

        class _FakeSummarizer:
            def __init__(self, config, bot_id, summarize_fn=None, **kw):
                self.fn = summarize_fn

            def summarize_thread(self, session_id, **kw):
                # summarize_fn must degrade to None => HistorySummarizer heuristic
                assert self.fn(SimpleNamespace()) is None
                return {"summaries_created": 1, "messages_summarized": 1, "errors": []}

        monkeypatch.setattr(summod, "HistorySummarizer", _FakeSummarizer)
        assert _Bridge(bg_client=None)._maybe_summarize_on_new(_llm(), "byte", "/new") is True


class TestResummarizeHeuristicSummaries(TestSummarizeThreadLive):
    """TASK-857: heuristic rows written while the job model was broken get
    regenerated in place once a real client exists."""

    def test_heuristic_row_is_replaced_by_llm_summary(self, env):
        created = env.summarizer.summarize_thread(env.thread_id)
        assert created["success"] and created["summaries_created"] >= 1

        with env.backend.engine.connect() as conn:
            before = conn.execute(env.sql_text(f"""
                SELECT id, content, summary_metadata FROM {env.table}
                WHERE role = 'summary' AND session_id = :sid
            """), {"sid": env.thread_id}).fetchall()
        assert before
        assert all(
            r.summary_metadata["summarization_method"] == "heuristic" for r in before
        )

        # Scoped to this test's thread so production rows are never touched.
        preview = env.summarizer.resummarize_heuristic_summaries(
            limit=10, thread_id=env.thread_id, dry_run=True,
        )
        assert preview["targeted"] == len(before)
        assert preview["regenerated"] == 0

        env.summarizer._summarize_fn = lambda s: "Summary: regenerated by the job model."
        result = env.summarizer.resummarize_heuristic_summaries(
            limit=10, thread_id=env.thread_id,
        )
        assert result["regenerated"] == len(before), result

        with env.backend.engine.connect() as conn:
            after = conn.execute(env.sql_text(f"""
                SELECT id, content, summary_metadata FROM {env.table}
                WHERE role = 'summary' AND session_id = :sid
            """), {"sid": env.thread_id}).fetchall()
        assert len(after) == len(before)
        assert {r.id for r in after}.isdisjoint({r.id for r in before})
        assert all(
            r.summary_metadata["summarization_method"] == "llm" for r in after
        )
        assert all("regenerated by the job model" in r.content for r in after)

    def _down(self, _session):
        from llm_bawt.memory.summarization import SummaryModelUnavailable
        raise SummaryModelUnavailable("down")

    def test_outage_stores_nothing_and_keeps_messages_raw(self, env):
        env.summarizer._summarize_fn = self._down
        result = env.summarizer.summarize_thread(env.thread_id, max_tokens_per_chunk=60)
        assert result["model_unavailable"] and result["summaries_created"] == 0
        assert len(result["errors"]) == 1  # stopped at the first chunk
        with env.backend.engine.connect() as conn:
            assert conn.execute(env.sql_text(
                f"SELECT count(*) FROM {env.table} WHERE role = 'summary' OR summarized"
            )).scalar() == 0

    def test_refused_rows_are_given_up_but_outages_do_not_count(self, env):
        from types import SimpleNamespace

        from llm_bawt.memory.summarization import RESUMMARIZE_MAX_ATTEMPTS
        from llm_bawt.service.scheduler import JobScheduler

        env.summarizer.summarize_thread(env.thread_id)

        def targeted():
            count = env.summarizer.resummarize_heuristic_summaries(dry_run=True)["targeted"]
            # The scheduler's probe must agree, or an idle bot is never retried.
            model = {"model": "fixture"}
            assert JobScheduler(env.backend.engine, SimpleNamespace(config=None)
                                )._heuristic_summaries_waiting(env.summarizer.bot_id, model) is (count > 0)
            return count

        env.summarizer._summarize_fn = self._down
        for _ in range(RESUMMARIZE_MAX_ATTEMPTS + 1):
            env.summarizer.resummarize_heuristic_summaries()
        assert targeted() == 1
        env.summarizer._summarize_fn = lambda s: None
        for _ in range(RESUMMARIZE_MAX_ATTEMPTS):
            assert targeted() == 1
            env.summarizer.resummarize_heuristic_summaries()
        assert targeted() == 0

    def test_second_pass_finds_nothing_left(self, env):
        env.summarizer.summarize_thread(env.thread_id)
        env.summarizer._summarize_fn = lambda s: "Summary: regenerated."
        env.summarizer.resummarize_heuristic_summaries(limit=10, thread_id=env.thread_id)
        again = env.summarizer.resummarize_heuristic_summaries(
            limit=10, thread_id=env.thread_id, dry_run=True,
        )
        assert again["targeted"] == 0
