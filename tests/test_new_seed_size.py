"""TASK-3395: "/new 1h", "/new 90m", "/new 30k" set how much raw history seeds the new session."""

import time
from types import SimpleNamespace

from agent_bridge.continuity import format_reset_receipt
from agent_bridge.maintenance import (
    SeedSize,
    is_reset_bookkeeping,
    new_command_follow_up,
    parse_new_command,
)
from llm_bawt.memory.session_compaction import CompactionWindow
from llm_bawt.memory.session_continuity import seed_empty_reason
from llm_bawt.models.message import Message
from llm_bawt.memory.history import HistoryManager
from llm_bawt.utils.token_estimate import estimate_message_tokens
from tests.context_rows import context_rows
from tests.setting_doubles import settings_reader


class _Client:
    console = SimpleNamespace(print=lambda *a, **k: None)


def _history(settings: dict) -> HistoryManager:
    config = SimpleNamespace(HISTORY_FILE=None, SYSTEM_MESSAGE="system", MAX_CONTEXT_MESSAGES=0)
    return HistoryManager(
        client=_Client(), config=config, bot_id="sample",
        settings_getter=settings_reader(settings),
    )


def _turns(n: int, *, session: str = "t1", start: float, step: float = 60.0,
           words: int = 40, tag: str = "") -> list:
    out = []
    for i in range(n):
        body = " ".join(["word"] * words)
        at = start + i * step
        out.append(Message("user", f"{tag}q{i} {body}", timestamp=at, db_id=f"{tag}u{i}",
                           session_id=session))
        out.append(Message("assistant", f"{tag}a{i} {body}", timestamp=at + 1,
                           db_id=f"{tag}a{i}", session_id=session))
    return out


def _raw(messages: list) -> list:
    return [m for m in messages if m.role in ("user", "assistant")]


def _tokens(messages: list) -> int:
    return sum(estimate_message_tokens(m.content) for m in messages)


# ── Parser ────────────────────────────────────────────────────────────────


def test_a_leading_size_is_parsed_and_the_rest_is_the_follow_up():
    assert parse_new_command("/new 1h") == parse_new_command("/new 60m")
    assert parse_new_command("/new 1h").seed == SeedSize(minutes=60)
    assert parse_new_command("/new 90m").seed == SeedSize(minutes=90)
    assert parse_new_command("/new 30k").seed == SeedSize(tokens=30_000)
    command = parse_new_command("/new 1h continue the deploy")
    assert (command.seed, command.follow_up) == (SeedSize(minutes=60), "continue the deploy")
    assert new_command_follow_up("/new 30k") is None


def test_days_and_weeks_are_windows_not_messages():
    week = parse_new_command("/new 7d")
    assert week.seed == SeedSize(minutes=7 * 24 * 60)
    assert week.follow_up is None and is_reset_bookkeeping("user", "/new 7d")
    assert week == parse_new_command("/new 1W")
    assert week.seed.label == "7d"
    command = parse_new_command("/new 2w keep going")
    assert command.seed == SeedSize(minutes=14 * 24 * 60)
    assert command.follow_up == "keep going"
    assert new_command_follow_up("/new 0d") == "0d"


def test_only_an_exact_first_token_is_a_size():
    for text, follow_up in (("/new hello", "hello"), ("/new 0h", "0h"), ("/new 1.5h", "1.5h"),
                            ("/new 1hr later", "1hr later"), ("/new later 1h", "later 1h")):
        command = parse_new_command(text)
        assert command.seed is None and command.follow_up == follow_up
    assert parse_new_command("/new").seed is None
    assert parse_new_command("/newspaper 1h") is None


def test_a_sized_bare_new_is_reset_bookkeeping():
    assert is_reset_bookkeeping("user", "/new 1h")
    assert not is_reset_bookkeeping("user", "/new 1h keep going")


def test_labels_and_stored_form_round_trip():
    for text, label in (("1h", "1h"), ("90m", "90m"), ("120m", "2h"), ("30k", "30k")):
        size = SeedSize.parse(text)
        assert size.label == label
        assert SeedSize.from_dict(size.to_dict()) == size
    assert SeedSize.from_dict({"minutes": 0}) is None
    assert SeedSize.from_dict({"tokens": True}) is None
    assert SeedSize.from_dict({"label": "1h"}) is None


# ── Assembly: the size replaces only the raw limits ───────────────────────


def test_a_token_size_replaces_history_tokens_for_the_seed():
    pool = _turns(60, start=1_000.0)
    hm = _history({"history_tokens": 300})
    hm.messages = list(pool)

    default = _raw(context_rows(hm, max_tokens=100_000, delivery="seed"))
    size = {"seed_size": SeedSize(tokens=3_000), "seed_anchor": 10_000.0}
    sized = _raw(context_rows(hm, max_tokens=100_000, delivery="seed", **size))

    assert _tokens(default) <= 300 < _tokens(sized) <= 3_000
    assert sized[-1].content == pool[-1].content
    assert hm.last_assembly["seed_size"] == {"label": "3k", "cap_tokens": 3_000, "clamped": False}


def test_a_token_size_is_not_exceeded_to_keep_a_whole_prior_turn():
    # Review finding: the newest-complete-turn floor must not push prior
    # history past an explicit /new size; only an in-flight turn may.
    hm = _history({"history_tokens": 300})
    hm.messages = _turns(1, start=1_000.0, words=600)
    size = {"seed_size": SeedSize(tokens=1_000), "seed_anchor": 10_000.0}

    raw = _raw(context_rows(hm, max_tokens=100_000, delivery="seed", **size))

    assert _tokens(raw) <= 1_000
    assert hm.last_assembly["seed_size"]["clamped"] is False

    # An unanswered row left by a stopped turn is prior history for a seed
    # built between turns: the cap holds.
    hm.messages.append(Message("user", " ".join(["word"] * 1_500), timestamp=1_200.0,
                               db_id="u-live", session_id="t1"))
    raw = _raw(context_rows(hm, max_tokens=100_000, delivery="seed", **size))
    assert _tokens(raw) <= 1_000
    assert all(m.db_id != "u-live" for m in raw)

    # On a live inline turn that row is the in-flight message: kept whole.
    raw = _raw(context_rows(hm, max_tokens=100_000, **size))
    assert raw[-1].db_id == "u-live"


def test_a_time_window_seeds_exactly_the_rows_inside_it_and_ignores_max_age():
    now = 100_000.0
    old = _turns(10, start=now - 5 * 3600, tag="o")
    recent = _turns(10, start=now - 50 * 60, step=60, tag="r")  # the last 50 minutes
    hm = _history({"history_tokens": 100, "history_max_age_hours": 0})
    hm.messages = old + recent
    size = {"seed_size": SeedSize(minutes=60), "seed_anchor": now}

    raw = _raw(context_rows(hm, max_tokens=100_000, delivery="seed", **size))

    assert [m.content for m in raw] == [m.content for m in recent]

    # history_max_age_hours is a raw limit too: the size replaces it.
    hm2 = _history({"history_tokens": 100, "history_max_age_hours": 1})
    hm2.messages = old + recent
    size2 = {"seed_size": SeedSize(minutes=6 * 60), "seed_anchor": now}
    assert len(_raw(context_rows(hm2, max_tokens=100_000, delivery="seed", **size2))) == 40


def test_a_large_size_is_capped_at_the_compaction_target_and_says_so():
    pool = _turns(200, start=1_000.0)
    hm = _history({"history_tokens": 300, "session_compact_threshold_pct": 70,
                   "session_compact_target_pct": 40})
    hm.messages = list(pool)
    size = {"seed_size": SeedSize(tokens=100_000), "seed_anchor": 10**6}

    raw = _raw(context_rows(hm, max_tokens=10_000, delivery="seed", **size))

    assert _tokens(raw) <= 4_000  # 40% of the 10k prompt budget
    assert hm.last_assembly["seed_size"] == {"label": "100k", "cap_tokens": 4_000, "clamped": True}


def test_summaries_and_their_count_still_apply_outside_the_window():
    now = 100_000.0
    summaries = [Message("summary", f"[HISTORICAL SUMMARY]\nolder {i}", timestamp=10.0 + i,
                         db_id=f"s{i}", session_id=f"old{i}") for i in range(4)]
    recent = _turns(3, start=now - 600, tag="r")
    hm = _history({"history_tokens": 100, "summary_count": 2})
    hm.messages = summaries + recent
    size = {"seed_size": SeedSize(minutes=60), "seed_anchor": now}

    out = context_rows(hm, max_tokens=100_000, delivery="seed", **size)

    assert [m.db_id for m in out if m.role == "summary"] == ["s2", "s3"]
    assert len(_raw(out)) == 6


class _SummaryReader:
    def __init__(self, sources: dict):
        self.sources = sources

    def get_messages_for_summary(self, summary_id):
        return list(self.sources.get(summary_id, []))


def test_a_time_window_reaches_back_into_summarized_sessions():
    """The size reaches across sessions; a summary inside it becomes its raw rows."""
    now = 100_000.0
    inside = _turns(5, session="s-in", start=now - 40 * 60, tag="i")
    straddling = _turns(5, session="s-st", start=now - 70 * 60, step=5 * 60, tag="x")
    current = _turns(2, session="t2", start=now - 60, tag="c")
    summaries = [
        Message("summary", "[HISTORICAL SUMMARY]\nstraddling", timestamp=now - 50 * 60,
                db_id="sum-st", session_id="s-st"),
        Message("summary", "[HISTORICAL SUMMARY]\ninside", timestamp=now - 20 * 60,
                db_id="sum-in", session_id="s-in"),
    ]
    hm = _history({"history_tokens": 100})
    hm._db_backend = _SummaryReader({"sum-in": inside, "sum-st": straddling})
    hm.messages = summaries + current
    size = {"seed_size": SeedSize(minutes=60), "seed_anchor": now}

    out = context_rows(hm, max_tokens=100_000, delivery="seed", **size)

    # Both summaries are replaced; only the straddling session's in-window rows come back.
    assert not [m for m in out if m.role == "summary"]
    kept = {m.db_id for m in _raw(out)}
    assert {m.db_id for m in inside} <= kept
    assert all(m.timestamp >= now - 3600 for m in _raw(out))
    assert any(m.db_id.startswith("x") for m in _raw(out))
    assert hm.last_assembly["expand_stop"] == "window"


def test_a_chat_session_reads_its_size_from_its_continuity_record():
    """Chat bots assemble each turn: the size lives on the session, counted from its reset."""
    reset_at = 50_000.0
    old = _turns(10, start=reset_at - 5 * 3600, tag="o")
    recent = _turns(5, start=reset_at - 30 * 60, tag="r")
    current = _turns(30, session="t2", start=reset_at + 60, tag="c")
    hm = _history({"history_tokens": 100})
    hm._db_backend = SimpleNamespace(get_active_session=lambda: {
        "id": "t2",
        "session_metadata": {"continuity": {
            "captured_at": reset_at,
            "settings": {"seed_size": {"minutes": 60, "label": "1h"}},
        }},
    })
    hm.messages = old + recent + current
    window = CompactionWindow(threshold=10**6, target=10**5)

    raw = _raw(context_rows(hm, max_tokens=10**6, compaction=window))

    # The window does not slide as the session goes on: it counts from the reset.
    assert [m.db_id for m in raw] == [m.db_id for m in recent + current]


def test_a_chat_session_without_a_size_keeps_the_history_tokens_window():
    earlier = _turns(40, start=1_000.0)
    current = _turns(1, session="t2", start=1_000.0 + 12 * 3600, tag="n")
    hm = _history({"history_tokens": 300})
    hm._db_backend = SimpleNamespace(get_active_session=lambda: {
        "id": "t2", "session_metadata": {"continuity": {"captured_at": 1.0, "settings": {}}},
    })
    hm.messages = earlier + current
    window = CompactionWindow(threshold=10**6, target=10**5)

    raw = _raw(context_rows(hm, max_tokens=10**6, compaction=window))

    assert hm.last_assembly["raw_cap"] == 300 and hm.last_assembly["seed_size"] is None
    assert _tokens(raw) <= 300


# ── Receipt ───────────────────────────────────────────────────────────────


def _manifest(size: dict | None) -> dict:
    return {"status": "restored", "summary_count": 1, "message_count": 12,
            "approx_tokens": 4_200, "oldest_timestamp": None, "newest_timestamp": None,
            "settings": {"seed_size": size} if size else {}}


def test_the_receipt_names_the_size_and_a_cap():
    plain = format_reset_receipt(_manifest(None))
    assert "sized by" not in plain
    sized = format_reset_receipt(_manifest({"minutes": 60, "label": "1h", "clamped": False,
                                            "cap_tokens": 40_000}))
    assert "Carried over 12 recent messages and 1 summary (about 4.2k tokens)." in sized
    assert "You asked for 1h of history." in sized and "limit" not in sized
    capped = format_reset_receipt(_manifest({"tokens": 100_000, "label": "100k", "clamped": True,
                                             "cap_tokens": 72_000}))
    assert "You asked for 100k of history; this bot's context limit allows about 72.0k tokens." in capped


def test_an_empty_window_says_which_window():
    reason = seed_empty_reason([], {"history_scope": "inline", "history_max_age_hours": 3,
                                    "seed_size": {"minutes": 90, "label": "90m"}})
    assert reason.startswith("no messages from the last 90m")


def test_time_is_counted_from_now_when_the_seed_builder_sets_no_anchor():
    hm = _history({"history_tokens": 100})
    hm.messages = _turns(3, start=time.time() - 600)
    assert len(_raw(context_rows(
        hm, max_tokens=100_000, delivery="seed", seed_size=SeedSize(minutes=60),
    ))) == 6


def _warm(settings: dict, messages: list) -> HistoryManager:
    """A chat manager whose last turn compacted, in a session with a size of its own."""
    hm = _history(settings)
    hm._db_backend = SimpleNamespace(get_active_session=lambda: {
        "id": "t1",
        "session_metadata": {"continuity": {
            "captured_at": 2_000.0, "settings": {"seed_size": {"minutes": 600, "label": "10h"}},
        }},
    })
    hm.messages = messages
    context_rows(hm, max_tokens=100_000, compaction=CompactionWindow(threshold=300, target=100))
    return hm


def test_a_time_window_seed_with_nothing_inside_it_is_empty_cold_or_warm():
    # Review finding: the last row and a warm manager's "current session"
    # rows are live-turn exemptions only; a seed built between turns from a
    # pool wholly outside the window carries no raw rows.
    pool = _turns(1, start=1_000.0)
    cold = _history({"history_tokens": 12_000})
    cold.messages = pool
    for hm in (cold, _warm({"history_tokens": 12_000}, pool)):
        payload = hm.build_context_payload(
            delivery="seed", max_tokens=100_000,
            seed_size=SeedSize(minutes=60), seed_anchor=50_000.0,
        )

        assert payload.conversation_messages == []


def test_a_warm_seed_keeps_the_summary_count():
    # Same class: a warm manager must not lift summary_count for a sized seed.
    hm = _warm({"history_tokens": 12_000, "summary_count": 2}, [
        Message("summary", f"summary {i}", timestamp=100.0 + i, db_id=f"s{i}", session_id="t1")
        for i in range(5)
    ])

    payload = hm.build_context_payload(
        delivery="seed", max_tokens=100_000,
        seed_size=SeedSize(tokens=1_000), seed_anchor=50_000.0,
    )

    assert len(payload.summary_messages) == 2


def test_a_seed_ignores_the_last_turns_compaction_window():
    # The window a chat turn leaves on its manager is that turn's, not the seed's.
    hm = _warm({"history_tokens": 12_000}, _turns(30, start=1_000.0))

    seeded = context_rows(hm, max_tokens=100_000, delivery="seed")

    assert len(_raw(seeded)) == 60
    assert hm.last_assembly["compact_threshold"] is None
    assert hm.compaction == CompactionWindow(threshold=300, target=100)  # turn end still reads it
