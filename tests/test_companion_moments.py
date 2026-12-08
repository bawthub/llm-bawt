"""TASK-2725 step 4: companion moments (table, extraction prompt, job hook)."""

import inspect
import json
from datetime import UTC, date, datetime

from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from llm_bawt.memory import companion_moments as cm
from llm_bawt.prompt_definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.prompt_template_text import render_template

LOSS = {"what": "They told me their dad died in March after a long illness.", "kind": "loss",
        "when_happened": "2026-03-14", "significance": 9, "valence": -0.9, "arousal": 0.6,
        "sensitivity": "tender", "follow_up_after": None}


def test_parse_keeps_valid_significant_moments_and_clamps():
    raw = "```json\n" + json.dumps({"moments": [
        LOSS,
        {"what": "Fixed a printer.", "kind": "joy", "significance": 2},
        {"what": "x", "kind": "made_up", "significance": 9},
        {"what": "Interview at a startup on Friday.", "kind": "open_thread", "significance": 6,
         "valence": 5, "arousal": -1, "sensitivity": "weird", "when_happened": "Friday",
         "follow_up_after": "2026-12-05"},
    ]}) + "\n```"
    moments = cm.parse_moments(raw)
    assert [m.kind for m in moments] == ["loss", "open_thread"]
    loss, thread = moments
    assert loss.when_happened == date(2026, 3, 14) and loss.sensitivity == "tender"
    assert thread.valence == 1.0 and thread.arousal == 0.0 and thread.sensitivity == "normal"
    assert thread.when_happened is None and thread.follow_up_after == date(2026, 12, 5)
    assert cm.parse_moments("no json") == [] and cm.parse_moments('{"moments": "x"}') == []


def test_prompt_registered_and_renders_literal_json_shape():
    definition = DEFAULT_PROMPT_DEFINITIONS["companion.moments.extract"]
    assert set(definition.required_vars) == {"today", "conversation"}
    body = render_template(definition.default_body(), {"today": "2026-12-02", "conversation": "user: hi"})
    assert '{"moments": [{"what"' in body
    assert "Today is 2026-12-02" in body and body.endswith("user: hi")


def test_moments_never_touch_the_profile():
    source = inspect.getsource(cm)
    assert "entity_profile" not in source and "profile_manager" not in source


def _engine():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with engine.connect() as conn:
        cm.ensure_schema(conn)
        conn.commit()
    return engine


NOW = datetime(2026, 12, 2, 18, tzinfo=UTC)


def _messages(engine, *rows):
    """rows: (id, role, content, seconds before NOW[, author_entity_type[, recalled]])."""
    with engine.connect() as conn:
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS msgs (bot_id TEXT, id TEXT, role TEXT, content TEXT, "
            "timestamp REAL, recalled_history BOOLEAN, author_entity_type TEXT)"))
        for mid, role, content, ago, *rest in rows:
            author = rest[0] if rest else None
            recalled = rest[1] if len(rest) > 1 else False
            conn.execute(text("INSERT INTO msgs VALUES (:b, :id, :r, :c, :t, :rc, :a)"), {
                "b": "dash", "id": mid, "r": role, "c": content, "t": NOW.timestamp() - ago,
                "rc": recalled, "a": author})
        conn.commit()


def test_extract_reads_new_turns_once_and_skips_repeats():
    """TASK-2935: moments come from the turns since the last pass, not from summaries."""
    engine, asked = _engine(), []

    def ask(transcript, told_on):
        asked.append((transcript, told_on))
        return json.dumps({"moments": [LOSS]})

    _messages(engine,
              ("m0", "user", "old chat before the first-pass lookback", 8 * 86400),
              ("m1", "user", "my dad died in March", 3600, "user"),
              ("r1", "user", "a recalled line", 3500, "user", True),
              ("b1", "user", "a probe another bot sent", 3400, "bot"),
              ("m2", "assistant", "I'm so sorry.", 3300, "bot"))
    stats = cm.extract_new_turns(engine, "msgs", "dash", ask, now=NOW)
    assert stats["windows"] == 1 and stats["moments"] == 1 and stats["failed"] == 0
    assert asked == [("user: my dad died in March\nassistant: I'm so sorry.", date(2026, 12, 2))]

    # Nothing new: no model call. A later turn is read alone; a retold moment is not doubled.
    assert cm.extract_new_turns(engine, "msgs", "dash", ask, now=NOW)["windows"] == 0
    _messages(engine, ("m3", "user", "still thinking about dad", 60, "user"))
    cm.extract_new_turns(engine, "msgs", "dash", ask, now=NOW)
    assert asked[-1][0] == "user: still thinking about dad"
    with engine.connect() as conn:
        rows = cm.load(conn, "dash")
        assert len(rows) == 1 and rows[0]["kind"] == "loss" and rows[0]["status"] == "active"
        assert json.loads(rows[0]["source_message_ids"]) == ["m1", "m2"]
        assert cm.load(conn, "other") == []
        assert cm.get_cursor(conn, "dash") == NOW.timestamp() - 60


def test_extract_keeps_cursor_when_the_model_fails_and_splits_long_backlogs(monkeypatch):
    engine = _engine()
    _messages(engine, ("m1", "user", "x" * 30, 600, "user"), ("m2", "user", "y" * 30, 500, "user"))
    assert cm.extract_new_turns(engine, "msgs", "dash", lambda t, d: None, now=NOW)["failed"] == 1
    with engine.connect() as conn:
        assert cm.get_cursor(conn, "dash") is None

    monkeypatch.setattr(cm, "MAX_TRANSCRIPT_CHARS", 40)
    seen = []
    stats = cm.extract_new_turns(engine, "msgs", "dash",
                                 lambda t, d: seen.append(t) or '{"moments": []}', now=NOW)
    assert stats["windows"] == 2 and len(seen) == 2 and stats["moments"] == 0
    with engine.connect() as conn:
        assert cm.get_cursor(conn, "dash") == NOW.timestamp() - 500


def test_lagging_bots_flags_companion_turns_left_unread():
    """TASK-2935: the health check that rings when extraction stops."""
    engine = _engine()
    with engine.connect() as conn:
        conn.execute(text("CREATE TABLE runtime_settings (scope_type TEXT, scope_id TEXT, key TEXT, value_json TEXT)"))
        conn.execute(text("INSERT INTO runtime_settings VALUES ('bot','dash','companion_memory','true'),"
                          "('bot','nova','companion_memory','false')"))
        conn.execute(text(
            "CREATE TABLE messages (bot_id TEXT, id TEXT, role TEXT, content TEXT, "
            "timestamp REAL, recalled_history BOOLEAN, author_entity_type TEXT)"))
        rows = [("dash", "d1", "user", 4 * 3600, "user"), ("dash", "d2", "user", 3600, "user"),
                ("dash", "p1", "user", 5 * 3600, "bot"), ("nova", "n1", "user", 5 * 3600, "user")]
        for bot, mid, role, ago, author in rows:
            conn.execute(text("INSERT INTO messages VALUES (:b,:id,:r,'x',:t,0,:a)"),
                         {"b": bot, "id": mid, "r": role, "t": NOW.timestamp() - ago, "a": author})
        conn.commit()
        # A user turn unread for 4 hours: flagged. Bot-sent probes and non-companion bots never are.
        lagging = cm.lagging_bots(conn, now=NOW)
        assert [row["bot_id"] for row in lagging] == ["dash"]
        assert lagging[0]["oldest_unread"] == datetime.fromtimestamp(NOW.timestamp() - 4 * 3600, tz=UTC).isoformat(
            timespec="seconds")
        # Read through the 4-hour turn: the 1-hour one is still inside the grace window.
        cm._set_cursor(conn, "dash", NOW.timestamp() - 4 * 3600)
        assert cm.lagging_bots(conn, now=NOW) == []
