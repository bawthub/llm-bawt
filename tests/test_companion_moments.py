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


def test_extract_stores_per_bot_and_skips_repeats(monkeypatch):
    engine, asked = _engine(), []
    monkeypatch.setattr(cm, "_transcript", lambda conn, table, ids: "user: my dad died in March")

    def ask(transcript, told_on):
        asked.append((transcript, told_on))
        return json.dumps({"moments": [LOSS]})

    end = datetime(2026, 12, 2, 18, tzinfo=UTC).timestamp()
    results = [{"created": True, "summary_id": "sum1", "message_ids": ["m1", "m2"], "session_end": end},
               {"created": False, "summary_id": "old", "message_ids": ["m0"], "session_end": end}]
    stats = cm.extract_from_summaries(engine, "msgs", "dash", results, ask)
    assert stats == {"summaries": 1, "moments": 1}
    assert asked == [("user: my dad died in March", date(2026, 12, 2))]
    # Same summary again, or the same moment retold from another summary: no duplicate.
    cm.extract_from_summaries(engine, "msgs", "dash", results, ask)
    cm.extract_from_summaries(engine, "msgs", "dash", [{**results[0], "summary_id": "sum2"}], ask)
    with engine.connect() as conn:
        rows = cm.load(conn, "dash")
        assert len(rows) == 1 and rows[0]["kind"] == "loss" and rows[0]["status"] == "active"
        assert json.loads(rows[0]["source_message_ids"]) == ["m1", "m2"]
        assert cm.load(conn, "other") == []
        assert conn.execute(text("SELECT count(*) FROM companion_moments")).scalar() == 1
