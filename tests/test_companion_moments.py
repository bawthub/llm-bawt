"""TASK-2725 step 4: companion moments (table, extraction prompt, job hook)."""

import inspect
import json
from datetime import UTC, date, datetime
from types import SimpleNamespace

from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from llm_bawt.clients.usage_hook import finish_reason, report_usage
from llm_bawt.memory import companion_moments as cm
from tests.message_schema_fixture import create_companion_tables
from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.prompts.template_text import render_template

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
    assert set(definition.required_vars) == {"today", "known", "conversation"}
    body = render_template(definition.default_body(), {"today": "2026-12-02", "conversation": "user: hi",
                                                        "known": "- a held moment"})
    assert '{"moments": [{"what"' in body and '"profile": [{"category"' in body
    assert "Already remembered:\n- a held moment" in body
    assert "Today is 2026-12-02" in body and body.endswith("user: hi")


def test_moments_never_touch_the_profile():
    source = inspect.getsource(cm)
    assert "entity_profile" not in source and "profile_manager" not in source


def _engine():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with engine.connect() as conn:
        create_companion_tables(conn)
        conn.execute(text("CREATE TABLE sessions (id TEXT, user_id TEXT)"))
        conn.commit()
    return engine


NOW = datetime(2026, 12, 2, 18, tzinfo=UTC)


def _messages(engine, *rows):
    """rows: (id, role, content, seconds before NOW[, author_entity_type[, recalled]])."""
    with engine.connect() as conn:
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS msgs (bot_id TEXT, id TEXT, role TEXT, content TEXT, "
            "timestamp REAL, recalled_history BOOLEAN, author_entity_type TEXT, author_entity_id TEXT, "
            "session_id TEXT)"))
        for mid, role, content, ago, *rest in rows:
            author = rest[0] if rest else None
            recalled = rest[1] if len(rest) > 1 else False
            conn.execute(text("INSERT INTO msgs VALUES (:b, :id, :r, :c, :t, :rc, :a, :ai, NULL)"), {
                "b": "dash", "id": mid, "r": role, "c": content, "t": NOW.timestamp() - ago,
                "rc": recalled, "a": author, "ai": "sam" if author == "user" else author})
        conn.commit()


def test_extract_reads_new_turns_once_and_skips_repeats():
    """TASK-2935: moments come from the turns since the last pass, not from summaries."""
    engine, asked = _engine(), []

    def ask(transcript, told_on, known):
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
    lower_bound = NOW.timestamp() - cm.FIRST_PASS_LOOKBACK.total_seconds()
    for reply in (None, "", "sorry, no", '{"error": "output unavailable"}',
                  '{"moments": "none"}', '{"moments": [], "profile": null}'):
        stats = cm.extract_new_turns(engine, "msgs", "dash", lambda t, d, k: reply, now=NOW)
        assert stats["failed"] == 1 and stats["windows"] == 0
        with engine.connect() as conn:
            # The first pass's lower bound is kept, so the window still reads as unread.
            assert cm.get_cursor(conn, "dash") == lower_bound
    assert cm.answered('{"moments": []}') and cm.answered('{"moments": [], "profile": []}')

    monkeypatch.setattr(cm, "MAX_TRANSCRIPT_CHARS", 40)
    seen = []
    stats = cm.extract_new_turns(engine, "msgs", "dash",
                                 lambda t, d, k: seen.append(t) or '{"moments": []}', now=NOW)
    assert stats["windows"] == 2 and len(seen) == 2 and stats["moments"] == 0
    with engine.connect() as conn:
        assert cm.get_cursor(conn, "dash") == NOW.timestamp() - 500


class _Client:
    """Replies in order, reporting each finish reason the way real clients do."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        reply, reason = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        report_usage(self, SimpleNamespace(choices=[SimpleNamespace(finish_reason=reason)]))
        return reply


def test_an_unusable_reply_is_asked_again_once_and_logged_without_its_text(monkeypatch, caplog):
    """TASK-4051: a reply cut off mid-JSON stopped the whole pass until the next run."""
    monkeypatch.setattr("llm_bawt.prompts.registry.PromptResolver.render", lambda self, **kw: "prompt")
    monkeypatch.setattr("llm_bawt.prompts.text.prompt_text", lambda *a, **kw: "system")
    cut, good = '{"moments": [{"what": "private wor', '{"moments": []}'

    def ask(*replies):
        caplog.clear()
        client = _Client(*replies)
        return cm.ask_model(client, None, "dash", "user: hi", date(2026, 12, 2)), client

    raw, client = ask((cut, "length"), (good, "stop"))
    assert raw == good and len(client.calls) == 2
    assert f"finish_reason=length, {len(cut)} chars" in caplog.text and "private" not in caplog.text

    raw, client = ask(("", "stop"), ("", None))
    assert not cm.answered(raw) and len(client.calls) == 2
    assert "finish_reason=stop, 0 chars" in caplog.text and "finish_reason=unknown, 0 chars" in caplog.text

    raw, client = ask((good, "stop"))
    assert raw == good and len(client.calls) == 1 and not caplog.records
    # A failed call (provider down) is not asked again in this run.
    raw, client = ask((RuntimeError("down"), None))
    assert raw is None and len(client.calls) == 1


def test_finish_reason_reads_each_provider_shape():
    assert finish_reason(SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")])) == "length"
    assert finish_reason(SimpleNamespace(stop_reason="max_tokens")) == "max_tokens"
    assert finish_reason(SimpleNamespace(
        status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens"))) == "max_output_tokens"
    assert finish_reason(SimpleNamespace(status="completed", incomplete_details=None)) == "completed"
    assert finish_reason({"usage": {}}) is None


def test_parse_profile_keeps_confident_lasting_facts():
    raw = json.dumps({"moments": [], "profile": [
        {"category": "fact", "key": "pet_cactus", "value": "Has a cactus named  Spike", "confidence": 0.9},
        {"category": "fact", "key": "pet_cactus", "value": "has a cactus named spike", "confidence": 0.8},
        {"category": "preference", "key": "Bad Key!", "value": "x", "confidence": 0.9},
        {"category": "personality", "key": "mood", "value": "tired", "confidence": 0.9},
        {"category": "interest", "key": "pottery", "value": "Learning pottery", "confidence": 0.4},
    ]})
    assert cm.parse_profile(raw) == [cm.ProfileFact("fact", "pet_cactus", "Has a cactus named Spike", 0.9)]
    assert cm.parse_profile('{"moments": []}') == [] and cm.parse_profile(None) == []


def test_extract_sends_profile_facts_for_the_one_user_and_shows_known_moments():
    """TASK-2935: the same reply's lasting user facts go to profile curation."""
    engine, added, knowns = _engine(), [], []
    fact = {"category": "fact", "key": "pet_cactus", "value": "Has a cactus named Spike",
            "confidence": 0.9}

    def ask(transcript, told_on, known):
        knowns.append(known)
        return json.dumps({"moments": [LOSS], "profile": [fact]})

    def add_profile(user_id, facts, source_id):
        added.append((user_id, [f.key for f in facts], source_id))
        return len(facts)

    _messages(engine, ("m1", "user", "my dad died; Spike the cactus helps", 600, "user"),
              ("m2", "assistant", "I'm so sorry.", 500, "bot"))
    stats = cm.extract_new_turns(engine, "msgs", "dash", ask, now=NOW, add_profile=add_profile)
    assert stats["profile"] == 1 and stats["moments"] == 1
    assert added == [("sam", ["pet_cactus"], "m2")] and knowns == ["(none yet)"]

    # The next window is shown what's already held; a failing profile write
    # never holds the cursor back.
    _messages(engine, ("m3", "user", "more", 60, "user"))
    stats = cm.extract_new_turns(engine, "msgs", "dash", ask, now=NOW,
                                 add_profile=lambda *a: 1 / 0)
    assert knowns[-1] == f"- {LOSS['what']}" and stats["profile"] == 0
    with engine.connect() as conn:
        assert cm.get_cursor(conn, "dash") == NOW.timestamp() - 60


def test_each_person_keeps_their_own_moments():
    """TASK-3999: what one person told the bot is never another person's memory."""
    engine, asked, added = _engine(), [], []
    _messages(engine)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO sessions VALUES ('sa','Sam'),('sb','kim'),('sc',NULL)"))
        for n, (mid, role, content, author, session) in enumerate([
                ("a1", "user", "my dad died", "sam", "sa"),
                ("b1", "user", "hi there", None, "sb"),
                ("a2", "assistant", "I'm so sorry.", None, "sa"),
                ("b2", "assistant", "hello Kim", None, "sb"),
                ("c1", "user", "nobody known said this", None, "sc")]):
            conn.execute(text("INSERT INTO msgs VALUES ('dash', :i, :r, :c, :t, 0, :a, :ai, :s)"), {
                "i": mid, "r": role, "c": content, "t": NOW.timestamp() - 600 + n,
                "a": "user" if author else None, "ai": author, "s": session})

    def ask(transcript, told_on, known):
        asked.append((transcript, known))
        return json.dumps({"moments": [LOSS], "profile": [
            {"category": "fact", "key": "k", "value": "v", "confidence": 0.9}]})

    stats = cm.extract_new_turns(engine, "msgs", "dash", ask, now=NOW,
                                 add_profile=lambda user, facts, src: added.append(user) or 1)
    assert [t for t, _ in asked] == ["user: my dad died", "user: hi there",
                                     "assistant: I'm so sorry.", "assistant: hello Kim"]
    # Kim's window isn't told what Sam said; Sam's second one is.
    assert [known for _, known in asked] == ["(none yet)", "(none yet)"] + [f"- {LOSS['what']}"] * 2
    assert added == ["sam", "kim", "sam", "kim"] and stats["moments"] == 2
    with engine.connect() as conn:
        assert sorted(row["user_id"] for row in cm.load(conn, "dash")) == ["kim", "sam"]
        # The turn nobody is known for is passed over, not retried forever.
        assert cm.get_cursor(conn, "dash") == NOW.timestamp() - 596


def test_lagging_bots_flags_companion_turns_left_unread():
    """TASK-2935: the health check that rings when extraction stops.

    Message rows hold a hyphenated bot under its storage id (TASK-3805).
    """
    engine = _engine()
    with engine.connect() as conn:
        conn.execute(text("CREATE TABLE runtime_settings (scope_type TEXT, scope_id TEXT, key TEXT, value_json TEXT)"))
        conn.execute(text("INSERT INTO runtime_settings VALUES ('bot','my-dash','companion_memory','true'),"
                          "('bot','nova','companion_memory','false')"))
        conn.execute(text(
            "CREATE TABLE messages (bot_id TEXT, id TEXT, role TEXT, content TEXT, "
            "timestamp REAL, recalled_history BOOLEAN, author_entity_type TEXT)"))
        rows = [("mydash", "d1", "user", 4 * 3600, "user"), ("mydash", "d2", "user", 3600, "user"),
                ("mydash", "p1", "user", 5 * 3600, "bot"), ("nova", "n1", "user", 5 * 3600, "user")]
        for bot, mid, role, ago, author in rows:
            conn.execute(text("INSERT INTO messages VALUES (:b,:id,:r,'x',:t,0,:a)"),
                         {"b": bot, "id": mid, "r": role, "t": NOW.timestamp() - ago, "a": author})
        conn.commit()
        # A user turn unread for 4 hours: flagged. Bot-sent probes and non-companion bots never are.
        lagging = cm.lagging_bots(conn, now=NOW)
        assert [row["bot_id"] for row in lagging] == ["my-dash"]
        assert lagging[0]["oldest_unread"] == datetime.fromtimestamp(NOW.timestamp() - 4 * 3600, tz=UTC).isoformat(
            timespec="seconds")
        # Read through the 4-hour turn: the 1-hour one is still inside the grace window.
        cm._set_cursor(conn, "my-dash", NOW.timestamp() - 4 * 3600)
        assert cm.lagging_bots(conn, now=NOW) == []


def test_has_unread_wakes_the_job_for_a_kept_window():
    """TASK-2935: a window kept after a failed call is retried without a new message."""
    engine = _engine()
    with engine.connect() as conn:
        conn.execute(text(
            "CREATE TABLE messages (bot_id TEXT, id TEXT, role TEXT, content TEXT, "
            "timestamp REAL, recalled_history BOOLEAN, author_entity_type TEXT, author_entity_id TEXT, "
            "session_id TEXT)"))
        conn.execute(text("INSERT INTO messages VALUES ('mydash','d1','user','x',:t,0,'user','sam',NULL),"
                          "('mydash','p1','user','x',:p,0,'bot','vex',NULL)"),
                     {"t": NOW.timestamp() - 3600, "p": NOW.timestamp() - 60})
        conn.commit()
        # Never read yet (TASK-4051): turns inside the first pass's lookback are waiting, older ones aren't.
        assert cm.has_unread(conn, "my-dash", now=NOW) is True
        assert cm.has_unread(conn, "my-dash", now=NOW + cm.FIRST_PASS_LOOKBACK) is False
    # A failed first pass still leaves its turns unread, so the job retries it.
    stats = cm.extract_new_turns(engine, "messages", "my-dash", lambda t, d, k: None, now=NOW)
    assert stats["failed"] == 1
    with engine.connect() as conn:
        assert cm.has_unread(conn, "my-dash", now=NOW) is True
        cm._set_cursor(conn, "my-dash", NOW.timestamp() - 2 * 3600)
        assert cm.has_unread(conn, "my-dash", now=NOW) is True
        # Read through the user turn: a bot-sent probe after it is not unread.
        cm._set_cursor(conn, "my-dash", NOW.timestamp() - 3600)
        assert cm.has_unread(conn, "my-dash", now=NOW) is False
