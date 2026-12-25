"""TASK-2725 step 3: companion memory faded layer (weekly and monthly digests)."""

from datetime import UTC, date, datetime
from types import SimpleNamespace

from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_manifest import PROMPT_MANIFEST
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.memory import companion_digests as cd
from tests.message_schema_fixture import create_companion_tables
from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.prompts.synced_defaults import shipped_body


def _ts(y, m, d):
    return datetime(y, m, d, 12, tzinfo=UTC).timestamp()


def _summaries():
    # Two in the week of Mon 5 Oct 2026, one in the week of 12 Oct, three recent.
    days = [(2026, 10, 5), (2026, 10, 7), (2026, 10, 13), (2026, 11, 30), (2026, 12, 1), (2026, 12, 2)]
    return [cd.SourceSummary(f"s{i}", _ts(*d), f"summary {i}", "sam") for i, d in enumerate(days)]


def test_weeks_cover_only_summaries_outside_the_window():
    builds, deletes = cd.plan_weeks(_summaries(), keep_recent=3, existing=[])
    assert [(b.period_start, b.sources) for b in builds] == [
        (date(2026, 10, 5), ("summary 0", "summary 1")),
        (date(2026, 10, 12), ("summary 2",)),
    ]
    assert deletes == []


def test_unchanged_weeks_are_not_rebuilt_and_orphans_deleted():
    builds, _ = cd.plan_weeks(_summaries(), keep_recent=3, existing=[])
    existing = [cd.Digest(b.period, b.period_start, "x", b.source_hash) for b in builds]
    existing.append(cd.Digest(cd.WEEK, date(2026, 9, 28), "gone", "h"))
    again, deletes = cd.plan_weeks(_summaries(), keep_recent=3, existing=existing)
    assert again == [] and deletes == [(cd.WEEK, date(2026, 9, 28))]
    # One more summary leaves the window: only its week changes.
    changed, _ = cd.plan_weeks(_summaries(), keep_recent=2, existing=existing)
    assert [b.period_start for b in changed] == [date(2026, 11, 30)]


def test_month_folds_only_after_it_ended_long_enough_ago():
    weeks = [cd.Digest(cd.WEEK, date(2026, 10, 5), "a", "1"),
             cd.Digest(cd.WEEK, date(2026, 10, 12), "b", "2"),
             cd.Digest(cd.WEEK, date(2026, 11, 2), "c", "3")]
    builds, _ = cd.plan_months(weeks, weeks, today=date(2026, 11, 28))
    assert builds == []
    builds, _ = cd.plan_months(weeks, weeks, today=date(2026, 11, 29))
    assert [(b.period_start, b.sources) for b in builds] == [(date(2026, 10, 1), ("a", "b"))]


def test_render_replaces_folded_weeks_and_keeps_newest_under_budget():
    digests = [
        cd.Digest(cd.WEEK, date(2026, 10, 5), "old week", "1"),
        cd.Digest(cd.MONTH, date(2026, 10, 1), "October line", "m"),
        cd.Digest(cd.WEEK, date(2026, 11, 2), "busy at work", "2"),
        cd.Digest(cd.WEEK, date(2026, 11, 9), "dog was sick, worried", "3"),
    ]
    body = cd.render(digests)
    assert body.startswith("## The story so far")
    assert "old week" not in body
    lines = body.splitlines()[-3:]
    assert lines == ["- October 2026: October line", "- Week of 2 Nov 2026: busy at work",
                     "- Week of 9 Nov 2026: dog was sick, worried"]
    tight = cd.render(digests, budget_tokens=len(shipped_body("companion.story_heading")) // 4 + len(lines[-1]) // 4)
    assert "dog was sick" in tight and "October" not in tight
    assert cd.render([]) == ""


def _engine():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with engine.connect() as conn:
        create_companion_tables(conn)
        conn.execute(text("CREATE TABLE msgs (id TEXT, role TEXT, timestamp REAL, content TEXT, session_id TEXT)"))
        conn.execute(text("CREATE TABLE sessions (id TEXT, user_id TEXT)"))
        conn.execute(text("INSERT INTO sessions VALUES ('sa', 'Sam'), ('sb', 'kim')"))
        for s in _summaries():
            conn.execute(text("INSERT INTO msgs VALUES (:i, 'summary', :t, :c, 'sa')"),
                         {"i": s.id, "t": s.timestamp, "c": s.text})
        conn.execute(text("INSERT INTO msgs VALUES ('u1', 'user', 1, 'raw', 'sa')"))
        conn.commit()
    return engine


def test_roll_up_writes_weeks_then_months_and_is_idempotent():
    engine, calls = _engine(), []

    def write(build):
        calls.append((build.period, build.period_start))
        return f"{build.period} {build.period_start}"

    stats = cd.roll_up(engine, "msgs", "dash", keep_recent=3, write=write, today=date(2026, 12, 2))
    assert stats == {"weeks_written": 2, "months_written": 1, "deleted": 0, "failed": 0}
    assert calls == [(cd.WEEK, date(2026, 10, 5)), (cd.WEEK, date(2026, 10, 12)),
                     (cd.MONTH, date(2026, 10, 1))]
    calls.clear()
    stats = cd.roll_up(engine, "msgs", "dash", keep_recent=3, write=write, today=date(2026, 12, 2))
    assert calls == [] and stats["weeks_written"] == stats["months_written"] == 0
    # Another bot's digests are separate.
    with engine.connect() as conn:
        assert cd.load(conn, "other", "sam") == []


def test_people_never_share_a_digest():
    """TASK-3999: two people's conversations in one week give two digests."""
    engine, sources = _engine(), []
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO msgs VALUES ('k1', 'summary', :t, 'kim talked', 'sb')"),
                     {"t": _ts(2026, 10, 6)})
    cd.roll_up(engine, "msgs", "dash", keep_recent=0, today=date(2026, 10, 20),
               write=lambda b: sources.append(b.sources) or " / ".join(b.sources))
    assert ("kim talked",) in sources and ("summary 0", "summary 1") in sources
    with engine.connect() as conn:
        assert [d.content for d in cd.load(conn, "dash", "Kim")] == ["kim talked"]
        assert not any("kim" in d.content for d in cd.load(conn, "dash", "sam"))


def test_failed_write_keeps_going_and_retries_later():
    engine = _engine()
    stats = cd.roll_up(engine, "msgs", "dash", keep_recent=3, write=lambda b: None,
                       today=date(2026, 12, 2))
    assert stats["failed"] == 2 and stats["weeks_written"] == 0


def test_first_roll_up_is_due_only_until_a_digest_exists():
    """TASK-4051: turning companion memory on makes digests without a new message."""
    engine = _engine()
    with engine.connect() as conn:
        assert cd.first_roll_up_due(conn, "msgs", "dash", keep_recent=3) is True
        # Every summary still fits the prompt window: nothing to roll up.
        assert cd.first_roll_up_due(conn, "msgs", "dash", keep_recent=50) is False
    cd.roll_up(engine, "msgs", "dash", keep_recent=3, write=lambda b: "x", today=date(2026, 12, 2))
    with engine.connect() as conn:
        assert cd.first_roll_up_due(conn, "msgs", "dash", keep_recent=3) is False


def test_prompts_registered_with_their_variables():
    weekly = DEFAULT_PROMPT_DEFINITIONS["companion.digest.weekly"]
    monthly = DEFAULT_PROMPT_DEFINITIONS["companion.digest.monthly"]
    assert set(weekly.required_vars) == {"week", "summaries"}
    assert "{summaries}" in weekly.default_body() and "{week}" in weekly.default_body()
    assert "{weeks}" in monthly.default_body() and "{month}" in monthly.default_body()


class _Bot(PromptSectionsMixin):
    def __init__(self, companion):
        self.bot = SimpleNamespace(requires_memory=True)
        self.bot_id = "dash"
        self.user_id = "sam"
        self.config = SimpleNamespace()
        self._db_available = True
        self._settings = {"companion_memory": companion}

    def _resolve_setting(self, key, default=None):
        return self._settings.get(key, default)


def test_section_only_for_companions(monkeypatch):
    spec = next(s for s in PROMPT_MANIFEST if s.name == "companion_digests")
    assert spec.applies_to == ("chat",)
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _c: "engine")
    monkeypatch.setattr(cd, "load_section", lambda engine, bot, user: f"STORY {engine} {bot} {user}")
    for companion, expected in ((True, "STORY engine dash sam"), (False, None)):
        builder = PromptBuilder()
        _Bot(companion)._sec_companion_digests(builder, "hi")
        section = dict(builder._sections).get("companion_digests")
        assert (section.content if section else None) == expected
