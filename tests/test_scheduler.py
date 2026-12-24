"""Tests for the background job scheduler."""

from datetime import datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from llm_bawt.service.scheduler import (
    JobScheduler,
    ScheduledJob,
    JobRun,
    JobType,
    JobStatus,
)
from tests.message_schema_fixture import create_companion_tables


class TestScheduledJobModel:
    """Tests for ScheduledJob SQLModel."""
    
    def test_scheduled_job_creation_defaults(self):
        job = ScheduledJob(
            job_type=JobType.PROFILE_MAINTENANCE,
            bot_id="test",
        )
        assert job.enabled is True
        assert job.interval_minutes == 60
        assert job.job_type == JobType.PROFILE_MAINTENANCE
        assert job.bot_id == "test"
        assert job.last_run_at is None
        assert job.next_run_at is None
    
    def test_scheduled_job_custom_interval(self):
        job = ScheduledJob(
            job_type=JobType.MEDIA_GC,
            bot_id="nova",
            interval_minutes=120,
        )
        assert job.interval_minutes == 120
        assert job.job_type == JobType.MEDIA_GC
    
    def test_scheduled_job_can_be_disabled(self):
        job = ScheduledJob(
            job_type=JobType.PROFILE_MAINTENANCE,
            bot_id="test",
            enabled=False,
        )
        assert job.enabled is False


class TestJobRunModel:
    """Tests for JobRun SQLModel."""
    
    def test_job_run_creation_defaults(self):
        run = JobRun(
            job_id="test-job-id",
            bot_id="nova",
        )
        assert run.status == JobStatus.PENDING
        assert run.job_id == "test-job-id"
        assert run.bot_id == "nova"
        assert run.finished_at is None
        assert run.duration_ms is None
        assert run.result_json is None
        assert run.error_message is None
    
    def test_job_run_status_values(self):
        """Verify all status values work."""
        for status in [JobStatus.PENDING, JobStatus.RUNNING, JobStatus.SUCCESS, JobStatus.FAILED, JobStatus.SKIPPED]:
            run = JobRun(job_id="test", bot_id="test", status=status)
            assert run.status == status


class TestJobTypes:
    """Tests for JobType enum."""
    
    def test_job_types_available(self):
        assert JobType.PROFILE_MAINTENANCE.value == "profile_maintenance"
        assert JobType.HISTORY_SUMMARIZATION.value == "history_summarization"


class TestTaskFactories:
    """Tests for task factory functions."""
    
    def test_create_profile_maintenance_task(self):
        from llm_bawt.service.tasks import create_profile_maintenance_task, TaskType
        
        task = create_profile_maintenance_task(
            entity_id="user",
            entity_type="user",
            bot_id="nova",
        )
        assert task.task_type == TaskType.PROFILE_MAINTENANCE
        assert task.payload["entity_id"] == "user"
        assert task.payload["entity_type"] == "user"
        assert task.bot_id == "nova"
        assert task.user_id == "user"  # entity_id becomes user_id
    
    def test_create_history_summarization_task(self):
        from llm_bawt.service.tasks import create_history_summarization_task, TaskType

        task = create_history_summarization_task(
            bot_id="nova",
            user_id="system",
            use_heuristic_fallback=False,
            max_tokens_per_chunk=2048,
            model="grok-4-fast",
        )
        assert task.task_type == TaskType.HISTORY_SUMMARIZATION
        assert task.bot_id == "nova"
        assert task.user_id == "system"
        assert task.payload["use_heuristic_fallback"] is False
        assert task.payload["max_tokens_per_chunk"] == 2048
        assert task.payload["model"] == "grok-4-fast"


class TestJobActivityGates:
    """Tests for scheduler activity-gating logic."""

    def test_history_job_skips_when_no_new_messages(self):
        scheduler = JobScheduler(engine=None, task_processor=None)
        scheduler._has_pending_history_summaries = lambda _bot_id, _config: (False, 0)  # type: ignore[method-assign]
        job = ScheduledJob(
            job_type=JobType.HISTORY_SUMMARIZATION,
            bot_id="nova",
            last_run_at=datetime.utcnow(),
        )

        scheduler._max_timestamp_message_activity = lambda _bot_id: None  # type: ignore[method-assign]
        should_run, reason = scheduler._has_new_activity_for_job(job)

        assert should_run is False
        assert reason == "No conversation messages found"

    def test_history_job_runs_when_messages_are_newer_than_last_run(self):
        scheduler = JobScheduler(engine=None, task_processor=None)
        scheduler._has_pending_history_summaries = lambda _bot_id, _config: (False, 0)  # type: ignore[method-assign]
        last_run = datetime.utcnow()
        job = ScheduledJob(
            job_type=JobType.HISTORY_SUMMARIZATION,
            bot_id="nova",
            last_run_at=last_run,
        )

        scheduler._max_timestamp_message_activity = lambda _bot_id: last_run.timestamp() + 1  # type: ignore[method-assign]
        should_run, reason = scheduler._has_new_activity_for_job(job)

        assert should_run is True
        assert reason == "New conversation activity detected"

    def test_history_job_runs_when_companion_moments_lag(self):
        """TASK-2935: a kept companion window reruns the job without new messages."""
        scheduler = JobScheduler(engine=None, task_processor=None)
        scheduler._has_pending_history_summaries = lambda _bot_id, _config: (False, 0)  # type: ignore[method-assign]
        last_run = datetime.utcnow()
        job = ScheduledJob(
            job_type=JobType.HISTORY_SUMMARIZATION,
            bot_id="dash",
            last_run_at=last_run,
        )

        scheduler._max_timestamp_message_activity = lambda _bot_id: last_run.timestamp() - 60  # type: ignore[method-assign]
        scheduler._companion_work_waiting = lambda _bot_id: "Companion moments have unread turns"  # type: ignore[method-assign]
        assert scheduler._has_new_activity_for_job(job) == (True, "Companion moments have unread turns")

        scheduler._companion_work_waiting = lambda _bot_id: None  # type: ignore[method-assign]
        assert scheduler._has_new_activity_for_job(job) == (
            False, "No new conversation activity since last run")

    @pytest.mark.parametrize("switch, days_ago, summaries, reason", [
        (True, 1, 0, "Companion moments have unread turns"),
        (False, 1, 9, None),
        (True, 8, 0, None),
        (True, 8, 9, "Companion digests have not been written yet"),
    ])
    def test_companion_first_pass_needs_the_switch_and_something_to_read(
        self, monkeypatch, switch, days_ago, summaries, reason,
    ):
        """TASK-4051: turning companion memory on needs no new message to take effect."""
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        now = datetime.now().timestamp()
        with engine.begin() as conn:
            create_companion_tables(conn)
            conn.execute(text("CREATE TABLE sessions (id TEXT, user_id TEXT)"))
            conn.execute(text("INSERT INTO sessions VALUES ('s', 'sam')"))
            conn.execute(text(
                "CREATE TABLE messages (bot_id TEXT, id TEXT, role TEXT, content TEXT, timestamp REAL, "
                "recalled_history BOOLEAN, author_entity_type TEXT, session_id TEXT)"))
            conn.execute(text("CREATE VIEW messages_p_fixturebot AS SELECT * FROM messages"))
            rows = [("u", "user", days_ago)] + [(f"s{i}", "summary", 30 + i) for i in range(summaries)]
            for mid, role, ago in rows:
                conn.execute(text("INSERT INTO messages VALUES ('fixturebot', :i, :r, 'x', :t, 0, 'user', 's')"),
                             {"i": mid, "r": role, "t": now - ago * 86400})
        monkeypatch.setattr(
            "llm_bawt.service.scheduler.RuntimeSettingsResolver",
            lambda **_kw: SimpleNamespace(
                resolve=lambda key, default=None: switch if key == "companion_memory" else default))
        scheduler = JobScheduler(engine=engine, task_processor=SimpleNamespace(config=None))
        assert scheduler._companion_work_waiting("fixture-bot") == reason

    def test_history_job_runs_for_an_idle_bot_with_a_replaceable_summary(self):
        """F055: once a model works again, no new message is needed to use it."""
        scheduler = JobScheduler(engine=None, task_processor=None)
        scheduler._has_pending_history_summaries = lambda _bot_id, _config: (False, 0)  # type: ignore[method-assign]
        last_run = datetime.utcnow()
        job = ScheduledJob(job_type=JobType.HISTORY_SUMMARIZATION, bot_id="nova", last_run_at=last_run)
        scheduler._max_timestamp_message_activity = lambda _bot_id: last_run.timestamp() - 60  # type: ignore[method-assign]
        scheduler._heuristic_summaries_waiting = lambda _bot_id, _config: True  # type: ignore[method-assign]
        assert scheduler._has_new_activity_for_job(job) == (
            True, "Stored heuristic summaries can be replaced")

    def test_pending_probe_uses_trigger_budget_not_model_window(self, monkeypatch):
        """Regression: the pending-summary probe must size its eligibility budget
        from the summarization TRIGGER (default 12000), mirroring
        _process_history_summarization — NOT the model context window.

        Deriving the budget from the model window made this probe ~10x more
        lenient than execution, so any bot whose unsummarized backlog sat between
        the trigger and the window reported "0 pending" and was skipped every
        cycle (backlog starvation). Also pins the per-bot model resolution to the
        real bot_id rather than the previously hardcoded "nova".
        """
        import llm_bawt.bots as bots_mod
        import llm_bawt.memory.summarization as summ_mod

        captured: dict = {}

        class _Config:
            MAINTENANCE_MODEL = "grok-4-fast"
            EXTRACTION_MODEL = ""
            POSTGRES_PASSWORD = ""  # no DB creds -> resolve_job_model uses registry defaults

            def get_model_context_window(self, _alias=None):
                return 128000  # model window — must NOT be used as the budget

            def get_model_max_tokens(self, _alias=None):
                return 4096

            def resolve_summarization_job(self):
                # TASK-610: trigger + model now come from the ONE global Tier-1
                # job dict (was SUMMARIZATION_TRIGGER_TOKENS / summarization_model).
                return {
                    "session_gap_seconds": 3600,
                    "min_messages_per_session": 2,
                    "protected_recent_turns": 3,
                    "trigger_tokens": 12000,
                    "model": None,
                }

        class _TaskProc:
            config = _Config()

        class _Bot:
            pass

        class _BotManager:
            def __init__(self, _config):
                pass

            def get_bot(self, _bot_id):
                return _Bot()

            def get_default_bot(self):
                return _Bot()

        class _Resolver:
            def __init__(self, **_kwargs):
                pass

            def resolve(self, _key, fallback):
                return fallback  # summarization_trigger_tokens -> 12000

        class _Summarizer:
            def __init__(self, _config, bot_id=None, max_context_tokens=0, **_kwargs):
                captured["max_context_tokens"] = max_context_tokens
                captured["bot_id"] = bot_id

            def preview_summarizable_sessions(self):
                return ["session-a", "session-b"]

        monkeypatch.setattr(bots_mod, "BotManager", _BotManager)
        monkeypatch.setattr(summ_mod, "HistorySummarizer", _Summarizer)
        monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsResolver", _Resolver)

        scheduler = JobScheduler(engine=None, task_processor=_TaskProc())
        has_pending, count = scheduler._has_pending_history_summaries("loopy", {})

        # Budget is the trigger (12000), NOT the model window (128000 - 4096).
        assert captured["max_context_tokens"] == 12000
        # Model resolution uses the real bot, not the hardcoded "nova".
        assert captured["bot_id"] == "loopy"
        assert has_pending is True
        assert count == 2

    def test_profile_maintenance_skips_without_profile_changes(self):
        scheduler = JobScheduler(engine=None, task_processor=None)
        last_run = datetime.utcnow()
        job = ScheduledJob(
            job_type=JobType.PROFILE_MAINTENANCE,
            bot_id="*",
            last_run_at=last_run,
            config_json='{"entity_id":"sam","entity_type":"user"}',
        )

        scheduler._profile_needs_rebuild = lambda _entity_id, _entity_type: (False, "No profile attribute changes since last summary build")  # type: ignore[method-assign]
        should_run, reason = scheduler._has_new_activity_for_job(job)

        assert should_run is False
        assert reason == "No profile attribute changes since last summary build"
