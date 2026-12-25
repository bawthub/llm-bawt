"""One setup for every summarizer, so the preview, the check and the job agree."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.memory.summarization import SummaryModelUnavailable
from llm_bawt.service import history_summarizer
from llm_bawt.service.history_summarizer import build_history_summarizer
from llm_bawt.service.routes import history_summaries
from llm_bawt.service.scheduler import JobScheduler, JobType, ScheduledJob
from tests.setting_doubles import settings_reader

JOB = {"model": "job-model", "trigger_tokens": 12000, "session_gap_seconds": 3600,
       "min_messages_per_session": 2, "protected_recent_turns": 3}


@pytest.fixture
def rig(monkeypatch):
    built = []

    class Summarizer:
        def __init__(self, config, **kwargs):
            self.kwargs = kwargs
            self.skip_session_ids = set()
            self.runs = []
            built.append(self)

        def preview_summarizable_sessions(self, user_id=None):
            return []

        def summarize_eligible_sessions(self, **kwargs):
            self.runs.append(kwargs)
            return {}

        rebuild_recent_sessions = summarize_eligible_sessions

    job = dict(JOB)
    windows = {"job-model": 1_000_000, "chat-default": 32_000, "named-model": 1_000_000}
    config = SimpleNamespace(
        POSTGRES_PASSWORD="",
        resolve_summarization_job=lambda: job,
        get_model_context_window=lambda alias: windows.get(alias, 32_000),
        resolve_context_budget=lambda alias: (0, 0, windows.get(alias, 32_000) - 4096),
    )
    service = SimpleNamespace(
        config=config, _default_bot="fixture", _default_model="chat-default", _llm_bawt_cache={},
        _get_background_client=Mock(side_effect=lambda *, model_override, **kw: (object(), model_override)),
    )
    monkeypatch.setattr("llm_bawt.memory.summarization.HistorySummarizer", Summarizer)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda *a: SimpleNamespace(
        get_bot=lambda bot: None, get_default_bot=lambda: None))
    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsResolver",
                        lambda **kw: SimpleNamespace(resolve=settings_reader()))
    monkeypatch.setattr("llm_bawt.memory.session_compaction.job_skipped_threads", lambda *a: {"live-thread"})
    monkeypatch.setattr(history_summaries, "get_service", lambda: service)
    return SimpleNamespace(service=service, built=built, job=job)


def selection(summarizer):
    return (summarizer.kwargs["max_context_tokens"], summarizer.kwargs["job_parameters"],
            summarizer.skip_session_ids)


@pytest.mark.parametrize("trigger,budget", [(12000, 12000), (0, 1_000_000 - 4096)])
def test_check_preview_job_and_manual_run_select_the_same_sessions(rig, trigger, budget):
    rig.job["trigger_tokens"] = trigger
    JobScheduler(None, rig.service)._has_pending_history_summaries("fixture", {})
    history_summaries.preview_summarizable_sessions(bot_id="fixture")
    build_history_summarizer(rig.service, "fixture")
    history_summaries.summarize_history(bot_id="fixture", use_heuristic=False, model=None)
    assert len(rig.built) == 4
    assert all(selection(s) == (budget, rig.job, {"live-thread"}) for s in rig.built)


@pytest.mark.parametrize("rows,trigger,model", [
    ({}, 12000, "job-model"),
    ({"*": {"trigger_tokens": 2000}}, 2000, "job-model"),
    ({"*": {"trigger_tokens": 2000}, "fixture": {"trigger_tokens": 500, "model": "named-model"}}, 500, "named-model"),
    ({"other": {"trigger_tokens": 2000}}, 12000, "job-model"),
])
def test_preview_and_manual_runs_use_the_settings_saved_on_the_job(rig, monkeypatch, rows, trigger, model):
    import json

    from sqlalchemy.pool import StaticPool
    from sqlmodel import Session, create_engine

    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    ScheduledJob.__table__.create(engine)
    with Session(engine) as session:
        for bot_id, saved in rows.items():
            session.add(ScheduledJob(job_type=JobType.HISTORY_SUMMARIZATION, bot_id=bot_id,
                                     config_json=json.dumps(saved)))
        session.commit()
    rig.service.config.POSTGRES_PASSWORD = "x"
    monkeypatch.setattr("llm_bawt.service.dependencies.get_profile_manager",
                        lambda config: SimpleNamespace(engine=engine))
    history_summaries.preview_summarizable_sessions(bot_id="fixture")
    history_summaries.summarize_history(bot_id="fixture", use_heuristic=False, model=None)
    history_summaries.rebuild_history_summaries(
        bot_id="fixture", sessions=5, use_heuristic=False, start_ts=None, end_ts=None,
        purge_existing=False, model=None)
    assert [s.kwargs["max_context_tokens"] for s in rig.built] == [trigger] * 3
    assert {c.kwargs["model_override"] for c in rig.service._get_background_client.call_args_list} == {model}


def test_a_dry_run_resolves_a_model_only_when_the_trigger_needs_it(rig):
    build_history_summarizer(rig.service, "fixture", writes=False)
    rig.service._get_background_client.assert_not_called()
    rig.job["trigger_tokens"] = 0
    build_history_summarizer(rig.service, "fixture", writes=False)
    rig.service._get_background_client.assert_called_once()


def test_a_caller_naming_the_thread_gets_no_trigger_or_exclusion(rig):
    setup = build_history_summarizer(rig.service, "fixture", selects_sessions=False)
    assert setup.settings is None
    assert setup.summarizer.skip_session_ids == set()
    assert setup.summarizer.kwargs["max_context_tokens"] == 0


@pytest.mark.parametrize("model", [None, "named-model"])
def test_manual_routes_keep_the_job_models_no_split_limit(rig, model):
    """0 means "needs no splitting", never "unset": the default model's limit must not replace it."""
    history_summaries.summarize_history(bot_id="fixture", use_heuristic=False, model=model)
    history_summaries.rebuild_history_summaries(
        bot_id="fixture", sessions=5, use_heuristic=False, start_ts=None, end_ts=None,
        purge_existing=False, model=model)
    assert [s.runs[0]["max_tokens_per_chunk"] for s in rig.built] == [0, 0]
    assert all("summarize_batch_fn" in s.kwargs for s in rig.built)
    assert [c.kwargs["allow_fallback"] for c in rig.service._get_background_client.call_args_list] == [not model] * 2


@pytest.mark.parametrize("client", [object(), None], ids=["model-fails", "model-unusable"])
def test_an_outage_leaves_messages_alone_unless_the_caller_takes_a_template(rig, monkeypatch, client):
    rig.service._get_background_client.side_effect = lambda **kw: (client, None)
    monkeypatch.setattr("llm_bawt.memory.summarization.summarize_session_with_client",
                        Mock(side_effect=SummaryModelUnavailable("down")))
    build_history_summarizer(rig.service, "fixture")
    with pytest.raises(SummaryModelUnavailable):
        rig.built[-1].kwargs["summarize_fn"](object())
    build_history_summarizer(rig.service, "fixture", template_on_outage=True)
    assert rig.built[-1].kwargs["summarize_fn"](object()) is None


@pytest.mark.parametrize("use_heuristic", [False, True])
def test_manual_routes_take_a_template_only_when_asked(rig, monkeypatch, use_heuristic):
    build = Mock(side_effect=build_history_summarizer)
    monkeypatch.setattr(history_summaries, "build_history_summarizer", build)
    history_summaries.summarize_history(bot_id="fixture", use_heuristic=use_heuristic, model=None)
    history_summaries.rebuild_history_summaries(
        bot_id="fixture", sessions=5, use_heuristic=use_heuristic, start_ts=None, end_ts=None,
        purge_existing=False, model=None)
    assert [c.kwargs["template_on_outage"] for c in build.call_args_list] == [use_heuristic] * 2


def test_a_failed_check_runs_the_job(rig, monkeypatch):
    monkeypatch.setattr(history_summarizer, "build_history_summarizer",
                        Mock(side_effect=RuntimeError("settings unavailable")))
    job = SimpleNamespace(id="j", job_type=JobType.HISTORY_SUMMARIZATION, bot_id="fixture",
                          last_run_at=None, config_json=None)
    assert JobScheduler(None, rig.service)._has_new_activity_for_job(job) == (True, None)
