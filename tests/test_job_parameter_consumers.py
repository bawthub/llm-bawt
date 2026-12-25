"""TASK-1198: local controls reach real worker decisions, not just stored JSON."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.service.background_tasks import BackgroundTasksMixin
from tests.setting_doubles import settings_reader


@pytest.mark.parametrize("job_type", ["media_gc", "tool_result_gc", "harness_version_check", "playground_expiry"])
def test_system_jobs_do_not_advertise_routing_identity_as_a_scope_filter(job_type):
    from llm_bawt.service.job_parameters import JobParameterRegistry

    schema = JobParameterRegistry.describe(job_type, None)["parameter_schema"]["properties"]["user_id"]
    assert schema["title"] == "Task routing identity"
    assert "does not restrict" in schema["description"]


def test_summarizer_local_controls_leave_manual_and_reset_defaults_unchanged(monkeypatch):
    from llm_bawt.memory.summarization import HistorySummarizer

    shared = {"session_gap_seconds": 3600, "min_messages_per_session": 2, "protected_recent_turns": 3}
    config = SimpleNamespace(resolve_summarization_job=lambda: shared)
    monkeypatch.setattr("llm_bawt.memory.postgresql.PostgreSQLMemoryBackend", lambda *a, **kw: object())
    local = HistorySummarizer(config, bot_id="fixture", max_context_tokens=100,
                              job_parameters={"session_gap_seconds": 20, "protected_recent_turns": 0})
    manual = HistorySummarizer(config, bot_id="fixture", max_context_tokens=100)
    assert local.session_gap_seconds == 20 and local.protected_recent_turns == 0
    assert local.min_messages_per_session == 2
    assert manual.session_gap_seconds == 3600 and manual.protected_recent_turns == 3
    assert shared == {"session_gap_seconds": 3600, "min_messages_per_session": 2, "protected_recent_turns": 3}


@pytest.mark.parametrize("model, allow_fallback", [("", True), ("explicit-model", False)])
def test_history_worker_forwards_controls_and_keeps_model_provenance(monkeypatch, model, allow_fallback):
    service = BackgroundTasksMixin()
    service.config = SimpleNamespace(
        resolve_summarization_job=lambda: {
            "model": "shared-model", "trigger_tokens": 12000, "session_gap_seconds": 3600,
            "min_messages_per_session": 2, "protected_recent_turns": 3,
        },
        resolve_context_budget=lambda alias: (0, 0, 7000),
    )
    service._get_background_client = Mock(return_value=(object(), "served-model"))
    service._llm_bawt_cache = {}
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda *a: SimpleNamespace(
        get_bot=lambda bot: None, get_default_bot=lambda: None,
    ))
    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsResolver",
                        lambda **kw: SimpleNamespace(resolve=settings_reader()))
    captured, outage = {}, []

    class Summarizer:
        def __init__(self, config, **kwargs):
            captured.update(kwargs)

        def summarize_eligible_sessions(self, **kwargs):
            captured["run"] = kwargs
            return {"results": [], "errors": outage, "model_unavailable": bool(outage)}

        def resummarize_heuristic_summaries(self, limit):
            captured["resummarized"] = limit
            return {"regenerated": 0}

    monkeypatch.setattr("llm_bawt.memory.summarization.HistorySummarizer", Summarizer)
    payload = {"model": model, "trigger_tokens": 0, "protected_recent_turns": 0,
               "session_gap_seconds": 20, "max_tokens_per_chunk": 0}
    task = SimpleNamespace(bot_id="fixture", user_id="owner", payload=payload)
    assert "error" not in service._process_history_summarization(task)
    assert captured.pop("resummarized") > 0
    assert service._get_background_client.call_args.kwargs["allow_fallback"] is allow_fallback
    assert captured["job_parameters"]["protected_recent_turns"] == 0
    assert captured["job_parameters"]["session_gap_seconds"] == 20
    assert captured["max_context_tokens"] == 7000
    assert captured["run"]["max_tokens_per_chunk"] == 0

    # An outage fails the run and leaves the stored summaries alone.
    outage.append("summary model unavailable")
    assert service._process_history_summarization(task)["error"] == "summary model unavailable"
    assert "resummarized" not in captured

    # So does a configured model with no usable client.
    from llm_bawt.memory.summarization import SummaryModelUnavailable
    service._get_background_client.return_value = (None, None)
    service._process_history_summarization(task)
    with pytest.raises(SummaryModelUnavailable):
        captured["summarize_fn"](object())


def test_history_activity_probe_uses_the_same_local_controls_as_worker(monkeypatch):
    from llm_bawt.service.scheduler import JobScheduler

    config = SimpleNamespace(resolve_summarization_job=lambda: {
        "model": "shared-model", "session_gap_seconds": 3600, "min_messages_per_session": 2,
        "protected_recent_turns": 3, "trigger_tokens": 12000,
    })
    processor = SimpleNamespace(config=config)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda *a: SimpleNamespace(
        get_bot=lambda bot: None, get_default_bot=lambda: None,
    ))
    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsResolver",
                        lambda **kw: SimpleNamespace(resolve=settings_reader()))
    captured = {}

    class Summarizer:
        def __init__(self, config, **kwargs):
            captured.update(kwargs)

        def preview_summarizable_sessions(self):
            return ["eligible"]

    monkeypatch.setattr("llm_bawt.memory.summarization.HistorySummarizer", Summarizer)
    controls = {"session_gap_seconds": 40, "min_messages_per_session": 6,
                "protected_recent_turns": 0, "trigger_tokens": 400}
    assert JobScheduler(None, processor)._has_pending_history_summaries("fixture", controls) == (True, 1)
    assert captured["max_context_tokens"] == 400
    assert {key: captured["job_parameters"][key] for key in controls} == controls
