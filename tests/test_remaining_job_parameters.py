"""TASK-1198: maintenance controls use one effective policy without rewriting rows."""
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from llm_bawt.service.job_parameters import JOB_SPECS, JobParameterRegistry as Registry
from llm_bawt.service.scheduler import JobScheduler, JobType, ScheduledJob


# The shared summarization defaults after an operator changes the gap.
SHIFTED = {"session_gap_seconds": 60, "min_messages_per_session": 2,
           "protected_recent_turns": 3, "trigger_tokens": 12000, "model": None}


def config(**overrides):
    return SimpleNamespace(
        resolve_summarization_job=lambda: {
            "model": "inherited-summary-model", "session_gap_seconds": 7200,
            "min_messages_per_session": 4, "protected_recent_turns": 6,
            "trigger_tokens": 18000,
        },
        **overrides,
    )


def test_all_maintenance_types_have_editable_flat_schemas():
    assert set(JOB_SPECS) == {job.value for job in JobType if job != JobType.SEND_PROMPT}
    for job in JOB_SPECS:
        described = Registry.describe(job, None, config=config())
        assert described["parameters"] is not None
        assert described["configuration_error"] is None
        for field in described["parameter_schema"]["properties"].values():
            assert field["type"] in ("string", "integer", "number", "boolean", "array")
            assert "anyOf" not in field  # Existing editor needs no new UI.
            if field["type"] == "array":
                assert field["items"]["type"] == "string"


def test_shared_defaults_and_saved_overrides_keep_their_precedence():
    job = "history_summarization"
    inherited = Registry.resolve(job, None, config=config())
    assert inherited.session_gap_seconds == 7200
    explicit = Registry.resolve(job, '{"session_gap_seconds":60}', config=config())
    assert explicit.session_gap_seconds == 60
    assert explicit.model == ""  # Inherited model keeps its legacy fallback policy.
    saved = Registry.merge(job, '{"trigger_tokens":500}', {"user_id": "owner"}, config=config())
    assert json.loads(saved) == {"trigger_tokens": 500, "user_id": "owner"}


def test_retired_extraction_controls_are_rejected():
    with pytest.raises(ValidationError):
        Registry.resolve("history_summarization", '{"min_importance":0.5}', config=config())


@pytest.mark.parametrize(("job", "values"), [
    ("history_summarization", {"trigger_tokens": -1}),
    ("media_gc", {"grace_days": -1}),
    ("tool_result_gc", {"dry_run": "false"}),
    ("profile_maintenance", {"entity_type": "unknown"}),
    ("harness_version_check", {"packages": [""]}),
])
def test_invalid_parameters_are_rejected(job, values):
    with pytest.raises(ValidationError):
        Registry.merge(job, None, values, config=config())


@pytest.mark.parametrize(("job_type", "stored", "expected"), [
    (JobType.PROFILE_MAINTENANCE, {"entity_id": "owner", "model": "chosen", "dry_run": True},
     {"entity_id": "owner", "model": "chosen", "dry_run": True}),
    (JobType.MEDIA_GC, {"grace_days": 0}, {"grace_days": 0, "dry_run": False}),
    (JobType.TOOL_RESULT_GC, {"retention_days": 21}, {"retention_days": 21}),
    (JobType.HISTORY_SUMMARIZATION, {"trigger_tokens": 0, "max_tokens_per_chunk": 0},
     {"trigger_tokens": 0, "max_tokens_per_chunk": 0, "session_gap_seconds": 7200}),
    (JobType.HARNESS_VERSION_CHECK, {"packages": ["example"], "agent_bot_id": None},
     {"packages": ["example"], "agent_bot_id": ""}),
    (JobType.PLAYGROUND_EXPIRY, {}, {"user_id": "system"}),
])
def test_scheduled_task_consumes_the_effective_policy(job_type, stored, expected):
    scheduler = JobScheduler(None, SimpleNamespace(config=config()))
    job = ScheduledJob(job_type=job_type, bot_id="fixture", config_json=json.dumps(stored))
    before = job.config_json
    task = scheduler._create_task_for_job(job)
    assert {key: task.payload[key] for key in expected} == expected
    assert task.bot_id == "fixture"
    assert task.user_id == ("owner" if job_type == JobType.PROFILE_MAINTENANCE else "system")
    assert task.priority == (5 if job_type == JobType.PROFILE_MAINTENANCE else -1)
    assert job.config_json == before
    snapshot = json.loads(Registry.run_snapshot(job_type, before, 37, config=config()))
    assert snapshot["interval_minutes"] == 37
    assert snapshot["parameters"] == Registry.describe(job_type, before, config=config())["parameters"]


def test_snapshot_policy_is_used_even_after_shared_configuration_changes():
    shared = config()
    job = ScheduledJob(job_type=JobType.HISTORY_SUMMARIZATION, bot_id="fixture")
    snapshot = Registry.resolve(job.job_type, None, config=shared).model_dump(mode="json")
    shared.resolve_summarization_job = lambda: SHIFTED
    policy_job = job.model_copy(update={"config_json": json.dumps(snapshot)})
    task = JobScheduler(None, SimpleNamespace(config=shared))._create_task_for_job(policy_job)
    assert task.payload["session_gap_seconds"] == 7200


def test_legacy_null_model_and_harness_optional_values_keep_inheritance():
    assert Registry.resolve("history_summarization", '{"model":null}').model == ""
    harness = Registry.resolve("harness_version_check", '{"packages":null,"constraints_path":null}')
    assert harness.packages == () and harness.constraints_path == ""
