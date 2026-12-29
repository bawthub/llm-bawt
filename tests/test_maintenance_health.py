"""TASK-1704 slice A: maintenance/utility call failures are recorded loudly."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest

from llm_bawt.service.health import maintenance as mh
from llm_bawt.service.health.maintenance import MaintenanceHealth, MonitoredClient, classify_failure
from llm_bawt.utils.provider_errors import ProviderError


class _StatusError(Exception):
    def __init__(self, status: int, text: str = "", body: dict | None = None):
        super().__init__(text or f"Error code: {status}")
        self.status_code = status
        self.body = body


class APITimeoutError(Exception):
    pass


class APIConnectionError(Exception):
    pass


def _raised_from(cause: Exception, text: str = "no reply") -> ProviderError:
    error = ProviderError(text)
    error.__cause__ = cause
    return error


def _openai_error(status: int, body: dict) -> Exception:
    """The exception the OpenAI SDK raises for one HTTP error reply."""
    request = httpx.Request("POST", "https://model.example.test")
    return openai.OpenAI(api_key="synthetic")._make_status_error_from_response(
        httpx.Response(status, json=body, request=request))


@pytest.mark.parametrize("error, expected", [
    (_openai_error(403, {"code": "personal-team-blocked:spending-limit", "error": "limit reached"}), mh.SPENDING_LIMIT),
    (_openai_error(429, {"error": {"code": "insufficient_quota", "message": "quota"}}), mh.SPENDING_LIMIT),
    (_openai_error(429, {"error": {"code": "rate_limit_exceeded", "message": "slow down"}}), mh.RATE_LIMIT),
    (_raised_from(_openai_error(429, {"error": {"type": "insufficient_quota"}})), mh.SPENDING_LIMIT),
    (_StatusError(402), mh.SPENDING_LIMIT),
    (_StatusError(429, "rate limited"), mh.RATE_LIMIT),
    (_StatusError(403, "forbidden"), mh.AUTH),
    (_StatusError(401), mh.AUTH),
    (_StatusError(503), mh.UNAVAILABLE),
    (TimeoutError("read timed out"), mh.TIMEOUT),
    (ValueError("weird"), mh.UNKNOWN),
    (ProviderError("OpenAI API Error - slow down", status_code=429), mh.RATE_LIMIT),
    (_raised_from(APITimeoutError()), mh.TIMEOUT),
    (_raised_from(APIConnectionError()), mh.UNAVAILABLE),
])
def test_classifier_reads_code_before_status(error, expected):
    assert classify_failure(error) == expected


def _client(health, inner):
    return MonitoredClient(inner, job="history_summarization", model="grok-4.3",
                           provider="xai", credential="Default", health=health)


def _only(health):
    return health.checks_payload()["checks"]


def test_repeated_failures_collapse_into_one_row_and_success_clears_it():
    health = MaintenanceHealth()
    inner = MagicMock()
    inner.query.side_effect = _StatusError(403, body={"code": "personal-team-blocked:spending-limit"})
    client = _client(health, inner)
    for _ in range(3):
        with pytest.raises(_StatusError):
            client.query(messages=[])
    rows = _only(health)
    assert len(rows) == 1 and rows[0]["status"] == "down"
    reason = rows[0]["reason"]
    assert rows[0]["name"] == "history_summarization"
    for part in ("spending_limit", "xai/Default", "grok-4.3", "3x since"):
        assert part in reason

    inner.query.side_effect = None
    inner.query.return_value = "a summary"
    assert client.query(messages=[]) == "a summary"
    assert _only(health) == [{"name": "history_summarization", "status": "ok", "reason": None}]


def test_empty_replies_count_as_failures_and_error_like_text_is_a_reply():
    health = MaintenanceHealth()
    inner = MagicMock()
    inner.query_bounded.return_value = "ERROR: in the log means the write failed"
    assert _client(health, inner).query_bounded(messages=[]).startswith("ERROR:")
    assert _only(health)[0]["status"] == "ok"
    inner.query_bounded.return_value = "   "
    _client(health, inner).query_bounded(messages=[])
    assert "empty_response" in _only(health)[0]["reason"]


def test_proxy_delegates_other_attributes():
    inner = SimpleNamespace(model="m", query=lambda **_: "x")
    client = MonitoredClient(inner, job="j", model=None, provider=None, credential=None,
                             health=MaintenanceHealth())
    assert client.model == "m" and client.wrapped is inner


def test_background_client_without_usable_client_is_a_recorded_failure(monkeypatch):
    from llm_bawt.service.instance_manager import InstanceManagerMixin

    health = MaintenanceHealth()
    monkeypatch.setattr(mh, "_registry", health)
    svc = InstanceManagerMixin.__new__(InstanceManagerMixin)
    svc.config = SimpleNamespace()
    with patch.object(InstanceManagerMixin, "_resolve_background_endpoint", return_value=(None, None, None)), \
         patch.object(InstanceManagerMixin, "_background_credential_labels", return_value=(None, None)):
        assert svc._get_background_client("grok-4.3", job="memory_extraction") == (None, None)
    row = _only(health)[0]
    assert row["name"] == "memory_extraction" and row["status"] == "down"
    assert "unavailable" in row["reason"] and "grok-4.3" in row["reason"]


def test_background_client_is_wrapped_with_job_labels(monkeypatch):
    from llm_bawt.service.instance_manager import InstanceManagerMixin

    health = MaintenanceHealth()
    monkeypatch.setattr(mh, "_registry", health)
    svc = InstanceManagerMixin.__new__(InstanceManagerMixin)
    inner = MagicMock()
    inner.query.return_value = "ok"
    with patch.object(InstanceManagerMixin, "_resolve_background_endpoint",
                      return_value=(inner, "grok-4.3", {})), \
         patch.object(InstanceManagerMixin, "_background_credential_labels", return_value=("xai", "Default")):
        client, alias = svc._get_background_client("grok-4.3", job="profile_summary")
    assert alias == "grok-4.3" and client.wrapped is inner
    client.query(messages=[])
    assert _only(health) == [{"name": "profile_summary", "status": "ok", "reason": None}]


def _missing_primary_service(monkeypatch, backup_setting: str | None):
    """TASK-3470: maintenance_model names a catalog entry that was deleted."""
    from llm_bawt.service.instance_manager import InstanceManagerMixin

    health = MaintenanceHealth()
    monkeypatch.setattr(mh, "_registry", health)
    settings = {"maintenance_model": "gone-model@old-path", "maintenance_model_fallback": backup_setting}
    monkeypatch.setattr("llm_bawt.runtime_settings.resolve_job_model",
                        lambda _config, key: settings.get(key))
    backup = MagicMock()
    backup.query.return_value = "a title"
    endpoints = {"gone-model@old-path": (None, None, None), "backup-model": (backup, "backup-model", {})}
    svc = InstanceManagerMixin.__new__(InstanceManagerMixin)
    svc.config = SimpleNamespace()
    patches = (
        patch.object(InstanceManagerMixin, "_resolve_background_endpoint",
                     side_effect=lambda alias: endpoints.get(alias, (None, None, None))),
        patch.object(InstanceManagerMixin, "_background_credential_labels",
                     side_effect=lambda alias, _def=None: ("backupco", "Default") if alias else (None, None)),
    )
    return svc, health, backup, settings, endpoints, patches


def test_missing_settings_model_falls_back_to_backup_and_flags_it(monkeypatch):
    svc, health, backup, *_rest, patches = _missing_primary_service(monkeypatch, "backup-model")
    with patches[0], patches[1]:
        client, alias = svc._get_background_client(job="title_completion", allow_fallback=True)
    assert alias == "backup-model" and client.wrapped is backup
    assert client.query(messages=[]) == "a title"
    rows = {row["name"]: row for row in health.checks_payload()["checks"]}
    assert rows["title_completion"]["status"] == "ok"
    assert rows["maintenance_model"]["status"] == "degraded"
    assert "gone-model@old-path" in rows["maintenance_model"]["reason"]
    assert "backup-model" in rows["maintenance_model"]["reason"]


def test_missing_model_flag_clears_once_the_primary_serves_again(monkeypatch):
    svc, health, _backup, settings, endpoints, patches = _missing_primary_service(monkeypatch, "backup-model")
    from llm_bawt.service.instance_manager import InstanceManagerMixin

    primary = MagicMock()
    # The spending-limit wrapper needs Redis; it is not what this test is about.
    no_wrapper = patch.object(InstanceManagerMixin, "_with_maintenance_fallback",
                              side_effect=lambda monitored, *_a, **_k: monitored)
    with patches[0], patches[1], no_wrapper:
        svc._get_background_client(job="title_completion", allow_fallback=True)
        settings["maintenance_model"] = "fixed-model"
        endpoints["fixed-model"] = (primary, "fixed-model", {})
        client, alias = svc._get_background_client(job="title_completion", allow_fallback=True)
    assert alias == "fixed-model" and client.wrapped is primary
    assert "maintenance_model" not in {row["name"] for row in health.checks_payload()["checks"]}


@pytest.mark.parametrize("kwargs, backup_setting", [
    ({"allow_fallback": False}, "backup-model"),   # caller named its own model
    ({"allow_fallback": True, "use_backup": False}, "backup-model"),  # opted out of backup
    ({"allow_fallback": True}, None),               # no backup configured
])
def test_missing_model_without_usable_backup_still_fails_visibly(monkeypatch, kwargs, backup_setting):
    svc, health, *_rest, patches = _missing_primary_service(monkeypatch, backup_setting)
    with patches[0], patches[1]:
        assert svc._get_background_client(job="title_completion", **kwargs) == (None, None)
    row = {r["name"]: r for r in health.checks_payload()["checks"]}["title_completion"]
    assert row["status"] == "down" and "gone-model@old-path" in row["reason"]


@pytest.mark.parametrize("status, code", [
    (429, "insufficient_quota"), (403, "personal-team-blocked:spending-limit"),
])
def test_an_account_over_its_limit_is_told_so_without_a_misleading_number(status, code):
    told = "the account is over its limit or out of credit"
    assert mh.plain_reason(_openai_error(status, {"code": code, "error": "secret words"})) == (
        f"{told} (error 429)" if status == 429 else told)


def test_429_is_rate_limit_even_when_text_mentions_spending():
    err = _StatusError(429, "Error code: 429 - {'code': 'team:spending-limit'} credit balance low")
    assert classify_failure(err) == mh.RATE_LIMIT
    assert classify_failure(_StatusError(400, "your credit balance is low")) == mh.UNKNOWN


def test_raw_error_text_never_reaches_reason_or_log(caplog):
    secret = "xai-SUPERSECRETKEY123"
    health = MaintenanceHealth()
    inner = MagicMock()
    inner.query.side_effect = _StatusError(
        401, f"Error code: 401 - {{'code': 'invalid_api_key', 'error': 'bad key {secret}'}}")
    with pytest.raises(_StatusError):
        _client(health, inner).query(messages=[])
    reason = _only(health)[0]["reason"]
    assert "HTTP 401" in reason and "invalid_api_key" not in reason
    inner.query.side_effect = _raised_from(APITimeoutError(), f"request echoed {secret}")
    with pytest.raises(ProviderError):
        _client(health, inner).query(messages=[])
    assert "APITimeoutError" in _only(health)[0]["reason"]
    inner.query.side_effect = ValueError(f"request echoed {{'code':'{secret}'}}")
    with pytest.raises(ValueError):
        _client(health, inner).query(messages=[])
    assert secret not in str(health.checks_payload()) and secret not in caplog.text


def test_unset_utility_model_needs_attention_but_is_not_a_failure(monkeypatch):
    from fastapi import HTTPException
    from llm_bawt.service import utility_completion as uc
    from llm_bawt.service.schemas import RawCompletionRequest

    health = MaintenanceHealth()
    monkeypatch.setattr(mh, "_registry", health)
    monkeypatch.setattr(uc, "get_service", lambda: SimpleNamespace(config=SimpleNamespace()))
    monkeypatch.setattr("llm_bawt.runtime_settings.resolve_job_model", lambda *_a, **_k: None)
    with pytest.raises(HTTPException):
        uc.complete_utility(RawCompletionRequest(prompt="hello"))
    assert _only(health) == [{
        "name": "utility_completion", "status": "degraded",
        "reason": "not configured (maintenance_model is not set); off until a model is set. "
                  "Add an API-key or local model connection",
    }]


@pytest.fixture
def unconfigured_jobs(monkeypatch):
    from llm_bawt.service.background_tasks import BackgroundTasksMixin
    from llm_bawt.service.instance_manager import InstanceManagerMixin

    class Service(BackgroundTasksMixin, InstanceManagerMixin):
        pass

    health = MaintenanceHealth()
    monkeypatch.setattr(mh, "_registry", health)
    monkeypatch.setattr("llm_bawt.runtime_settings.resolve_job_model", lambda *_a, **_k: None)
    svc = Service.__new__(Service)
    svc.config = SimpleNamespace(POSTGRES_PASSWORD="", resolve_summarization_job=dict,
                                 resolve_context_budget=lambda _alias: (0, 0, 1000))
    svc._default_bot = "test-bot"
    svc._llm_bawt_cache = {}
    return svc, health


def _assert_unconfigured(health, job, fallback):
    row = next(row for row in _only(health) if row["name"] == job)
    effect = "using the built-in fallback" if fallback else "off until a model is set"
    assert row == {"name": job, "status": "degraded",
                   "reason": f"not configured (maintenance_model is not set); {effect}. "
                             "Add an API-key or local model connection"}


@pytest.mark.parametrize("fallback", [False, True])
def test_scheduled_history_respects_heuristics(
    monkeypatch, unconfigured_jobs, fallback,
):
    svc, health = unconfigured_jobs
    summarizer = MagicMock()
    summarizer.return_value.summarize_eligible_sessions.return_value = {
        "results": [{"created": True, "summary": "A completed summary"}],
    }
    monkeypatch.setattr("llm_bawt.memory.summarization.HistorySummarizer", summarizer)
    monkeypatch.setattr("llm_bawt.bots.BotManager", MagicMock())
    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsResolver", MagicMock())
    task = SimpleNamespace(bot_id="test-bot", user_id="system", payload={"use_heuristic_fallback": fallback})
    result = svc._process_history_summarization(task)
    assert "extraction" not in result
    assert summarizer.return_value.summarize_eligible_sessions.call_args.kwargs["use_heuristic_fallback"] is fallback
    _assert_unconfigured(health, "history_summarization", fallback)


@pytest.mark.parametrize("route", ["summarize_history", "rebuild_history_summaries"])
@pytest.mark.parametrize("fallback", [False, True])
def test_manual_history_respects_heuristic_opt_in(monkeypatch, unconfigured_jobs, route, fallback):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from llm_bawt.service.routes import history_summaries

    svc, health = unconfigured_jobs
    summarizer = MagicMock()
    summarizer.summarize_eligible_sessions.return_value = {}
    summarizer.rebuild_recent_sessions.return_value = {}
    monkeypatch.setattr("llm_bawt.memory.summarization.HistorySummarizer", lambda *_a, **_k: summarizer)
    # Prompt construction is irrelevant when no client can render or send one.
    monkeypatch.setattr("llm_bawt.prompts.registry.PromptResolver", MagicMock())
    monkeypatch.setattr("llm_bawt.bots.BotManager", MagicMock())
    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsResolver", MagicMock())
    monkeypatch.setattr(history_summaries, "get_service", lambda: svc)
    app = FastAPI()
    app.post("/summary")(getattr(history_summaries, route))
    with TestClient(app) as client:
        # Exercise the actual FastAPI default as well as explicit opt-in.
        response = client.post("/summary", params={"use_heuristic": "true"} if fallback else {})
    assert response.status_code == 200
    summarize = (summarizer.summarize_eligible_sessions if route == "summarize_history"
                 else summarizer.rebuild_recent_sessions)
    assert summarize.call_args.kwargs["use_heuristic_fallback"] is fallback
    _assert_unconfigured(health, "history_summary_rebuild", fallback)


def test_failure_is_attributed_to_model_attempted_even_if_settings_change(monkeypatch, unconfigured_jobs):
    svc, health = unconfigured_jobs
    settings = {"extraction_model": "oauth-only-model"}
    monkeypatch.setattr("llm_bawt.runtime_settings.resolve_job_model", lambda _config, key: settings.get(key))

    def lookup(_config, alias):
        assert alias == "oauth-only-model"
        settings.clear()
        return None

    monkeypatch.setattr("llm_bawt.service.background_clients.resolve_background_model", lookup)
    assert svc._get_background_client(job="summary_fact_extraction") == (None, None)
    row = _only(health)[0]
    assert row["status"] == "down" and "oauth-only-model" in row["reason"]


def test_success_after_unconfigured_clears_the_note():
    health = MaintenanceHealth()
    health.record_unconfigured("history_summarization", "not configured")
    inner = MagicMock()
    inner.query.return_value = "a summary"
    _client(health, inner).query(messages=[])
    assert _only(health) == [{"name": "history_summarization", "status": "ok", "reason": None}]


def test_route_serves_aggregator_shape(monkeypatch):
    from llm_bawt.service.routes.health import get_maintenance_health

    health = MaintenanceHealth()
    health.record_failure("j", mh.AUTH, "401", model="m", provider="xai", credential="Default")
    monkeypatch.setattr(mh, "_registry", health)
    from llm_bawt.service import maintenance_fallback as mf
    from llm_bawt.service.routes import health as health_route
    monkeypatch.setattr(mf, "default_store", lambda _config: mf.MemoryExhaustionStore())
    monkeypatch.setattr(health_route, "get_service", lambda: SimpleNamespace(config=None))
    payload = get_maintenance_health()
    assert payload["checks"][0]["status"] == "down"


def test_route_rings_for_a_memory_update_failing_two_nights(monkeypatch):
    """TASK-4089: one down row per bot, with why."""
    from contextlib import nullcontext

    from llm_bawt.memory import memory_update
    from llm_bawt.service import maintenance_fallback as mf
    from llm_bawt.service.routes import health as health_route
    from llm_bawt.utils import db

    monkeypatch.setattr(mh, "_registry", MaintenanceHealth())
    monkeypatch.setattr(mf, "default_store", lambda _config: mf.MemoryExhaustionStore())
    monkeypatch.setattr(health_route, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(db, "get_shared_engine", lambda _config: SimpleNamespace(connect=nullcontext))

    def rows():
        return [c for c in health_route.get_maintenance_health()["checks"] if c["name"].startswith("memory_update")]
    monkeypatch.setattr(memory_update, "failing", lambda conn, now: [
        {"bot_id": "al", "user_id": who, "last_error": "the model sent a blank reply"} for who in ("sam", "kim")])
    assert rows() == [{"name": "memory_update:al", "status": "down", "reason":
                       "al couldn't update its memory two nights running: the model sent a blank reply"}]

    def broken(conn, now):
        raise RuntimeError("db down")
    monkeypatch.setattr(memory_update, "failing", broken)
    assert rows() == [{"name": "memory_update", "status": "degraded",
                       "reason": "couldn't check the nightly memory updates: RuntimeError"}]
