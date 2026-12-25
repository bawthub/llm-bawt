"""TASK-1180: task API callers must not depend on retired BawtHub hostname aliases."""

import re

from llm_bawt.bawthub_auth.task_api import task_api_url
from llm_bawt.utils import config

LEGACY_ALIAS = re.compile(r"(echo|bawthub)\.(lan\.)?(ferreri\.us|zenoran\.com)", re.I)


def test_default_task_api_url_is_internal_service_name(monkeypatch):
    monkeypatch.delenv("LLM_BAWT_TASK_API_URL", raising=False)
    assert task_api_url() == config.DEFAULT_TASK_API_URL == "http://frontend-prod:3000"
    assert config.Config.model_fields["TASK_API_URL"].default == config.DEFAULT_TASK_API_URL
    assert not LEGACY_ALIAS.search(task_api_url())


def test_task_api_url_env_override_still_wins(monkeypatch):
    monkeypatch.setenv("LLM_BAWT_TASK_API_URL", "http://example.internal:9000/")
    assert task_api_url() == "http://example.internal:9000"
