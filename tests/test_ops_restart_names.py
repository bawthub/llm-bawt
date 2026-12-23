"""TASK-3959: Events name a restart in the same words as BawtHub's banner.

The cases mirror ``frontend/src/app/system/restartNames.test.ts`` in BawtHub.
"""

import json

import pytest

from llm_bawt.ops import events
from llm_bawt.ops.models import OpsJob
from llm_bawt.ops.restart_names import operation_label


@pytest.mark.parametrize("slug, args, name", [
    ("llm-bawt.restart-app", {}, "chat server (llm-bawt)"),
    ("llm-bawt.restart-redis", {}, "bot message relay (Redis)"),
    ("llm-bawt.restart-bridge", {"bridge": "claude-code-bridge"}, "Claude and Codex bots"),
    ("llm-bawt.restart-bridge", {"bridge": "codex-bridge"}, "Codex bots"),
    ("llm-bawt.restart-aux", {"service": "local-model-bridge"}, "local models"),
    ("llm-bawt.restart-aux", {"service": "crawl4ai"}, "web page reader (Crawl4AI)"),
    ("llm-bawt.restart-aux", {"service": "playwright-mcp"}, "bots' test browser (Playwright)"),
    ("llm-bawt.restart-house", {"house": "house-h2"}, "bot house h2"),
    ("llm-bawt.restart-house", {"house": "h2", "override_occupied": True}, "bot house h2"),
    ("bawthub.restart-backend", {}, "voice server (calls and dictation)"),
    ("bawthub.restart-frontend", {}, "dev web app"),
    ("bawthub.restart-tts", {}, "text-to-speech"),
    ("container.restart", {"container": "llm-bawt-ops-reconciler-1"}, "ops runner (restarts and releases)"),
    ("container.restart", {"container": "bawthub-frontend-1"}, "dev web app"),
    ("container.restart", {"container": "bawthub-frontend-prod-1"}, "web app"),
    ("container.restart", {"container": "llm-bawt-house-h3"}, "bot house h3"),
    # Unknown services keep their full container name.
    ("container.restart", {"container": "bawthub-sample-1"}, "bawthub-sample-1"),
    ("container.restart", {"container": "SampleProxy"}, "SampleProxy"),
    ("llm-bawt.restart-sample-worker", {}, "llm-bawt-sample-worker"),
    ("llm-bawt.restart-aux", {"service": "sample"}, "llm-bawt-sample"),
    ("container.restart", {}, "a service"),
])
def test_restart_names(slug, args, name):
    assert operation_label(slug, args) == f"{name} restart"


@pytest.mark.parametrize("slug", ["llm-bawt.test-run", "bawthub.release-prod", "sample.restarted"])
def test_other_operations_keep_their_slug(slug):
    assert operation_label(slug, {}) == slug


@pytest.mark.parametrize("slug, args, summary", [
    ("llm-bawt.restart-bridge", json.dumps({"bridge": "claude-code-bridge"}),
     "Claude and Codex bots restart · succeeded · by sample-bot"),
    ("llm-bawt.restart-app", "not json", "chat server (llm-bawt) restart · succeeded · by sample-bot"),
    ("llm-bawt.test-run", "{}", "llm-bawt.test-run · succeeded · by sample-bot"),
])
def test_event_summary_uses_the_plain_name(monkeypatch, slug, args, summary):
    monkeypatch.setattr(events.bell, "stage", lambda conn, job: 0)
    rows = []

    class Emitter:
        def append_at_commit(self, conn, **row):
            rows.append(row)

    job = OpsJob(id="job1", operation_slug=slug, state="succeeded",
                 display_args_json=args, caller_bot_id="sample-bot")
    events.append_job_transition(Emitter(), None, job)
    assert [row["summary"] for row in rows] == [summary]
