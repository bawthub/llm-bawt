"""TASK-3975: bridge instructions come from the registry, over the app's API."""
from __future__ import annotations

import asyncio
import subprocess
import sys

import httpx
import pytest

from agent_bridge import bridge_prompts
from claude_code_bridge import skill_hooks
from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.prompts.synced_defaults import shipped_body

KEY = "bridge.policy_blocked"


@pytest.fixture
def app(monkeypatch):
    """A fake app: ``rows`` is what it serves (None fails); ``calls`` the requests."""
    state = {"rows": [], "calls": []}

    def handle(request):
        state["calls"].append(request.url)
        if state["rows"] is None:
            return httpx.Response(503)
        return httpx.Response(200, json={"prompts": state["rows"]})

    client = httpx.AsyncClient
    monkeypatch.setattr(bridge_prompts.httpx, "AsyncClient",
                        lambda **kw: client(transport=httpx.MockTransport(handle), **kw))
    monkeypatch.setattr(bridge_prompts, "_saved", {})
    monkeypatch.setattr(bridge_prompts, "_refresh_at", 0.0)
    return state


def refresh(monkeypatch, *, due=True):
    if due:
        monkeypatch.setattr(bridge_prompts, "_refresh_at", 0.0)
    asyncio.run(bridge_prompts.refresh_bridge_prompts("http://app"))


def row(key, body, scope="global"):
    return {"key": key, "body": body, "scope_type": scope}


def text():
    return bridge_prompts.bridge_prompt(KEY, action="rm")


def test_the_shipped_text_is_used_until_a_saved_edit_is_fetched(app, monkeypatch):
    shipped = shipped_body(KEY).replace("{action}", "rm")
    assert text() == shipped
    app["rows"] = [row(KEY, "stop {action}"), row(KEY, "one bot {action}", "bot")]
    refresh(monkeypatch)
    assert text() == "stop rm"
    assert app["calls"][0].params["category"] == "bridge"

    app["rows"] = [row(KEY, "an edit without its slots")]
    refresh(monkeypatch)
    assert text() == shipped


def test_a_failed_fetch_keeps_the_last_copy_and_a_fresh_copy_is_not_fetched_again(app, monkeypatch):
    app["rows"] = [row(KEY, "stop {action}")]
    refresh(monkeypatch)
    refresh(monkeypatch, due=False)
    assert len(app["calls"]) == 1
    app["rows"] = None
    refresh(monkeypatch)
    assert len(app["calls"]) == 2 and text() == "stop rm"


def test_saved_hook_texts_reach_the_hook_process_through_its_env(app, monkeypatch):
    assert bridge_prompts.hook_prompts_env(skill_hooks.HOOK_PROMPT_KEYS) == {}
    app["rows"] = [row("bridge.skills_dropped", "reload your skills"), row(KEY, "not a hook text {action}")]
    refresh(monkeypatch)
    env = bridge_prompts.hook_prompts_env(skill_hooks.HOOK_PROMPT_KEYS)
    assert KEY not in env[bridge_prompts.HOOK_PROMPTS_ENV]
    answer = skill_hooks.resume_reminder({"source": "compact", "session_id": "s"}, env)
    assert answer["hookSpecificOutput"]["additionalContext"] == "reload your skills"
    assert bridge_prompts.hook_prompt({bridge_prompts.HOOK_PROMPTS_ENV: "not json"},
                                      "bridge.skills_dropped") == shipped_body("bridge.skills_dropped")


@pytest.mark.parametrize("letter", ["x", "é"])  # one byte each, and six once encoded
def test_an_oversized_hook_edit_uses_the_shipped_text_and_the_process_still_starts(
        app, monkeypatch, letter):
    big, small = "bridge.git_skill_required", "bridge.skills_dropped"
    app["rows"] = [row(big, letter * 150 * 1024), row(small, "reload your skills")]
    refresh(monkeypatch)
    env = bridge_prompts.hook_prompts_env([big, small])
    subprocess.run([sys.executable, "-c", ""], env=env, check=True)
    assert bridge_prompts.hook_prompt(env, small) == "reload your skills"
    assert bridge_prompts.hook_prompt(env, big) == shipped_body(big)


def test_every_hook_text_is_a_bridge_prompt():
    for key in skill_hooks.HOOK_PROMPT_KEYS:
        assert DEFAULT_PROMPT_DEFINITIONS[key].category == bridge_prompts.CATEGORY
