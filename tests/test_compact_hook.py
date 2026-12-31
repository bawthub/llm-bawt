"""TASK-1071: the compaction guidance never overrides caller instructions."""

from __future__ import annotations

import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from claude_code_bridge.context_hooks import compact_guidance, context_hooks
from llm_bawt.prompts.synced_defaults import shipped_body

COMPACT_SUMMARY_DEFAULT = shipped_body("agents.compaction_summary")


@pytest.mark.parametrize("trigger", ["auto", "manual"])
@pytest.mark.parametrize("custom", [None, "", "  \n "])
def test_default_only_without_custom_instructions(trigger, custom):
    assert compact_guidance(
        {"trigger": trigger, "custom_instructions": custom}, None,
        lookup=lambda url: COMPACT_SUMMARY_DEFAULT,
    ) == COMPACT_SUMMARY_DEFAULT


@pytest.mark.parametrize("custom", ["keep everything", "\n保留所有细节\n", "Write 20,000 tokens", {"bad": "shape"}])
def test_custom_instructions_disable_default(custom):
    assert compact_guidance({"trigger": "manual", "custom_instructions": custom}, None) == ""
    assert compact_guidance({"trigger": "auto", "custom_instructions": custom}, None) == ""


def test_unknown_hook_input_does_not_inject():
    for data in ({}, {"trigger": "unknown"}, {"trigger": "manual", "custom_instructions": 1}):
        assert compact_guidance(data, None) == ""


@pytest.fixture
def registry_server():
    state = {"body": COMPACT_SUMMARY_DEFAULT, "requests": 0, "status": 200, "keys": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"] += 1
            state["keys"].append(self.headers.get("X-LLM-Bawt-Key"))
            assert self.path == "/v1/prompts/agents.compaction_summary"
            content = json.dumps({"key": "agents.compaction_summary", "body": state["body"],
                                  "source": "db_override", "updated_at": "v1"}).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        thread.join(timeout=5)
        assert not thread.is_alive()
        server.server_close()


def answer(url, data):
    """What the bridge tells the CLI just before a compaction."""
    [matcher] = context_hooks({}, url)["PreCompact"]
    return asyncio.run(matcher.hooks[0](data, None, None))


def test_the_prompt_is_read_each_time_and_custom_text_or_an_outage_skips_it(registry_server, caplog):
    caplog.set_level("INFO")
    url, state = registry_server
    auto = {"trigger": "auto", "custom_instructions": None}
    assert answer(url, auto) == {"systemMessage": COMPACT_SUMMARY_DEFAULT}
    assert "key=agents.compaction_summary" in caplog.text and COMPACT_SUMMARY_DEFAULT not in caplog.text
    state["body"] = "Second edit: preserve newer goals, not old constraints."
    assert answer(url, auto) == {"systemMessage": state["body"]}
    assert answer(url, {"trigger": "manual", "custom_instructions": "user\ncustom"}) == {}
    assert state["requests"] == 2  # User instructions skip lookup entirely.
    state["status"] = 503
    assert answer(url, auto) == {}
    assert "unavailable" in caplog.text and state["requests"] == 3


def test_a_hook_that_fails_leaves_the_turn_alone(caplog):
    assert answer("http://127.0.0.1:1", None) == {}
    assert "context hook failed" in caplog.text


def test_the_lookup_sends_the_api_key_but_not_across_a_redirect(registry_server, tmp_path, monkeypatch, caplog):
    url, state = registry_server
    key_file = tmp_path / "api-key"
    key_file.write_text("sample-bridge.secretvalue\n", encoding="utf-8")
    monkeypatch.setenv("LLM_BAWT_API_KEY_FILE", str(key_file))
    assert answer(url, {"trigger": "auto"}) == {"systemMessage": COMPACT_SUMMARY_DEFAULT}
    assert state["keys"] == ["sample-bridge.secretvalue"]

    hits = []

    class Redirector(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.headers.get("X-LLM-Bawt-Key"))
            self.send_response(302)
            self.send_header("Location", f"{url}{self.path}")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert answer(f"http://127.0.0.1:{server.server_port}", {"trigger": "auto"}) == {}
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
    assert hits == ["sample-bridge.secretvalue"]  # The configured origin is still authenticated.
    assert state["requests"] == 1  # The redirect target is never contacted.
    assert "secretvalue" not in caplog.text
