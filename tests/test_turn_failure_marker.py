"""The failed-turn marker is one string shared by the live stream and history.

Regression: a Snark turn died on a proxy stall after streaming partial text.
History got the "⚠️ Turn failed" marker, but the live bubble only got a
``service.warning`` sidecar, which the UI ignores when partial text exists — so
the reply just stopped mid-thought until a reload.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_bawt.service.turn_stream_context import OUT_OF_ROOM_ERROR
from llm_bawt.service.turn_stream_finalize import turn_failure_suffix
from llm_bawt.shared import reasoning_effort

ERR = "claude-code error: upstream API: API Error: Proxy stream failed: ChatGPTEventTimeout"


def test_partial_reply_gets_separated_marker():
    suffix = turn_failure_suffix("Echo now uses Node 24.", ERR)
    assert suffix.startswith("\n\n⚠️ **Turn failed** — ")
    assert "API Error: Proxy stream failed: ChatGPTEventTimeout" in suffix
    assert "claude-code" not in suffix  # which program ran the turn is for the log


def test_empty_reply_is_marker_only():
    for partial in ("", "   \n", None):
        suffix = turn_failure_suffix(partial, ERR)
        assert suffix.startswith("⚠️ **Turn failed** — ")


def test_missing_error_text_has_fallback_note():
    assert "upstream backend error" in turn_failure_suffix("x", None)
    assert "upstream backend error" in turn_failure_suffix("x", "  ")


def test_live_stream_text_matches_persisted_text():
    """Live = streamed partial + suffix; persisted = partial.rstrip() + suffix."""
    for partial in ("Working on it.", "Working on it.\n\n", ""):
        live = partial + turn_failure_suffix(partial, ERR)
        persisted = partial.rstrip() + turn_failure_suffix(partial, ERR)
        live_prose, live_marker = live.split("⚠️", 1)
        saved_prose, saved_marker = persisted.split("⚠️", 1)
        assert live_marker == saved_marker
        assert live_prose.strip() == saved_prose.strip()


def test_the_marker_says_in_plain_words_what_may_still_be_running():
    assert turn_failure_suffix("x", ERR).endswith(
        "_Anything already done stays done. It may still be working, so check before you try again._")


LOWER_EFFORT = "_Lower its Effort under Settings in the chat menu, then try again._"
NO_LOWER_EFFORT = "_Ask for less at once, or pick another model in the chat menu, then try again._"
GROK = {"access_vendor": "xai", "upstream_model_id": "grok-4.5"}
LOCAL = {"access_vendor": "local", "engine_kind": "ollama", "upstream_model_id": "small"}


def _turn(effort=None, **client):
    return SimpleNamespace(client=SimpleNamespace(**client),
                           bot=SimpleNamespace(agent_backend_config=effort and {"effort": effort}))


@pytest.mark.parametrize("turn, advice", [
    (_turn(model_definition=GROK), LOWER_EFFORT),
    (_turn("high", model_definition=GROK), LOWER_EFFORT),
    (_turn("low", model_definition=GROK), NO_LOWER_EFFORT),  # already the lightest
    (_turn("high", model_definition=LOCAL), NO_LOWER_EFFORT),  # its Settings has no Effort
    (_turn("high", reasoning_efforts=("low", "high")), LOWER_EFFORT),
    (_turn("high", reasoning_efforts=()), NO_LOWER_EFFORT),
    (None, NO_LOWER_EFFORT),
])
def test_a_model_that_ran_out_of_room_is_told_as_stopped_with_what_to_change(monkeypatch, turn, advice):
    monkeypatch.setattr(reasoning_effort, "published_efforts",
                        lambda vendor, _model: ("low", "medium", "high") if vendor == "xai" else None)
    for partial in ("", "Let me look."):
        assert turn_failure_suffix(partial, OUT_OF_ROOM_ERROR, llm_bawt=turn).endswith(
            f"{OUT_OF_ROOM_ERROR}\n\n{advice}")


def test_the_live_and_the_saved_note_are_told_which_model_ran():
    for path in ("openai_stream.py", "turn_stream_finalize.py"):
        calls = [node for node in ast.walk(ast.parse((Path("src/llm_bawt/service") / path).read_text()))
                 if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "turn_failure_suffix"]
        assert calls and all("llm_bawt" in {keyword.arg for keyword in call.keywords} for call in calls)
