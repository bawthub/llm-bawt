"""The failed-turn marker is one string shared by the live stream and history.

Regression: a Snark turn died on a proxy stall after streaming partial text.
History got the "⚠️ Turn failed" marker, but the live bubble only got a
``service.warning`` sidecar, which the UI ignores when partial text exists — so
the reply just stopped mid-thought until a reload.
"""
from __future__ import annotations

from llm_bawt.service.turn_stream_context import OUT_OF_ROOM_ERROR
from llm_bawt.service.turn_stream_finalize import turn_failure_suffix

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


def test_a_model_that_ran_out_of_room_is_told_as_stopped_with_what_to_change():
    for partial in ("", "Let me look."):
        assert turn_failure_suffix(partial, OUT_OF_ROOM_ERROR).endswith(
            f"{OUT_OF_ROOM_ERROR}\n\n_Lower its Effort under Settings in the chat menu, then try again._")
