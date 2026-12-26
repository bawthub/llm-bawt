"""TASK-3497 lite mode on /v1/ws: unfocused bots lose only heavy transcript frames."""

from __future__ import annotations

from llm_bawt.service.routes.event_stream import (
    CURSOR_CHECKPOINT_TYPE,
    LITE_DROPPED_TYPES,
    LiteFilter,
    lite_watermarks,
)

S_B = "events:b:u"
S_A = "events:a:u"


def test_disabled_filter_passes_everything():
    f = LiteFilter(None)
    assert not f.drops({"_type": "text_delta", "bot_id": "b"}, [S_B, "1-0"])
    assert f.flush() == []


def test_drops_only_heavy_frames_of_unfocused_bots():
    f = LiteFilter(["a"])
    assert f.drops({"_type": "text_delta", "bot_id": "b"}, [S_B, "1-0"])
    assert not f.drops({"_type": "text_delta", "bot_id": "a"}, [S_A, "1-0"])
    for kept in ("turn_start", "turn_complete", "tool_approval_required", "inter_bot_delivery",
                 "question_answered", "ui_navigate", "changed_files_changed", "session_updated"):
        assert kept not in LITE_DROPPED_TYPES
        assert not f.drops({"_type": kept, "bot_id": "b"}, [S_B, "2-0"])


def test_checkpoint_precedes_next_frame_on_same_stream_only():
    f = LiteFilter(["a"])
    f.drops({"_type": "text_delta", "bot_id": "b"}, [S_B, "1-0"])
    f.drops({"_type": "tool_event", "bot_id": "b"}, [S_B, "2-0"])
    assert f.checkpoint_before([S_A, "3-0"]) is None
    assert f.checkpoint_before([S_B, "4-0"]) == {
        "_type": CURSOR_CHECKPOINT_TYPE, "bot_id": "b", "cursor": [S_B, "2-0"]}
    assert f.checkpoint_before([S_B, "5-0"]) is None


def test_idle_heartbeat_flushes_owed_checkpoints():
    f = LiteFilter([])
    f.drops({"_type": "text_delta", "bot_id": "b"}, [S_B, "7-0"])
    assert f.flush() == [{"_type": CURSOR_CHECKPOINT_TYPE, "bot_id": "b", "cursor": [S_B, "7-0"]}]
    assert f.flush() == []


def test_watermarks_cover_silent_focused_streams_only():
    positions = {S_A: "0-0", S_B: "9-1", "config:global": "3-0"}
    assert lite_watermarks(positions, ["a"], "u") == {S_A: "0-0"}
