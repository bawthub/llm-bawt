"""TASK-3174: the session list omits internal bookkeeping metadata."""

from llm_bawt.service.routes.sessions import _to_info, _to_list_info


def _row():
    return {
        "id": "s1", "bot_id": "sample-bot", "status": "active",
        "session_metadata": {
            "title": "Hello", "forked_from": None, "private": True,
            "continuity": {"payload": "x" * 5000}, "context_stats": {"n": 1},
            "system_prompt_pin": "p", "working_memory": [1],
        },
    }


def test_list_info_drops_internal_metadata_keys():
    meta = _to_list_info(_row()).session_metadata
    assert meta["title"] == "Hello" and meta["private"] is True
    for key in ("continuity", "context_stats", "system_prompt_pin", "working_memory"):
        assert key not in meta


def test_single_session_info_keeps_full_metadata():
    assert "continuity" in _to_info(_row()).session_metadata


def test_session_updated_event_carries_the_row():
    from llm_bawt.sessions.session_events import session_updated_event

    event = session_updated_event("sample-bot", "sample-user", {"id": "s1", "status": "deleted"})
    assert event["_type"] == "session_updated"
    assert event["bot_id"] == "sample-bot" and event["user_id"] == "sample-user"
    assert event["session"] == {"id": "s1", "status": "deleted"}
