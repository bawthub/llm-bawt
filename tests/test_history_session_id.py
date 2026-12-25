"""TASK-2749: history rows carry the session they are stored in."""

from types import SimpleNamespace

from llm_bawt.service.routes import history_pages as pages
from tests.service_stub import ServiceStub


def test_history_rows_carry_their_stored_session(monkeypatch):
    for name in ("_hydrate_attachments_for_page", "_hydrate_reasoning_for_page", "_hydrate_turn_meta_for_page",
                 "_hydrate_interrupt_anchors_for_page", "hydrate_scheduler_for_page",
                 "hydrate_approver_notices_for_page", "hydrate_resumptions_for_page"):
        monkeypatch.setattr(pages, name, lambda *_a: {})
    monkeypatch.setattr(pages, "_legacy_steer_sources", lambda *_a: {})
    monkeypatch.setattr(pages, "_hydrate_response_audio_for_page", lambda *_a: {})
    monkeypatch.setattr(pages, "_message_author_payload", lambda _m: {"entity_type": "user", "entity_id": "owner"})
    messages = [
        dict(id="a1", role="user", content="in a", timestamp=1, session_id="session-a"),
        dict(id="b1", role="user", content="in b", timestamp=2, session_id="session-b"),
        dict(id="x1", role="assistant", content="unknown", timestamp=3, session_id=None),
        dict(id="x2", role="assistant", content="missing", timestamp=4),
    ]
    result = pages._build_history_response(ServiceStub(config=None), "fixture", messages, messages, 4,
                                          has_older=False, has_newer=False, origin_user_id="owner")
    assert [m.session_id for m in result.messages] == ["session-a", "session-b", None, None]
    assert result.model_dump()["messages"][0]["session_id"] == "session-a"
