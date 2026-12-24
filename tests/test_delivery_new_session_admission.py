"""A durable /new delivery names its successor thread before that thread exists."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.service.agent_new_rotation import (
    delivery_new_session_id, prepare_delivery_new_binding,
)


def _llm(row):
    get_session = Mock(return_value=row)
    backend = SimpleNamespace(bot_id="caid", user_id="operator", get_session=get_session)
    return SimpleNamespace(history_manager=SimpleNamespace(_db_backend=backend)), get_session


def _prepare(service, llm, binding):
    request = SimpleNamespace(inter_bot_delivery_id="delivery-first-new", inter_bot_session_policy=None)
    return prepare_delivery_new_binding(
        service, llm, request, bot_id="caid", user_id="operator",
        user_prompt="/new", thread_binding=binding, backend_name="claude-code",
    )


def test_first_delivery_new_uses_absent_successor_without_relaxing_ownership():
    llm, get_session = _llm(None)
    service = SimpleNamespace(_resolve_thread_sdk_key=Mock())
    binding = {"thread_session_id": "outgoing-session"}
    resolved, delivery_id = _prepare(service, llm, binding)
    assert resolved is binding
    assert delivery_id == "delivery-first-new"
    get_session.assert_called_once_with(delivery_new_session_id(delivery_id))
    service._resolve_thread_sdk_key.assert_not_called()


def test_existing_successor_still_rejects_wrong_delivery():
    llm, _ = _llm({
        "id": "present", "bot_id": "caid", "user_id": "operator", "status": "archived",
        "session_metadata": {"rotation_delivery_id": "another-delivery"},
    })
    with pytest.raises(ValueError, match="belongs to another delivery"):
        _prepare(SimpleNamespace(), llm, {"thread_session_id": "outgoing"})
