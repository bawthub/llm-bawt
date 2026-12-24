"""TASK-3471: a turn that ends in error or timeout logs bot, model and reason once."""

from __future__ import annotations

import logging
import uuid

import pytest
from sqlalchemy import text

from llm_bawt.service.turn_logs import TurnLogStore
from tests.pg_isolation import require_test_db_config
from tests.test_turn_terminal_protocol import end_turn

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def store():
    store = TurnLogStore(require_test_db_config())
    ids: list[str] = []
    yield store, ids
    with store.engine.begin() as conn:
        for turn_id in ids:
            conn.execute(text("DELETE FROM turn_logs WHERE id = :id"), {"id": turn_id})


def _open(store, ids):
    turn_id = f"turn-{uuid.uuid4().hex}"
    ids.append(turn_id)
    store.save_turn(
        turn_id=turn_id, request_id=None, path="/v1/chat/completions", stream=True,
        model="fixture-model", bot_id="fixture-bot", user_id="fixture-user",
        status="streaming", latency_ms=None, user_prompt="hi", request_payload=None,
        response_text="", tool_calls=None, assistant_message_id=str(uuid.uuid4()),
    )
    return turn_id


def _failure_lines(caplog, turn_id):
    return [r for r in caplog.records
            if r.name == "llm_bawt.service.turn_terminal_protocol" and r.levelno == logging.WARNING
            and turn_id in r.getMessage()]


def test_error_turn_logs_bot_model_and_reason_once(store, caplog):
    s, ids = store
    turn_id = _open(s, ids)
    with caplog.at_level(logging.WARNING, logger="llm_bawt.service.turn_terminal_protocol"):
        end_turn(s, turn_id, status="error", end_reason="upstream_error",
                      error_text="Error code: 400 - not a valid model ID")
        end_turn(s, turn_id, status="error", end_reason="error", error_text="late duplicate")
    lines = _failure_lines(caplog, turn_id)
    assert len(lines) == 1
    message = lines[0].getMessage()
    for part in ("bot=fixture-bot", "model=fixture-model", "error/upstream_error",
                 "not a valid model ID"):
        assert part in message


def test_successful_turn_logs_no_failure(store, caplog):
    s, ids = store
    turn_id = _open(s, ids)
    with caplog.at_level(logging.WARNING, logger="llm_bawt.service.turn_terminal_protocol"):
        end_turn(s, turn_id, status="ok", end_reason="stop")
    assert not _failure_lines(caplog, turn_id)
