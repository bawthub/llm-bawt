"""TASK-2942: ``secret_request`` answers with a name and dates, never a value.

TASK-3871: so does ``secret_show``.
"""
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from llm_bawt import task_turn_context
from llm_bawt.bawthub_auth.secret_store import BawtHubAuthSecretStore
from llm_bawt.mcp_server import secret_tools as tool
from llm_bawt.mcp_server.task_association import (
    reset_current_task_turn_capability,
    set_current_task_turn_capability,
)
from llm_bawt.service.providers import crypto
from tests.store_tables import create_store_tables


@pytest.fixture
def engine(monkeypatch):
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(task_turn_context, "_get_fernet", lambda: fernet)
    monkeypatch.setattr(crypto, "_get_fernet", lambda: fernet)
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    yield create_store_tables(engine)
    engine.dispose()


def mint_turn():
    return task_turn_context.mint_for_agent_turn(
        backend="claude-code", session_id=str(uuid4()), turn_id="turn-" + uuid4().hex,
        trigger_message_id=str(uuid4()), bot_id="fresh-bot", user_id="fixture-owner",
    )


async def _call(capability, name="api-key"):
    binding = set_current_task_turn_capability(capability)
    try:
        return await tool.secret_request(name=name, purpose="Fixture service", expires="1d")
    finally:
        reset_current_task_turn_capability(binding)


@pytest.mark.asyncio
async def test_requires_signed_turn(engine, monkeypatch):
    factory = Mock(return_value=engine)
    monkeypatch.setattr(tool, "get_shared_engine", factory)
    for capability in (None, "invalid"):
        assert (await _call(capability)).status == "unauthorized"
    factory.assert_not_called()


@pytest.mark.asyncio
async def test_reports_name_and_stored_state_never_value(engine, monkeypatch):
    monkeypatch.setattr(tool, "get_shared_engine", Mock(return_value=engine))
    turn = mint_turn()

    result = await _call(turn)
    assert result.status == "requested" and result.already_stored is False
    assert result.read_with == "bawt-secret api-key"

    expires = datetime.now(UTC) + timedelta(hours=1)
    BawtHubAuthSecretStore(engine).put("bot/api-key", "fixture-value-xyz", expires)
    result = await _call(turn)
    assert result.already_stored is True and result.expires_at
    assert "fixture-value-xyz" not in result.model_dump_json()

    assert (await _call(turn, name="Bad Name")).status == "invalid_name"


@pytest.mark.asyncio
async def test_show_reports_name_and_expiry_never_value(engine, monkeypatch):
    monkeypatch.setattr(tool, "get_shared_engine", Mock(return_value=engine))

    async def show(capability, name="api-key"):
        binding = set_current_task_turn_capability(capability)
        try:
            return await tool.secret_show(name=name, label="Fixture service", username="example-user")
        finally:
            reset_current_task_turn_capability(binding)

    turn = mint_turn()
    assert (await show(None)).status == "unauthorized"
    assert (await show(turn, "Bad Name")).status == "invalid_name"
    assert (await show(turn)).status == "not_stored"
    BawtHubAuthSecretStore(engine).put("bot/api-key", "fixture-value-xyz", datetime.now(UTC) + timedelta(hours=1))
    result = await show(turn)
    assert result.status == "shown" and result.expires_at
    assert "fixture-value-xyz" not in result.model_dump_json()
