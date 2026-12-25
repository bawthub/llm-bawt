"""Turn rows and their durable ending, driven step by step."""
from __future__ import annotations

from datetime import datetime, timezone
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock
import uuid
import pytest
from sqlalchemy import create_engine, select, text, update
from sqlalchemy.pool import StaticPool
from sqlmodel import Session
from agent_bridge.terminal_publish import TerminalPublishResult, TerminalPublishStatus
from llm_bawt.sessions.turn_log_schema import TurnLog
from llm_bawt.service.turn_terminal_protocol import (
    FollowerLease, TurnTerminalProtocol, protocol_insert_fields,
)

ACK = TerminalPublishResult(TerminalPublishStatus.PUBLISHED, "100-0")
EXPIRED = TerminalPublishResult(TerminalPublishStatus.EXPIRED, None)


def insert_turn(engine, *, legacy=False, expired_owner=True, unbound=False, **overrides):
    values = dict(
        id=f"turn-{uuid.uuid4().hex}", status="streaming", bot_id="test-terminal",
        user_id="test-user", response_text="", model="test-model", stream=True,
    )
    with Session(engine) as session:
        if not legacy:
            values.update(protocol_insert_fields(
                connection=session.connection(),
                assistant_message_id=str(uuid.uuid4()),
                history_session_id=None if unbound else str(uuid.uuid4()),
            ))
            if expired_owner:
                # Most tests start with a crashed follower whose lease expired.
                values["follower_lease_until"] = datetime(2000, 1, 1, tzinfo=timezone.utc)
        values.update(overrides)
        row = TurnLog(**values)
        session.add(row)
        session.commit()
    return values["id"]


def start_run(engine, turn_id, **values):
    """Turn a reserved or hand-made row into the running one its worker would own."""
    with engine.begin() as connection:
        row = connection.execute(select(
            TurnLog.assistant_message_id, TurnLog.history_session_id).where(TurnLog.id == turn_id)).one()
        connection.execute(update(TurnLog).where(TurnLog.id == turn_id).values({
            "status": "streaming", **protocol_insert_fields(
                connection=connection,
                assistant_message_id=row.assistant_message_id or str(uuid.uuid4()),
                history_session_id=row.history_session_id or str(uuid.uuid4()),
            ), **values,
        }))
    return current_lease(engine, turn_id)


def current_lease(engine, turn_id):
    """The lease the turn's current follower holds."""
    row = read(engine, turn_id)
    return FollowerLease(row.id, row.follower_owner, row.follower_lease_until, row.assistant_message_id)


def publishing(store):
    """An ending for *store* that waits for Redis, as one with a Redis configured does."""
    store, config = copy.copy(store), getattr(store, "config", None)
    redis = {"REDIS_URL": "redis://fixture-unused"}
    store.config = config.model_copy(update=redis) if hasattr(config, "model_copy") else SimpleNamespace(**redis)
    return TurnTerminalProtocol(store)


def end_turn(store, turn_id, *, status="ok", end_reason="stop", **candidate):
    """End an open turn on *store* the way its worker does; False if it had already ended."""
    ending = TurnTerminalProtocol(store)
    if (row := read(store.engine, turn_id)) is not None and row.ended_at is None and (
            row.terminal_protocol_state in (None, "binding")):
        start_run(store.engine, turn_id, status=row.status)
    return ending._commit(turn_id, lease=None, status=status, end_reason=end_reason, **candidate).won


def read(engine, turn_id):
    with Session(engine) as session:
        return session.get(TurnLog, turn_id)


def expire(engine, turn_id, **extra):
    with engine.begin() as connection:
        connection.execute(update(TurnLog).where(TurnLog.id == turn_id).values(
            follower_lease_until=datetime(2000, 1, 1, tzinfo=timezone.utc), **extra,
        ))


@pytest.fixture
def protocol(monkeypatch):
    # One shared connection: Stop's DB reads run via asyncio.to_thread, and a
    # plain in-memory sqlite engine gives each worker thread an empty database.
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool,
    )
    TurnLog.__table__.create(engine)
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE sessions (id TEXT PRIMARY KEY, bot_id TEXT, user_id TEXT, status TEXT)"
        ))
    effects = Mock()
    monkeypatch.setattr(
        "llm_bawt.service.turn_terminal_effects.record_terminal_effects", effects,
    )
    monkeypatch.setattr(
        "llm_bawt.service.usage.balance.balance_update_for_turn",
        lambda *args, **kwargs: {"frozen": "balance-after-charge"},
    )
    store = SimpleNamespace(engine=engine, _encode_token_usage=lambda usage, model: json.dumps(usage))
    result = TurnTerminalProtocol(store)
    result.effects = effects
    yield result
    engine.dispose()


def add_session(protocol, *, bot="test-terminal", user="test-user", status="active"):
    session_id = str(uuid.uuid4())
    with protocol.engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO sessions (id, bot_id, user_id, status) VALUES (:id,:bot,:user,:status)"
        ), {"id": session_id, "bot": bot, "user": user, "status": status})
    return session_id
