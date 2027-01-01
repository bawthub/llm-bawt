"""Where an open private session's tool steps are held (TASK-5131).

The same tables an ordinary turn's steps go to, in a database that exists only
in this process's memory. ``PrivateHistoryStore`` holds one per session and
lets go of it with the session's messages, which deletes it.
"""

from __future__ import annotations

from sqlalchemy.engine import Engine

#: Set on such a database: a tool's result is held as its preview only, so a
#: large one neither fills the app's memory nor goes to the object store.
PREVIEW_ONLY = "tool_result_previews_only"


def new_tool_engine() -> Engine:
    from sqlalchemy import event
    from sqlalchemy.pool import QueuePool
    from sqlmodel import SQLModel, create_engine

    from .llm_response_store import LlmResponseRecord
    from .tool_call_store import ToolCallRecord, ToolCallResultPayloadRecord
    from .turn_log_schema import TurnLog
    from .worker_lifecycle_store import WorkerLifecycleRecord

    # One connection, lent to one thread at a time: the database is that connection.
    engine = create_engine(
        "sqlite://", poolclass=QueuePool, pool_size=1, max_overflow=0,
        connect_args={"check_same_thread": False}, execution_options={PREVIEW_ONLY: True},
        # An error must not log the statement's values: they are the conversation.
        hide_parameters=True,
    )

    @event.listens_for(engine, "connect")
    def _never_on_disk(connection, _record) -> None:
        connection.execute("PRAGMA temp_store=MEMORY")

    SQLModel.metadata.create_all(engine, tables=[model.__table__ for model in (
        TurnLog, ToolCallRecord, ToolCallResultPayloadRecord, LlmResponseRecord, WorkerLifecycleRecord,
    )])
    return engine
