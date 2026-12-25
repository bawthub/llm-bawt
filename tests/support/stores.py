"""The real stores on an empty in-memory database."""
from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from llm_bawt.ops.store import OpsStore
from llm_bawt.runtime_settings import RuntimeSetting, RuntimeSettingsStore
from tests.ops_tables import create_ops_tables


def memory_engine():
    """One in-memory SQLite database that every thread shares."""
    return create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)


def settings_store() -> RuntimeSettingsStore:
    store = RuntimeSettingsStore.on_engine(memory_engine())
    RuntimeSetting.__table__.create(store.engine)
    return store


def ops_store() -> OpsStore:
    store = OpsStore.on_engine(memory_engine())
    create_ops_tables(store.engine)
    return store
