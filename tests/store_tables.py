"""Tables built from the row models, for tests that don't run the migrations."""

from __future__ import annotations

from sqlmodel import SQLModel

from llm_bawt import content_provenance, system_events
from llm_bawt.bawthub_auth import secret_store
from llm_bawt.integrations import home_audio_store, notify_store
from llm_bawt.playground.store import metadata as playground_metadata
from llm_bawt.prompt_registry import PromptTemplate, PromptTemplateVersion

STORES = (system_events, content_provenance, secret_store, notify_store, home_audio_store)


def create_store_tables(engine):
    """Create them on ``engine`` and return it."""
    for metadata in (*(store._metadata for store in STORES), playground_metadata):
        metadata.create_all(engine)
    SQLModel.metadata.create_all(engine, tables=[PromptTemplate.__table__, PromptTemplateVersion.__table__])
    return engine
