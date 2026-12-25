"""Stand-ins for ``MemoryStorage`` that keep its real shape."""

from __future__ import annotations

from types import SimpleNamespace

from llm_bawt.memory.storage import MemoryStorage
from llm_bawt.utils.config import Config


def storage_stub(**methods) -> SimpleNamespace:
    """A fake whose given methods answer on the storage and on each of its parts."""
    fake = SimpleNamespace(**methods)
    fake.admin = fake.search = fake.sessions = fake
    return fake


def unconnected_storage(engine=None) -> MemoryStorage:
    """The real storage with no database but the ``engine`` given."""
    storage = MemoryStorage(Config(_env_file=None, POSTGRES_PASSWORD=""))
    storage.engine = engine
    return storage
