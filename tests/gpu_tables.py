"""The GPU handoff ledger for tests whose database no migration has run on."""

from __future__ import annotations

from llm_bawt.media.gpu_handoff_store import GpuHandoffStore, _metadata


def gpu_handoff_store(engine) -> GpuHandoffStore:
    _metadata.create_all(engine)
    return GpuHandoffStore(engine)
