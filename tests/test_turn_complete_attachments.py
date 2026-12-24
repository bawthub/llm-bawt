"""Regression coverage for live turn_complete screenshot attachments."""

from __future__ import annotations

from types import SimpleNamespace

from llm_bawt.service.turn_stream_finalize import TurnStreamFinalizer
from llm_bawt.service.turn_stream_worker import TurnStreamWorker


def test_worker_passes_attachment_enricher_to_terminal_coordinator() -> None:
    """The worker captures its mixin helper before rebinding ``self`` to the service."""
    import inspect

    wrapper = inspect.getsource(TurnStreamWorker._stream_to_queue)
    assert "return self._stream_to_queue_with_context()" in wrapper
    source = inspect.getsource(TurnStreamWorker._stream_to_queue_with_context)
    assert "_enrich_attachment_refs = self._enrich_attachment_refs" in source
    assert "TurnStreamFinalizer(" in source
    assert "enrich_attachment_refs=_enrich_attachment_refs" in source


def test_finalizer_uses_injected_attachment_enricher() -> None:
    calls: list[list[dict]] = []
    ctx = SimpleNamespace(agent_attachments_holder=[])
    finalizer = TurnStreamFinalizer(
        ctx,
        enrich_attachment_refs=lambda refs: calls.append(refs) or refs,
    )
    refs = [{"asset_id": "ma_test", "kind": "image"}]

    assert finalizer._enrich_attachment_refs(refs) == refs
    assert calls == [refs]
