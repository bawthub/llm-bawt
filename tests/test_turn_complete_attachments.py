"""A reply's screenshots reach open windows as finished links, not bare ids."""

from __future__ import annotations

from llm_bawt.service.turn_stream_worker import TurnStreamWorker
from tests.support.turn_context import running_turn, stream_worker, turn_log_store


def test_the_ending_carries_the_workers_enriched_attachments(monkeypatch, tmp_path) -> None:
    store = turn_log_store(tmp_path / "turns.db")
    owner = running_turn(store)

    def stream(*_args, **_kwargs):
        ctx.progress.attachments.append({"asset_id": "ma_test", "kind": "image"})
        yield "Here it is"

    monkeypatch.setattr(TurnStreamWorker, "_enrich_attachment_refs",
                        lambda self, refs: [{**ref, "url": "/media/ma_test"} for ref in refs])
    worker, ctx, _chunks, events = stream_worker(store, monkeypatch, stream, owner)
    worker._stream_to_queue()

    [ending] = [event for event in events if event.get("_type") == "turn_complete"]
    assert ending["attachments"] == [{"asset_id": "ma_test", "kind": "image", "url": "/media/ma_test"}]
