"""TASK-3005: upload GET routes must not run their sync DB/blob I/O on the event loop."""
import inspect

from llm_bawt.service.routes import uploads


def test_variant_routes_are_sync_so_fastapi_threads_them():
    for fn in (uploads.get_original, uploads.get_thumb, uploads.get_preview):
        assert not inspect.iscoroutinefunction(fn), fn.__name__
