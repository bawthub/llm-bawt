"""Status reports memory search from the embed service the app uses (TASK-3824)."""

from types import SimpleNamespace

import httpx
import pytest

import llm_bawt.core.status as status_mod
import llm_bawt.memory.embeddings as embeddings
import llm_bawt.utils.config as config_mod


def _refuse(request):
    raise httpx.ConnectError("refused", request=request)


@pytest.mark.parametrize("handler,expected", [
    (lambda request: httpx.Response(200, json={"ok": True}), True),
    (lambda request: httpx.Response(503, json={"ok": False}), False),  # model not loaded
    (_refuse, False),
])
def test_embeddings_flag_follows_the_embed_service(monkeypatch, handler, expected):
    seen = []

    def record(request):
        seen.append((request.method, request.url.path))
        return handler(request)

    client = httpx.Client(base_url="http://embed.test", transport=httpx.MockTransport(record))
    monkeypatch.setattr(embeddings, "_client", client)
    monkeypatch.setattr(config_mod, "has_database_credentials", lambda config: False)

    info = status_mod._collect_memory_info(SimpleNamespace(), None)

    assert info.embeddings_available is expected
    assert seen == [("GET", "/health")]  # never /embed, which can load the model
