"""A picture and video model library without a database."""

from __future__ import annotations

import pytest

from llm_bawt.media.models import MediaModel, MediaModelStore


def model(row_id: int, kind: str, provider: str, model_id: str, **facts) -> MediaModel:
    return MediaModel(id=row_id, kind=kind, provider=provider, model_id=model_id,
                      display_name=facts.pop("display_name", model_id), **facts)


STOCK = (
    model(1, "image", "grok", "grok-pictures"),
    model(2, "image", "openai", "openai-pictures"),
    model(3, "video", "grok", "grok-clips"),
    model(4, "video", "local-video", "wan2.2-ti2v-5b"),
)


class Library(MediaModelStore):
    def __init__(self, *rows: MediaModel):
        self._rows = list(rows)

    def rows(self, *, provider=None, added_only=True, conn=None):
        return [m for m in self._rows if provider in (None, m.provider) and (m.added or not added_only)]


@pytest.fixture
def stock_library(monkeypatch):
    """Everything that opens the library finds STOCK."""
    monkeypatch.setattr(MediaModelStore, "__init__", lambda self, config=None: None)
    monkeypatch.setattr(MediaModelStore, "rows", Library(*STOCK).rows)
    return STOCK
