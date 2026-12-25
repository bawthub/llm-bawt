"""The avatar's animation is the catalog entry closest to the reply, or none."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt.service import animation_classifier as classifier

CATALOG = [SimpleNamespace(name="wave", description="hello"), SimpleNamespace(name="cheer", description=None)]
VECTORS = {"wave. hello": [2.0, 0.0], "cheer": [0.0, 5.0]}


@pytest.fixture
def embed(monkeypatch):
    """Two animations at right angles; the reply's vector is the test's to set."""
    batches = []

    def batch(texts):
        batches.append(texts)
        return [VECTORS.get(text) for text in texts]

    monkeypatch.setattr(classifier, "_CACHE", {})
    monkeypatch.setattr(classifier, "generate_embeddings_batch", batch)
    return SimpleNamespace(batches=batches, reply=lambda vector: monkeypatch.setattr(
        classifier, "generate_embedding", lambda text: vector))


@pytest.mark.parametrize("vector,picked", [
    ([0.9, 0.1], "wave"), ([0.1, 0.9], "cheer"),
    ([-1.0, 0.1], None),  # nothing is close enough
    (None, None),  # no embedding for the reply
])
def test_the_closest_animation_wins_above_the_threshold(embed, vector, picked):
    embed.reply(vector)
    assert classifier.classify_animation("Hi there", CATALOG) == picked


def test_the_catalog_is_embedded_once(embed):
    embed.reply([1.0, 0.0])
    for _ in range(2):
        classifier.classify_animation("Hi there", CATALOG)
    assert len(embed.batches) == 1


def test_a_catalog_that_could_not_be_embedded_is_tried_again(embed):
    embed.reply([1.0, 0.0])
    broken = [*CATALOG, SimpleNamespace(name="unknown", description=None)]
    for _ in range(2):
        assert classifier.classify_animation("Hi there", broken) is None
    assert len(embed.batches) == 2


def test_nothing_to_compare_picks_nothing(embed):
    assert classifier.classify_animation("  ", CATALOG) is None
    assert classifier.classify_animation("Hi there", []) is None
    assert embed.batches == []
