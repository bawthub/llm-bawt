"""System attribution reuses a typed bot identity, never a runnable bot."""
from __future__ import annotations

import pytest

from llm_bawt.entity_presentation import EntityPresentationResolver
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.runtime_settings import BotProfileStore
from tests.test_entity_presentation import Engine


def test_presentation_uses_typed_profile_without_runnable_bot():
    engine = Engine()
    engine.bot_rows = []
    engine.profile_rows = [
        {"entity_type": "BOT", "entity_id": "system", "display_name": "System"},
        {"entity_type": "USER", "entity_id": "system", "display_name": "Existing User"},
    ]
    resolved = EntityPresentationResolver(engine).resolve_many([
        AuthorReference.bot("system"), AuthorReference.user("system"),
    ])
    assert resolved[("bot", "system")].display_name == "System"
    assert resolved[("bot", "system")].status == "canonical"
    assert resolved[("user", "system")].display_name == "Existing User"


@pytest.mark.parametrize("slug", ["system", " System ", "*"])
def test_reserved_author_cannot_become_runnable_bot(slug):
    store = object.__new__(BotProfileStore)
    store.engine = object()  # Validation must fail before opening a connection.
    with pytest.raises(ValueError, match="reserved for system actions"):
        store.upsert({"slug": slug, "name": "No inference identity"})
