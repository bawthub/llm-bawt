"""Bounded regressions for TASK-2280; no live state or credentials."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt import bots, runtime_settings
from llm_bawt.utils import speech_text


def configured_store(monkeypatch, store):
    monkeypatch.setattr("llm_bawt.utils.config.has_database_credentials", lambda _: True)
    monkeypatch.setattr(runtime_settings, "BotProfileStore", lambda _: store)


def test_registry_reload_does_not_dispose_shared_engine(monkeypatch):
    engine = SimpleNamespace(dispose=Mock())
    store = SimpleNamespace(engine=engine, list_all=lambda: [], init_error=None)
    configured_store(monkeypatch, store)
    monkeypatch.setattr(bots, "_load_bot_tags", lambda _: {})
    assert bots._load_db_bot_profiles() == {}
    engine.dispose.assert_not_called()


@pytest.mark.parametrize("raw,expected", [
    ("Compute 2 * 3 = 6, then 6 * 4 = 24.", "Compute 2 * 3 = 6, then 6 * 4 = 24."),
    ("std::vector and std::map", "std::vector and std::map"),
    ("*smiles warmly* Hello ::waves::", "Hello"),
    ("*line one\nline two*", "*line one\nline two*"),
])
def test_emote_removal_preserves_ordinary_text(raw, expected):
    assert speech_text.strip_emotes(raw) == expected


def test_purge_evicts_actual_partition_caches(monkeypatch):
    from llm_bawt.bot_purge_execute import evict_partition_caches
    from llm_bawt.memory import message_store
    messages = {"messages_p_fixtureagent": object(), "messages_p_other": object()}
    forgotten = {"forgotten_messages_p_fixtureagent": object()}
    monkeypatch.setattr(message_store, "_message_table_cache", messages)
    monkeypatch.setattr(message_store, "_forgotten_table_cache", forgotten)
    evict_partition_caches("fixture-agent")
    assert set(messages) == {"messages_p_other"}
    assert forgotten == {}


@pytest.mark.parametrize("key,bot,global_value,expected,source", [
    ("inbox_batch", None, None, True, "code_default"),
    ("inbox_batch", False, True, False, "bot_override"),
    ("history_max_age_hours", None, 20, 20, "global_override"),
    ("history_max_age_hours", 0, 20, 0, "bot_override"),
])
def test_null_runtime_override_is_absent_not_a_value(key, bot, global_value, expected, source):
    resolver = runtime_settings.RuntimeSettingsResolver.__new__(runtime_settings.RuntimeSettingsResolver)
    resolver.config = SimpleNamespace()
    resolver._bot_cache = {key: bot}
    resolver._global_cache = {key: global_value}
    resolver._refresh_cache_if_needed = lambda: None
    assert resolver.resolve_with_source(key) == (expected, source)
