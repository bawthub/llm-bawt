"""TASK-1622: scope prompts to the summarized bot, not the global job client.

All rows and calls here are disposable, in-memory fixtures, never live bots.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlmodel import SQLModel, create_engine

from llm_bawt.memory.summarization import (
    Session,
    is_summary_low_quality,
    summarize_session_with_client,
)
from llm_bawt.memory.summarization_batch import summarize_sessions_with_client
from llm_bawt.prompts.text import prompt_text
from llm_bawt.prompts.registry import (
    PromptResolver, PromptTemplate, PromptTemplateStore, PromptTemplateVersion,
)
from llm_bawt.service.routes import prompts
from llm_bawt.service.schemas import PromptTemplateUpsertRequest
from llm_bawt.memory.context_selection import compact_summary


@pytest.fixture
def resolver(monkeypatch):
    store = PromptTemplateStore.__new__(PromptTemplateStore)
    store.engine = create_engine("sqlite://")
    store.config = None
    SQLModel.metadata.create_all(
        store.engine, tables=[PromptTemplate.__table__, PromptTemplateVersion.__table__],
    )
    result = PromptResolver.__new__(PromptResolver)
    result.store = store
    result.config = None
    monkeypatch.setattr("llm_bawt.prompts.registry.get_prompt_resolver", lambda *_config: result)
    monkeypatch.setattr(prompts, "PromptResolver", lambda cfg: result)
    monkeypatch.setattr(prompts, "get_service", lambda: SimpleNamespace(config=None))
    yield result
    store.engine.dispose()


def session():
    return Session(
        session_id="fixture-thread", start_timestamp=1, end_timestamp=2,
        messages=[{"role": "user", "content": "Keep API config and TASK-1234.", "timestamp": 1}],
        message_ids=["fixture-message"],
    )


def seed(resolver):
    for key, suffix in (
        ("history.summarization.single", "{messages}"),
        ("history.summarization.batch", "{sessions_blob}"),
        ("history.summarization.system", ""),
        ("history.summarization.batch.system", ""),
    ):
        for scope_type, scope_id, label in (("global", "*", "GLOBAL"), ("bot", "scoped-bot", "BOT")):
            resolver.store.upsert(
                key=key, body=f"{label}:{key} {suffix}", scope_type=scope_type,
                scope_id=scope_id, updated_by="fixture-author",
            )


@pytest.mark.parametrize("bot_id,label", [("scoped-bot", "BOT"), ("other-bot", "GLOBAL"), (None, "GLOBAL")])
def test_single_summary_and_system_use_bot_scope_with_global_fallback(resolver, bot_id, label):
    seed(resolver)
    client = MagicMock()
    client.query.return_value = "Summary: retained API config."
    assert summarize_session_with_client(session(), client, bot_id=bot_id)
    sent = client.query.call_args.kwargs["messages"]
    system, user = sent[0].content, sent[1].content
    assert system.startswith(f"{label}:history.summarization.system")
    assert user.startswith(f"{label}:history.summarization.single")
    assert "Keep API config and TASK-1234." in user


@pytest.mark.parametrize("content", [
    "Summary: Fixed KeyError: missing session after a configuration change.",
    "Error: model unavailable, the user's subject; the setting was changed.",
])
def test_a_summary_about_an_error_is_kept(resolver, content):
    seed(resolver)
    client = MagicMock()
    client.query.return_value = content
    assert summarize_session_with_client(session(), client) == content


@pytest.mark.parametrize("bot_id,label", [("scoped-bot", "BOT"), ("other-bot", "GLOBAL")])
def test_batch_uses_bot_scope(resolver, bot_id, label):
    seed(resolver)
    client = MagicMock()
    client.query.return_value = '{"summaries":[{"session_index":1,"summary":"Retain API config for TASK-1234."}]}'
    config = SimpleNamespace(get_model_max_tokens=lambda alias: 4096)
    assert summarize_sessions_with_client(
        [session()], client, config, bot_id=bot_id, model_alias="fixture-model", max_prompt_tokens=20000,
    ) == {1: "Summary: Retain API config for TASK-1234."}
    sent = client.query.call_args.kwargs["messages"]
    assert sent[0].content.startswith(f"{label}:history.summarization.batch.system")
    assert sent[1].content.startswith(f"{label}:history.summarization.batch")
    assert "Keep API config and TASK-1234." in sent[1].content


def test_batch_drops_vague_and_out_of_range_items_and_retries_non_json(resolver):
    client = MagicMock()
    client.query.side_effect = ["not json", (
        '{"summaries":[{"session_index":1,"summary":"Hi."},{"session_index":9,"summary":"Nobody asked."},'
        '{"session_index":2,"summary":"Retain API config for TASK-1234.","cross_session_links":"Session 1"}]}')]
    result = summarize_sessions_with_client(
        [session(), session()], client, SimpleNamespace(get_model_max_tokens=lambda alias: 4096),
        bot_id="scoped-bot", model_alias="fixture-model", max_prompt_tokens=20000)
    assert list(result) == [2]
    assert "Cross-session links: Session 1" in result[2]
    first, retry = client.query.call_args_list
    assert "response_format" in first.kwargs and "response_format" not in retry.kwargs


@pytest.mark.parametrize("count,model_max,expected", [(1, 4096, 900), (3, 4096, 1920), (5, 2000, 2000)])
def test_batch_reply_limit_grows_with_sessions_up_to_the_models_own(resolver, count, model_max, expected):
    client = MagicMock()
    client.query.return_value = ""
    summarize_sessions_with_client(
        [session()] * count, client, SimpleNamespace(get_model_max_tokens=lambda alias: model_max),
        bot_id="scoped-bot", model_alias="fixture-model", max_prompt_tokens=20000)
    assert client.query.call_args.kwargs["max_tokens"] == expected


def test_scoped_listing_author_versions_and_reset_leave_global_untouched(resolver):
    key = "history.summarization.single"
    seed(resolver)
    global_before = resolver.store.get_exact(key).body
    assert prompts.list_prompt_overrides("no-such-key").prompts == []
    overrides = prompts.list_prompt_overrides(key)
    assert [(p.key, p.scope_id, p.updated_by) for p in overrides.prompts] == [
        (key, "scoped-bot", "fixture-author"),
    ]
    assert "body" not in overrides.prompts[0].model_dump()
    index = prompts.list_prompts_index(
        category=None, scope_type="bot", scope_id="scoped-bot", include_defaults=False,
    )
    assert len(index.prompts) == 4
    assert all(p.scope_type == "bot" and p.scope_id == "scoped-bot" for p in index.prompts)
    saved = prompts.upsert_prompt(key, PromptTemplateUpsertRequest(
        body="Edited {messages}", scope_type="bot", scope_id="scoped-bot", updated_by="second-author",
    ))
    assert saved.updated_by == "second-author"
    assert len(resolver.store.list_versions(key, "bot", "scoped-bot")) == 2
    reset = prompts.reset_prompt(key, scope_type="bot", scope_id="scoped-bot")
    assert reset.scope_type == "global" and reset.body == global_before
    assert prompts.list_prompt_overrides(key).prompts == []
    assert resolver.store.get_exact(key).body == global_before
    assert len(resolver.store.list_versions(key)) == 1
    assert len(resolver.store.list_versions(key, "bot", "scoped-bot")) == 2


@pytest.mark.parametrize("key,expected", [
    ("history.summarization.system", "You are a helpful assistant that summarizes conversations concisely."),
    ("history.summarization.batch.system", "You are a helpful assistant that summarizes conversations with strict JSON output."),
])
def test_registered_system_defaults_preserve_previous_bytes(resolver, key, expected):
    assert prompt_text(key, "unconfigured-bot", {}) == expected


@pytest.mark.parametrize("marker", ["N/A", "None", "None stated", "not applicable", "Not stated.", " - N/A"])
@pytest.mark.parametrize("multiline", [False, True])
def test_context_compaction_drops_only_optional_placeholder_sections(marker, multiline):
    sep = "\n" if multiline else " "
    text = "Summary: Keep the API config.\n" + "\n".join(
        f"{label}:{sep}{marker}" for label in ("Key Details", "Intent", "Tone", "Open Loops")
    )
    assert compact_summary(text) == "Keep the API config."
    assert compact_summary(text, enabled=False) == text


def test_compaction_keeps_concrete_none_statements_and_metadata():
    text = (
        "[HISTORICAL SUMMARY]\nOn 2026-10-28\nSummary: Updated the API config.\n"
        "Key Details: None of the 12 tests failed.\nIntent: Keep the old default.\n"
        "Open Loops: None of the clients have deployed the new config."
    )
    result = compact_summary(text)
    assert "On 2026-10-28" in result
    assert "Details: None of the 12 tests failed." in result
    assert "Intent: Keep the old default." in result
    assert "Open: None of the clients have deployed the new config." in result


def test_quality_check_does_not_require_optional_filler_sections():
    text = (
        "Summary: TASK-1234 API config was updated and reviewed; the default model remains unchanged. "
        "The next session should preserve the scoped prompt and wait for the deployment callback.\n"
        "Key Details: Owner approved commit abc1234 after 42 tests passed. The config path 'service/config.py' "
        "now accepts per-bot prompt scope, while clients without overrides retain the global default body."
    )
    assert not is_summary_low_quality(text)
    assert not is_summary_low_quality(text.replace("reviewed", "reviewed after testing the misc playful bits"))
    assert is_summary_low_quality("Summary: Various things were discussed.")
