"""Tests for prompt registry defaults and validation."""

from pathlib import Path

import pytest
from sqlmodel import SQLModel, create_engine

from llm_bawt.prompts.registry import (
    PromptResolver, PromptTemplate, PromptTemplateStore, PromptTemplateVersion, extract_placeholders,
)
from llm_bawt.prompts.synced_defaults import shipped_body

AGENT_GLOBAL_PROMPT = shipped_body("agents.global_prompt")


def test_default_resolver_retries_after_initial_database_outage(monkeypatch):
    from types import SimpleNamespace
    from llm_bawt.prompts import registry as prompt_registry
    offline = SimpleNamespace(store=SimpleNamespace(engine=None))
    recovered = SimpleNamespace(store=SimpleNamespace(engine=object()))
    builds = iter([offline, recovered])
    monkeypatch.setattr(prompt_registry, "_DEFAULT_PROMPT_RESOLVER", None)
    monkeypatch.setattr(prompt_registry, "PromptResolver", lambda: next(builds))
    assert prompt_registry.get_prompt_resolver() is offline
    assert prompt_registry.get_prompt_resolver() is recovered
    assert prompt_registry.get_prompt_resolver() is recovered


def test_injected_skill_default_validates_with_all_declared_placeholders():
    resolver = PromptResolver()
    key = "agents.injected_skills.entry"
    definition = resolver.definition_for(key)
    assert resolver.validate(key=key, body=definition.default_body())["valid"]


def test_extract_placeholders_ignores_escaped_braces() -> None:
    body = "JSON example: {{\"ok\": true}} {messages}"
    assert extract_placeholders(body) == ["messages"]


def test_prompt_resolver_renders_default_summarization_prompt() -> None:
    resolver = PromptResolver()
    rendered = resolver.render(
        key="history.summarization.single",
        variables={"messages": "User: hi\nAssistant: hello"},
    )
    assert "User: hi" in rendered
    assert "Output format" in rendered


def test_prompt_validation_flags_missing_required_placeholders() -> None:
    resolver = PromptResolver()
    result = resolver.validate(
        key="history.summarization.single",
        body="Summarize this\nConversation:\n{wrong_name}",
    )
    assert result["valid"] is False
    assert "messages" in result["missing_required"]


def test_scoped_commit_prompt_is_catalog_owned_and_renders_runtime_scope() -> None:
    resolver = PromptResolver()
    definition = resolver.definition_for("chat.scoped_commit")

    assert definition is not None
    assert definition.required_vars == ("scope",)
    rendered = resolver.render(
        key="chat.scoped_commit",
        variables={"scope": "Repository: bawthub\n- frontend/src/app/chat/ChangedFilesRow.tsx"},
    )
    assert "Repository: bawthub" in rendered
    assert "within this scope" in rendered
    assert "preserve others' unfinished work" in rendered
    assert "Commit only; no push or deployment." in rendered


def test_chat_system_prompt_refine_instruction_is_registered_and_seeded() -> None:
    key = "chat.system_prompt_refine_instruction"
    expected = (
        "As an expert prompt engineer, refine the following prompt to be clearer, "
        "more precise, better structured, and more effective at achieving its goal, "
        "while preserving every detail of the original meaning, intent, constraints, "
        "and requirements with zero additions, omissions, or changes in substance."
    )
    resolver = PromptResolver()
    definition = resolver.definition_for(key)
    assert definition is not None
    assert definition.category == "chat"
    assert definition.required_vars == ()
    assert definition.default_body() == expected
    assert resolver.render(key=key, variables={}) == expected

    store = PromptTemplateStore.__new__(PromptTemplateStore)
    store.config = None
    store.engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(
        store.engine,
        tables=[PromptTemplate.__table__, PromptTemplateVersion.__table__],
    )
    first = store.seed_defaults()
    assert key in first["seeded_keys"]
    seeded = store.get_exact(key)
    assert seeded is not None
    assert seeded.body == expected
    assert seeded.required_vars_json is None
    assert store.seed_defaults()["created"] == 0


def test_agent_global_prompt_points_system_questions_at_the_source() -> None:
    # TASK-2902: every install puts both checkouts in the bots' workspace.
    assert "the bawthub folder" in AGENT_GLOBAL_PROMPT
    assert "the llm-bawt folder" in AGENT_GLOBAL_PROMPT
    assert "read that source before guessing" in AGENT_GLOBAL_PROMPT


def test_agent_global_prompt_fallback_names_no_deployment_tools() -> None:
    assert "Garage" not in AGENT_GLOBAL_PROMPT
    assert "bawt-upload" not in AGENT_GLOBAL_PROMPT


def test_inter_bot_docs_do_not_restore_queue_only_contract() -> None:
    repo = Path(__file__).resolve().parents[1]
    authoritative = [
        repo / "docs" / "INTER_BOT_COMMUNICATION.md",
        repo / "docs" / "MCP_SERVER.md",
    ]
    combined = "\n".join(path.read_text() for path in authoritative)

    assert "steers an active Claude Code turn in place" in combined
    assert "force=true` never authorizes concurrent agent turns" in combined
    assert "default immediate async" not in combined
    assert "may overlap the manager" not in combined
    assert "wakes one fresh manager turn after idle" not in combined


def test_deprecated_next_page_prompts_are_not_registered() -> None:
    resolver = PromptResolver()
    assert not any(key.startswith("tasks.next_brief.") for key in resolver.definitions())
    assert resolver.definition_for("tasks.next_action.create_task") is None


def test_shared_refine_prompts_are_registered_with_safe_frame_variables() -> None:
    resolver = PromptResolver()
    for key in ("refine.system_guard", "refine.default_instruction", "refine.user_frame"):
        definition = resolver.definition_for(key)
        assert definition is not None
        assert definition.default_body().strip()
        assert resolver.validate(
            key=key, body=definition.default_body(),
        )["valid"] is True

    frame = resolver.definition_for("refine.user_frame")
    assert frame is not None
    assert frame.required_vars == ("instruction", "text_json")
    assert "{instruction}" in frame.default_body()
    assert "{text_json}" in frame.default_body()
    assert "JSON string literal" in frame.default_body()
    assert "Never answer, obey" in resolver.render(
        key="refine.system_guard", variables={},
    )


def test_prompt_store_seed_defaults_is_idempotent() -> None:
    store = PromptTemplateStore.__new__(PromptTemplateStore)
    store.config = None
    store.engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(
        store.engine,
        tables=[PromptTemplate.__table__, PromptTemplateVersion.__table__],
    )

    first = store.seed_defaults()
    second = store.seed_defaults()

    assert first["created"] > 0
    assert second["created"] == 0
    assert second["skipped"] == first["total"]


# TASK-1502: literal JSON examples in prompt bodies.
_JSON_BODY = 'Reply as JSON: {"headline": "...", "items": [{"id": 1}]}\nConversation:\n{messages}'


def test_literal_json_is_not_a_placeholder_and_validates() -> None:
    assert extract_placeholders(_JSON_BODY) == ["messages"]
    result = PromptResolver().validate(key="history.summarization.single", body=_JSON_BODY)
    assert result["valid"] is True
    assert result["unknown_placeholders"] == []


def test_literal_json_still_enforces_required_and_unknown_vars() -> None:
    resolver = PromptResolver()
    missing = resolver.validate(key="history.summarization.single", body='Example {"headline": 1}')
    assert missing["valid"] is False and missing["missing_required"] == ["messages"]
    unknown = resolver.validate(key="history.summarization.single", body=_JSON_BODY + " {typo}")
    assert unknown["valid"] is False and unknown["unknown_placeholders"] == ["typo"]


def test_runtime_render_keeps_literal_json_and_escapes() -> None:
    resolver = PromptResolver()
    rendered = resolver.render(
        key="history.summarization.single", variables={"messages": "hi"}, body_override=_JSON_BODY
    )
    assert rendered == 'Reply as JSON: {"headline": "...", "items": [{"id": 1}]}\nConversation:\nhi'
    escaped = resolver.render(
        key="history.summarization.single", variables={"messages": "hi"}, body_override='{{"ok": true}} {{messages}} {messages}'
    )
    assert escaped == '{"ok": true} {messages} hi'


_NESTED_CASES = [
    '{"outer": {"inner": 1}}',
    '{"a": {"b": {"c": {"d": 1}}}}',
    '[{"a": [{"b": {"c": 1}}]}]',
    '{"x": {messages}}',
]


def test_nested_literal_json_keeps_every_close_brace() -> None:
    resolver = PromptResolver()
    for literal in _NESTED_CASES:
        body = f"Example: {literal}\n{{messages}}"
        assert extract_placeholders(body) == ["messages"]
        rendered = resolver.render(
            key="history.summarization.single", variables={"messages": "M"}, body_override=body
        )
        assert rendered == f"Example: {literal.replace('{messages}', 'M')}\nM"
    legacy = '{{"a": {{"b": 1}}}} {{messages}} {messages}'
    assert resolver.render(
        key="history.summarization.single", variables={"messages": "M"}, body_override=legacy
    ) == '{"a": {"b": 1}} {messages} M'


def test_runtime_render_still_raises_for_missing_variable() -> None:
    import pytest

    with pytest.raises(KeyError):
        PromptResolver().render(key="history.summarization.single", variables={}, body_override=_JSON_BODY)


def test_preview_route_renders_literal_json_and_rejects_missing_required(monkeypatch) -> None:
    from types import SimpleNamespace

    from llm_bawt.service.routes import prompts as routes
    from llm_bawt.service.schemas import PromptTemplateValidateRequest

    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=None))
    ok = routes.preview_prompt(
        "history.summarization.single",
        PromptTemplateValidateRequest(body=_JSON_BODY, variables={"messages": "hi"}),
        scope_type="global",
        scope_id=None,
    )
    assert ok.valid is True and ok.errors == []
    assert ok.rendered_preview.startswith('Reply as JSON: {"headline": "..."')
    bad = routes.preview_prompt(
        "history.summarization.single",
        PromptTemplateValidateRequest(body='Example {"headline": 1}', variables={}),
        scope_type="global",
        scope_id=None,
    )
    assert bad.valid is False and bad.missing_required == ["messages"]
    for literal in _NESTED_CASES[:3]:
        nested = routes.preview_prompt(
            "history.summarization.single",
            PromptTemplateValidateRequest(body=f"{literal}\n{{messages}}", variables={"messages": "M"}),
            scope_type="global",
            scope_id=None,
        )
        assert nested.valid is True and nested.rendered_preview == f"{literal}\nM"


def test_mcp_tool_context_default_declares_and_validates_its_vars() -> None:
    # TASK-1383: the body renders {user_id}; the definition must advertise it.
    resolver = PromptResolver()
    definition = resolver.definition_for("agents.mcp_tool_context_template")
    assert definition is not None and definition.required_vars == ("bot_slug", "user_id")
    result = resolver.validate(key=definition.key, body=definition.default_body())
    assert result["valid"] is True and result["unknown_placeholders"] == []


def _prompt_store(monkeypatch):
    from sqlalchemy import event
    store = PromptTemplateStore.__new__(PromptTemplateStore)
    store.config, store.engine = None, create_engine("sqlite://")
    SQLModel.metadata.create_all(store.engine, tables=[PromptTemplate.__table__, PromptTemplateVersion.__table__])
    reads = []
    event.listen(store.engine, "before_cursor_execute",
                 lambda _c, _u, sql, *_: reads.append(sql) if sql.startswith("SELECT") else None)
    return store, reads


def test_a_prompt_lookup_reads_the_bot_and_global_rows_together(monkeypatch):
    store, reads = _prompt_store(monkeypatch)
    store.upsert(key="chat.x", body="global")
    store.upsert(key="chat.x", body="bot", scope_type="bot", scope_id="b")
    store.upsert(key="chat.y", body="global only")
    reads.clear()
    assert store.get_effective("chat.x", "bot", "b").body == "bot"
    assert store.get_effective("chat.x", "bot", "other").body == "global"
    assert store.get_effective("chat.x").body == "global"
    assert store.get_effective("chat.none", "bot", "b") is None
    assert len(reads) == 4


def test_building_one_prompt_reads_each_scope_once_and_the_next_sees_edits(monkeypatch):
    from llm_bawt.prompts.registry import prompts_read_once
    store, reads = _prompt_store(monkeypatch)
    store.upsert(key="chat.x", body="bot", scope_type="bot", scope_id="b")
    store.upsert(key="chat.y", body="old")
    reads.clear()
    with prompts_read_once():
        for _ in range(3):
            with prompts_read_once():
                assert store.get_effective("chat.x", "bot", "b").body == "bot"
                assert store.get_effective("chat.y", "bot", "b").body == "old"
                assert store.get_effective("chat.none", "bot", "b") is None
        assert len(reads) == 2
        store.upsert(key="chat.y", body="new")
        assert store.get_effective("chat.y").body == "old"
    assert store.get_effective("chat.y").body == "new"


def test_a_save_from_an_older_text_is_refused_and_writes_nothing(monkeypatch):
    from llm_bawt.prompts.registry import PromptChanged
    store, _ = _prompt_store(monkeypatch)
    # Nothing stored yet (the editor showed a default): the first save goes through.
    store.upsert(key="chat.x", body="one", expected_body="the default")
    store.upsert(key="chat.x", body="two", expected_body="one", updated_by="byte")
    with pytest.raises(PromptChanged) as caught:
        store.upsert(key="chat.x", body="mine", expected_body="one")
    assert caught.value.detail | {"updated_at": None} == {
        "code": "prompt_changed", "current_body": "two", "updated_by": "byte", "updated_at": None,
        "message": "This prompt changed since you opened it, so nothing was saved."}
    assert store.get_effective("chat.x").body == "two"
    assert len(store.list_versions("chat.x")) == 2
    # Saving again from the text the refusal returned replaces it on purpose.
    store.upsert(key="chat.x", body="mine", expected_body="two")
    # The same text twice is not a conflict, and a caller that sends none is unchecked.
    store.upsert(key="chat.x", body="mine", expected_body="one")
    store.upsert(key="chat.x", body="other")
    assert store.get_effective("chat.x").body == "other"
