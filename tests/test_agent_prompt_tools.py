"""Regression coverage for native-agent tool prompt ownership (TASK-633)."""

from types import SimpleNamespace

import pytest

from llm_bawt.core.base import BaseLLMBawt
from llm_bawt.core.prompt_builder import PromptBuilder, SectionPosition
from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.utils.config import Config


LEGACY_PROMPT_MARKERS = (
    "Use this EXACT format for tool calls",
    "<tool_call>",
    "Call ONE tool at a time",
    "### Tool Selection:",
    "### Self-Development",
)


class _PromptProbe:
    """Minimal object that exercises BaseLLMBawt's real manifest walker."""

    _prompt_bot_type = BaseLLMBawt._prompt_bot_type
    _walk_manifest = BaseLLMBawt._walk_manifest
    _assemble_system_builder = BaseLLMBawt._assemble_system_builder
    _sec_working_memory = BaseLLMBawt._sec_working_memory
    _sec_chat_working_memory = BaseLLMBawt._sec_chat_working_memory
    _chat_working_memory_on = lambda self: False
    _working_memory_section = None

    def _sec_global_instructions(self, builder, prompt) -> None:
        """Recall guidance is per-turn (TASK-1495); not under test here."""

    def __init__(self, *, model_type: str, harness: str):
        self.model_definition = {"type": model_type, "harness": harness}
        self.bot = SimpleNamespace(harness=harness)
        self._prompt_builder = PromptBuilder().add_section(
            "base_prompt",
            "native harness regression probe",
            position=SectionPosition.BASE_PROMPT,
        )

    def _sec_tools(self, builder: PromptBuilder, prompt: str) -> None:
        # Deliberately use every deleted marker: if the manifest ever routes this
        # chat-only renderer into an agent prompt, the regression is obvious.
        builder.add_section(
            "tools",
            "\n".join(LEGACY_PROMPT_MARKERS),
            position=SectionPosition.TOOLS,
        )

    def _sec_client_context(self, builder: PromptBuilder, prompt: str) -> None:
        return None

    def _sec_user_guidance(self, builder: PromptBuilder, prompt: str) -> None:
        return None

    _sec_user_context = _sec_bot_traits = _sec_user_guidance

    def _sec_cold_start_memory(self, builder: PromptBuilder, prompt: str) -> None:
        return None

    def _sec_tts_output(self, builder: PromptBuilder, prompt: str) -> None:
        return None

    # TASK-2725 companion sections: chat-only.
    def _sec_companion_base(self, builder: PromptBuilder, prompt: str) -> None:
        return None

    _sec_companion_memories = _sec_companion_upset = _sec_memory_guidance = _sec_companion_base
    _sec_dream_guidance = _sec_selfie_guidance = _sec_companion_base

    def _sec_conversation_gap(self, builder: PromptBuilder, prompt: str) -> None:
        return None

    def _sec_agent_global_prompt(self, builder: PromptBuilder, prompt: str) -> None:
        return None

    def _sec_tag_context(self, builder: PromptBuilder, prompt: str) -> None:
        return None

    def _sec_injected_skills(self, builder: PromptBuilder, prompt: str) -> None:
        return None


@pytest.mark.parametrize(
    ("model_type", "harness"),
    (
        ("claude-code", "claude-code"),
        ("agent_backend", "codex"),
    ),
)
def test_native_agent_harness_prompt_omits_app_tool_protocol(model_type, harness):
    probe = _PromptProbe(model_type=model_type, harness=harness)

    builder = probe._assemble_system_builder("run tools")
    prompt = builder.build()

    assert not builder.has_section("tools")
    for marker in LEGACY_PROMPT_MARKERS:
        assert marker not in prompt


def test_registered_recall_seed_prefers_bounded_evidence_over_bulk_history():
    # The shipped default is the synced body when present (TASK-2127).
    body = DEFAULT_PROMPT_DEFINITIONS["chat.global_recall_guidance"].default_body()
    # TASK-2654: recall is the one history tool; message tools open what it cited.
    ordered = ("tasks_board", "context_recall", "messages_context",
               "messages_get_by_id", "messages_find", "messages_get", "messages_search_all")
    positions = [body.index(f"`{name}`") for name in ordered]
    assert positions == sorted(positions)
    assert "insufficient_evidence" in body
    assert "unavailable source" in body
    assert "protected bots" in body
    for retired in ("`get_messages`", "`search_memories`", "`search_all_messages`",
                    "`search_all_memories`", "`list_memory_sources`",
                    "`search_memory_source`"):
        assert retired not in body


def test_chat_prompt_still_receives_its_model_format_instructions():
    probe = _PromptProbe(model_type="gguf", harness="chat")

    builder = probe._assemble_system_builder("run tools")

    assert builder.has_section("tools")


@pytest.mark.parametrize(
    "model_definition",
    (
        {"tool_support": "xml"},
        {"tool_format": "xml"},
        {"type": "unknown-provider"},
    ),
)
def test_retired_xml_configuration_degrades_to_react(model_definition):
    assert Config.get_tool_format(object(), model_def=model_definition) == "react"


def test_catalog_chat_completions_models_use_native_tools():
    # OpenRouter/custom chat-completions endpoints resolve to this type; text
    # (ReAct) tools there made models print fake tool calls (TASK-3471).
    model_def = {"type": "openai-compatible", "access_vendor": "openrouter"}
    assert Config.get_tool_format(object(), model_def=model_def) == "native"
    assert Config.get_tool_format(
        object(), model_def={**model_def, "tool_support": "react"}) == "react"
