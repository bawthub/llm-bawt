"""TASK-2725: companion memory steps 1-2 (companion.base, per-turn recall, tone kept)."""

from types import SimpleNamespace

import pytest

from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_manifest import PROMPT_MANIFEST
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.prompt_definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.setting_definitions import SETTING_DEFINITIONS


class _Resolver:
    def __init__(self, body="COMPANION v1"):
        self.body = body
        self.calls = []

    def resolve_body(self, key, scope_type="global", scope_id=None):
        self.calls.append((key, scope_type, scope_id))
        return SimpleNamespace(body=self.body, source="default") if self.body is not None else None


class _Bot(PromptSectionsMixin):
    def __init__(self, *, companion, history=10, requires_memory=True, body="COMPANION v1"):
        self.bot = SimpleNamespace(requires_memory=requires_memory)
        self.bot_id = "fixture"
        self.config = SimpleNamespace()
        self.config_resolver = _Resolver(body)
        self.memory = object()
        self._ha_mode = False
        self.history_manager = SimpleNamespace(messages=[None] * history)
        self._settings = {"companion_memory": companion}
        self.retrieved = []

    def _resolve_setting(self, key, default=None):
        return self._settings.get(key, default)

    def _retrieve_cold_start_memories(self, prompt):
        self.retrieved.append(prompt)
        return "## What You Remember About the user\n• fixture memory"


@pytest.fixture(autouse=True)
def _memory_on(monkeypatch):
    monkeypatch.setattr("llm_bawt.memory_switch.memory_system_enabled", lambda *_: True)


def _sections(bot, method):
    builder = PromptBuilder()
    getattr(bot, method)(builder, "how was the trip")
    return dict(builder._sections)


def test_companion_base_registered_and_chat_only():
    spec = next(s for s in PROMPT_MANIFEST if s.name == "companion_base")
    assert spec.applies_to == ("chat",)
    assert "companion" in DEFAULT_PROMPT_DEFINITIONS["companion.base"].default_body().lower()
    setting = SETTING_DEFINITIONS["companion_memory"]
    assert setting.default is False and setting.applies_to == ("chat",)


def test_companion_base_only_when_setting_on_and_bot_scoped():
    on = _Bot(companion=True)
    section = _sections(on, "_sec_companion_base")["companion_base"]
    assert section.content == "COMPANION v1"
    assert on.config_resolver.calls == [("companion.base", "bot", "fixture")]
    assert _sections(_Bot(companion=False), "_sec_companion_base") == {}
    assert _sections(_Bot(companion=True, requires_memory=False), "_sec_companion_base") == {}
    assert _sections(_Bot(companion=True, body="  "), "_sec_companion_base") == {}


def test_companion_recalls_on_every_turn_ordinary_bot_only_at_cold_start():
    companion = _Bot(companion=True, history=40)
    section = _sections(companion, "_sec_cold_start_memory")["cold_start_memory"]
    assert section.metadata["gate"] == "companion_memory"
    assert companion.retrieved == ["how was the trip"]

    ordinary = _Bot(companion=False, history=40)
    assert _sections(ordinary, "_sec_cold_start_memory") == {}
    assert ordinary.retrieved == []

    cold = _sections(_Bot(companion=False, history=2), "_sec_cold_start_memory")
    assert cold["cold_start_memory"].metadata["gate"] == "cold_start(history<=3)"


def test_cold_start_carries_intent_and_skips_message_rows(monkeypatch):
    from llm_bawt.core.base import BaseLLMBawt

    rows = [
        SimpleNamespace(content="Their dog Max had surgery", relevance=0.8, tags=["event"],
                        importance=0.8, intent="seeking support", stakes="important"),
        SimpleNamespace(content="", relevance=0.5, tags=[], importance=0.5, intent=None, stakes=None),
    ]
    captured = {}

    def build(memories, user_name=None):
        captured["memories"] = memories
        return "ctx"

    monkeypatch.setattr("llm_bawt.memory.context_builder.build_memory_context_string", build)
    bot = SimpleNamespace(
        memory=SimpleNamespace(search=lambda *a, **k: rows),
        _resolve_setting=lambda key, default=None: default,
        config=SimpleNamespace(MEMORY_MIN_RELEVANCE=0.01),
        profile_manager=None,
    )
    assert BaseLLMBawt._retrieve_cold_start_memories(bot, "dog") == "ctx"
    assert captured["memories"] == [{
        "content": "Their dog Max had surgery", "relevance": 0.8, "tags": ["event"],
        "importance": 0.8, "intent": "seeking support", "stakes": "important",
    }]


def test_summary_tone_kept_in_prompt():
    from llm_bawt.utils.history import HistoryManager

    manager = HistoryManager.__new__(HistoryManager)
    manager._setting = lambda key, default=None: True
    text = ("Summary: Talked about their mom's surgery.\nKey Details: N/A\nIntent: N/A\n"
            "Tone: worried, a bit scared\nOpen Loops: surgery results Friday")
    out = manager._compact_summary_content(text)
    assert "Feeling: worried, a bit scared" in out
    assert "Open: surgery results Friday" in out
    flat = text.replace("worried, a bit scared", "N/A")
    assert "Feeling" not in manager._compact_summary_content(flat)
