"""TASK-1495, TASK-4443: registry edits to recall guidance and new profile facts
reach the next assembled prompt without rebuilding the bot."""

from types import SimpleNamespace

import pytest

from llm_bawt.core.base import BaseLLMBawt
from llm_bawt.core.prompt_builder import PromptBuilder, SectionPosition
from llm_bawt.core.prompt_manifest import PER_TURN, PROMPT_MANIFEST
from llm_bawt.core.prompt_sections import PromptSectionsMixin


def test_global_instructions_is_per_turn():
    spec = next(s for s in PROMPT_MANIFEST if s.name == "global_instructions")
    assert spec.stage == PER_TURN


class _Resolver:
    def __init__(self):
        self.bodies = {}
        self.calls = []

    def resolve_body(self, key, scope_type="global", scope_id=None):
        self.calls.append((key, scope_type, scope_id))
        body = self.bodies.get((scope_type, scope_id)) or self.bodies.get(("global", None))
        if body is None:
            return None
        return SimpleNamespace(body=body, source="db_override")


class _Bot(PromptSectionsMixin):
    _prompt_bot_type = "agent"

    def __init__(self, resolver):
        self.bot = SimpleNamespace(requires_memory=True)
        self.bot_id = "fixture"
        self.config_resolver = resolver


def _render(bot):
    b = PromptBuilder()
    bot._sec_global_instructions(b, "")
    return b.build()


def test_v1_to_v2_update_reaches_next_render_and_bot_scope_wins():
    resolver = _Resolver()
    bot = _Bot(resolver)
    resolver.bodies[("global", None)] = "RECALL v1"
    assert "RECALL v1" in _render(bot)

    resolver.bodies[("global", None)] = "RECALL v2"
    out = _render(bot)
    assert "RECALL v2" in out and "RECALL v1" not in out
    assert resolver.calls[-1] == ("chat.global_recall_guidance", "bot", "fixture")

    resolver.bodies[("bot", "fixture")] = "RECALL bot"
    assert "RECALL bot" in _render(bot)


@pytest.mark.parametrize("kind", ["agent_backend", "openai"])
def test_a_fact_saved_while_the_bot_is_loaded_reaches_its_next_prompt(kind, monkeypatch):
    known = ["User's name: Sam"]
    traits = ["Your interests: baking"]

    class Loaded(PromptSectionsMixin):
        _prompt_bot_type = BaseLLMBawt._prompt_bot_type
        _walk_manifest = BaseLLMBawt._walk_manifest
        _assemble_system_builder = BaseLLMBawt._assemble_system_builder
        verbose, bot_id, user_id = False, "fixture", "sam"
        model_definition = {"type": kind}
        profile_manager = SimpleNamespace(
            get_user_profile_summary=lambda user_id, *, viewer_bot_id: "\n".join(known),
            get_bot_profile_summary=lambda bot_id: "\n".join(traits))
        _prompt_builder = PromptBuilder().add_section(
            "base_prompt", "You are Fixture.", position=SectionPosition.BASE_PROMPT)

    for spec in PROMPT_MANIFEST:
        if spec.name not in ("user_context", "bot_traits"):
            monkeypatch.setattr(Loaded, spec.method, lambda *_: None, raising=False)
    bot = Loaded()
    before = bot._assemble_system_builder("hi").build()
    assert "walnuts" not in before
    assert bot._assemble_system_builder("hi").build() == before

    known.append("User's facts: sister: Priya; allergic to walnuts.")
    traits.append("Your preferences: short answers")
    after = bot._assemble_system_builder("hi").build()
    assert "allergic to walnuts" in after and "short answers" in after
    assert after.index("walnuts") < after.index("short answers") < after.index("You are Fixture.")
