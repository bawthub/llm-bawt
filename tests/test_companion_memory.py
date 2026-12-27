"""TASK-2725, TASK-4089: talking like a companion, and what a bot is told of its memory."""

from types import SimpleNamespace

from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_manifest import PROMPT_MANIFEST
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.setting_definitions import SETTING_DEFINITIONS
from tests.setting_doubles import settings_reader


class _Resolver:
    def __init__(self, body="COMPANION v1"):
        self.body = body
        self.bodies = {}
        self.calls = []

    def resolve_body(self, key, scope_type="global", scope_id=None):
        self.calls.append((key, scope_type, scope_id))
        body = self.bodies.get(key, self.body)
        return SimpleNamespace(body=body, source="default") if body is not None else None


class _Bot(PromptSectionsMixin):
    def __init__(self, *, companion=True, memory=True, history=10, requires_memory=True, body="COMPANION v1",
                 tools=()):
        self.bot = SimpleNamespace(requires_memory=requires_memory)
        self.bot_id = "fixture"
        self.config = SimpleNamespace()
        self.config_resolver = _Resolver(body)
        self.memory = object()
        self._ha_mode = False
        self.history_manager = SimpleNamespace(messages=[None] * history)
        self._settings = {"companion_memory": memory, "companion_style": companion}
        self._prompt_bot_type = "chat"
        self.tools = tools

    def _offers_tool(self, name):
        return name in self.tools

    def _resolve_setting(self, key):
        return settings_reader(self._settings)(key)


def _sections(bot, method):
    builder = PromptBuilder()
    getattr(bot, method)(builder, "how was the trip")
    return dict(builder._sections)


def test_companion_base_registered_and_chat_only():
    spec = next(s for s in PROMPT_MANIFEST if s.name == "companion_base")
    assert spec.applies_to == ("chat",)
    assert "companion" in DEFAULT_PROMPT_DEFINITIONS["companion.base"].default_body().lower()
    for key, default in (("companion_memory", True), ("companion_style", False)):
        setting = SETTING_DEFINITIONS[key]
        assert setting.default is default and setting.applies_to == ("chat",)


def test_companion_base_only_when_setting_on_and_bot_scoped():
    on = _Bot(companion=True)
    section = _sections(on, "_sec_companion_base")["companion_base"]
    assert section.content == "COMPANION v1"
    assert on.config_resolver.calls == [("companion.base", "bot", "fixture")]
    assert _sections(_Bot(companion=False), "_sec_companion_base") == {}
    assert "companion_base" in _sections(_Bot(memory=False), "_sec_companion_base")
    assert _sections(_Bot(companion=True, body="  "), "_sec_companion_base") == {}


def test_summary_tone_kept_in_prompt():
    from llm_bawt.memory.context_selection import compact_summary

    text = ("Summary: Talked about their mom's surgery.\nKey Details: N/A\nIntent: N/A\n"
            "Tone: worried, a bit scared\nOpen Loops: surgery results Friday")
    out = compact_summary(text)
    assert "Feeling: worried, a bit scared" in out
    assert "Open: surgery results Friday" in out
    flat = text.replace("worried, a bit scared", "N/A")
    assert "Feeling" not in compact_summary(flat)


# TASK-3762: prompt text names a memory tool only on turns that have it.
def test_memory_guidance_names_its_tools_only_when_offered():
    bodies = {key: DEFAULT_PROMPT_DEFINITIONS[key].default_body()
              for key in ("companion.memory_guidance", "companion.memory_tools")}
    without, having = _Bot(companion=False), _Bot(companion=False, tools=("companion_remember",))
    without.config_resolver.bodies = having.config_resolver.bodies = bodies
    text = _sections(without, "_sec_memory_guidance")["memory_guidance"].content
    # TASK-4601: told of a tool it lacks, a bot says it can't remember, yet its nightly update does.
    assert "Each night" in text and "companion_" not in text and "tool" not in text
    text = _sections(having, "_sec_memory_guidance")["memory_guidance"].content
    assert "companion_remember" in text and "companion_memory_search" in text
    assert _sections(_Bot(memory=False), "_sec_memory_guidance") == {}
    assert _sections(_Bot(requires_memory=False), "_sec_memory_guidance") == {}


def test_recall_and_working_memory_guidance_need_their_tools():
    for method, tool in (("_sec_global_instructions", "context_recall"),
                         ("_sec_chat_working_memory", "working_memory_create")):
        for tools, shown in (((), False), ((tool,), True)):
            bot = _Bot(companion=True, tools=tools)
            bot._chat_working_memory_on = lambda: True
            assert bool(_sections(bot, method)) is shown
    agent = _Bot(companion=False)
    agent._prompt_bot_type = "agent"  # its harness owns the tools
    assert _sections(agent, "_sec_global_instructions")
