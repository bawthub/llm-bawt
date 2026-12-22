"""TASK-2725: companion memory (companion.base, tone kept)."""

from types import SimpleNamespace

from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_manifest import PROMPT_MANIFEST
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.prompt_definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.setting_definitions import SETTING_DEFINITIONS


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
    def __init__(self, *, companion, history=10, requires_memory=True, body="COMPANION v1",
                 tools=()):
        self.bot = SimpleNamespace(requires_memory=requires_memory)
        self.bot_id = "fixture"
        self.config = SimpleNamespace()
        self.config_resolver = _Resolver(body)
        self.memory = object()
        self._ha_mode = False
        self.history_manager = SimpleNamespace(messages=[None] * history)
        self._settings = {"companion_memory": companion}
        self._prompt_bot_type = "chat"
        self.tools = tools

    def _offers_tool(self, name):
        return name in self.tools

    def _resolve_setting(self, key, default=None):
        return self._settings.get(key, default)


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


# TASK-3762: prompt text names a memory tool only on turns that have it.
def test_companion_prompt_names_memory_tools_only_when_offered():
    bodies = {key: DEFAULT_PROMPT_DEFINITIONS[key].default_body()
              for key in ("companion.base", "companion.memory_tools")}
    without, having = _Bot(companion=True), _Bot(companion=True, tools=("companion_remember",))
    without.config_resolver.bodies = having.config_resolver.bodies = bodies
    text = _sections(without, "_sec_companion_base")["companion_base"].content
    assert "companion_" not in text and "Never claim you saved" in text
    text = _sections(having, "_sec_companion_base")["companion_base"].content
    assert "companion_remember" in text and "companion_memory_search" in text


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
