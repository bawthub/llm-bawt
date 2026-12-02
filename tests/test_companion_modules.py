"""TASK-2725 step 6: condition-triggered companion modules."""

from types import SimpleNamespace

from llm_bawt.core.prompt_builder import PromptBuilder, SectionPosition
from llm_bawt.core.prompt_manifest import PROMPT_MANIFEST
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.memory import companion_modules as mods
from llm_bawt.memory.companion_recall import Offer
from llm_bawt.prompt_definitions import DEFAULT_PROMPT_DEFINITIONS


def _offer(reasons, kind="joy", sensitivity="normal"):
    return Offer({"id": "x", "kind": kind, "sensitivity": sensitivity}, 1.0, list(reasons))


def test_upset_detection_handles_negation():
    assert mods.sounds_upset("honestly I'm so overwhelmed and can't cope")
    assert mods.sounds_upset("my mom passed away last night")
    assert not mods.sounds_upset("I'm not sad about it, just curious")
    assert not mods.sounds_upset("what's a good pasta recipe?")


def test_selection_follows_conditions():
    assert mods.select("hey", []) == []
    assert mods.select("hey", [_offer(["relevant"])]) == []
    assert mods.select("I had a terrible day", [
        _offer(["relevant"], kind="loss", sensitivity="tender"),
        _offer(["follow_up"], kind="open_thread"),
        _offer(["anniversary"]),
        _offer(["relevant"], kind="open_thread"),
    ]) == [mods.UPSET, mods.TENDER, mods.FOLLOW_UP, mods.ANNIVERSARY, mods.OPEN_THREAD]
    # A due follow-up on an open thread is a follow-up, not a topical connection.
    assert mods.select("hey", [_offer(["follow_up"], kind="open_thread")]) == [mods.FOLLOW_UP]


def test_every_module_is_a_registry_prompt():
    for key in mods.ORDER:
        assert DEFAULT_PROMPT_DEFINITIONS[key].default_body().strip()


class _Resolver:
    def __init__(self):
        self.calls = []

    def resolve_body(self, key, scope_type="global", scope_id=None):
        self.calls.append((key, scope_type, scope_id))
        return SimpleNamespace(body=f"BODY {key}", source="default")


class _Bot(PromptSectionsMixin):
    def __init__(self, companion, offers=()):
        self.bot = SimpleNamespace(requires_memory=True)
        self.bot_id = "dash"
        self.config_resolver = _Resolver()
        self._settings = {"companion_memory": companion}
        self._companion_offers = list(offers)

    def _resolve_setting(self, key, default=None):
        return self._settings.get(key, default)


def test_section_adds_only_selected_modules_bot_scoped():
    names = [s.name for s in PROMPT_MANIFEST]
    assert names.index("companion_moments") < names.index("companion_modules")
    builder = PromptBuilder()
    bot = _Bot(True, [_offer(["follow_up"])])
    bot._sec_companion_modules(builder, "hey")
    section = dict(builder._sections)["companion_modules"]
    assert section.content == "BODY companion.follow_up"
    assert section.position == SectionPosition.GLOBAL_INSTRUCTIONS
    assert bot.config_resolver.calls == [("companion.follow_up", "bot", "dash")]
    quiet = PromptBuilder()
    _Bot(True)._sec_companion_modules(quiet, "hey")
    _Bot(False, [_offer(["follow_up"])])._sec_companion_modules(quiet, "I'm devastated")
    assert dict(quiet._sections) == {}
