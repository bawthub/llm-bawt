"""TASK-2725 step 6: condition-triggered companion modules."""

from types import SimpleNamespace

import pytest

from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_manifest import PROMPT_MANIFEST
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.memory import companion_modules as mods
from llm_bawt.memory.companion_recall import Offer
from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS


def _offer(reasons, kind="joy", sensitivity="normal"):
    return Offer({"id": "x", "kind": kind, "sensitivity": sensitivity}, 1.0, list(reasons))


def test_upset_detection_handles_negation():
    assert mods.sounds_upset("honestly I'm so overwhelmed and can't cope")
    assert mods.sounds_upset("my mom passed away last night")
    assert not mods.sounds_upset("I'm not sad about it, just curious")
    assert not mods.sounds_upset("what's a good pasta recipe?")


@pytest.mark.parametrize("message", [
    "I got the interview! I'm excited and a bit scared",
    "scared but so excited for tomorrow",
    "Can\u2019t wait for the wedding, a little overwhelmed though",
    "exhausted but really proud of how the race went",
])
def test_nerves_beside_a_good_feeling_are_not_upset(message):
    assert not mods.sounds_upset(message)


@pytest.mark.parametrize("message", [
    "I'm a bit scared about the interview",
    "I'm not excited, I'm scared",
    "I was excited but now I'm scared",
    "I'm happy for her but heartbroken",
    "excited about the trip, but my dog died this morning",
    "I'm excited about the new kitchen. " + "It has taken most of the year to plan. " * 3 + "I'm scared at night",
])
def test_real_distress_still_counts_beside_good_words(message):
    assert mods.sounds_upset(message)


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


def _msg(role, hours_ago):
    import time

    return SimpleNamespace(role=role, timestamp=time.time() - hours_ago * 3600)


def test_resumed_rides_the_turn_gap_note():
    """companion.resumed joins TASK-2722's per-turn gap note; no system-prompt section."""
    old = [_msg("assistant", 30), _msg("user", 0)]
    recent = [_msg("assistant", 0.2), _msg("user", 0)]  # under the 30-minute gap

    def run(bot):
        builder = PromptBuilder()
        bot._sec_conversation_gap(builder, "hey")
        bot._sec_companion_modules(builder, "hey")
        assert dict(builder._sections) == {}
        return bot._turn_gap_note

    note = run(_Bot(True, messages=old))
    assert note.endswith("BODY companion.resumed")
    assert "BODY chat.conversation_opener" in note
    assert "companion.resumed" not in (run(_Bot(False, messages=old)) or "")
    assert run(_Bot(True, messages=recent)) is None
    off = _Bot(True, messages=old)
    off._settings["conversation_gap_hours"] = 0
    assert run(off) is None


def test_every_module_is_a_registry_prompt():
    for key in (*mods.ORDER, mods.RESUMED):
        assert DEFAULT_PROMPT_DEFINITIONS[key].default_body().strip()


class _Resolver:
    def __init__(self):
        self.calls = []

    def resolve_body(self, key, scope_type="global", scope_id=None):
        self.calls.append((key, scope_type, scope_id))
        return SimpleNamespace(body=f"BODY {key}", source="default")


class _Bot(PromptSectionsMixin):
    def __init__(self, companion, offers=(), messages=()):
        self.bot = SimpleNamespace(requires_memory=True)
        self.bot_id = "dash"
        self.config_resolver = _Resolver()
        self._settings = {"companion_memory": companion}
        self._companion_offers = list(offers)
        self._ha_mode = False
        self.history_manager = SimpleNamespace(messages=list(messages))

    def _resolve_setting(self, key, default=None):
        return self._settings.get(key, default)


def test_section_adds_only_selected_modules_bot_scoped():
    names = [s.name for s in PROMPT_MANIFEST]
    assert names.index("companion_moments") < names.index("companion_modules")
    builder = PromptBuilder()
    bot = _Bot(True, [_offer(["follow_up"])])
    bot._sec_companion_modules(builder, "hey")
    assert dict(builder._sections) == {}
    assert bot._turn_context_block() == "BODY companion.follow_up"
    assert bot.config_resolver.calls == [("companion.follow_up", "bot", "dash")]
    for quiet, msg in ((_Bot(True), "hey"), (_Bot(False, [_offer(["follow_up"])]), "I'm devastated")):
        quiet._sec_companion_modules(PromptBuilder(), msg)
        assert quiet._turn_context_block() is None


def test_turn_block_orders_gap_then_moments_then_modules():
    bot = _Bot(True)
    bot._turn_gap_note, bot._turn_companion_moments, bot._turn_companion_modules = "GAP", "MOMENTS", "MODULES"
    assert bot._turn_context_block() == "GAP\n\nMOMENTS\n\nMODULES"
