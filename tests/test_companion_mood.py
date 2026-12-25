"""TASK-2725: the notes a companion gets for one turn: upset, resumed."""

from types import SimpleNamespace

import pytest

from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.memory.companion_mood import sounds_upset
from tests.setting_doubles import settings_reader


def test_upset_detection_handles_negation():
    assert sounds_upset("honestly I'm so overwhelmed and can't cope")
    assert sounds_upset("my mom passed away last night")
    assert not sounds_upset("I'm not sad about it, just curious")
    assert not sounds_upset("what's a good pasta recipe?")


@pytest.mark.parametrize("message", [
    "I got the interview! I'm excited and a bit scared",
    "scared but so excited for tomorrow",
    "Can\u2019t wait for the wedding, a little overwhelmed though",
    "exhausted but really proud of how the race went",
])
def test_nerves_beside_a_good_feeling_are_not_upset(message):
    assert not sounds_upset(message)


@pytest.mark.parametrize("message", [
    "I'm a bit scared about the interview",
    "I'm not excited, I'm scared",
    "I was excited but now I'm scared",
    "I'm happy for her but heartbroken",
    "excited about the trip, but my dog died this morning",
    "I'm excited about the new kitchen. " + "It has taken most of the year to plan. " * 3 + "I'm scared at night",
])
def test_real_distress_still_counts_beside_good_words(message):
    assert sounds_upset(message)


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
        bot._sec_companion_upset(builder, "hey")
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


class _Resolver:
    def __init__(self):
        self.calls = []

    def resolve_body(self, key, scope_type="global", scope_id=None):
        self.calls.append((key, scope_type, scope_id))
        return SimpleNamespace(body=f"BODY {key}", source="default")


class _Bot(PromptSectionsMixin):
    def __init__(self, companion, messages=()):
        self.bot = SimpleNamespace(requires_memory=True)
        self.bot_id = "fixture"
        self.config_resolver = _Resolver()
        self._settings = {"companion_style": companion}
        self._ha_mode = False
        self.history_manager = SimpleNamespace(messages=list(messages))

    def _resolve_setting(self, key):
        return settings_reader(self._settings)(key)


def test_an_upset_message_brings_the_note_only_to_a_companion():
    bot = _Bot(True)
    bot._sec_companion_upset(PromptBuilder(), "I'm devastated")
    assert bot._turn_context_block() == "BODY companion.user_upset"
    assert bot.config_resolver.calls == [("companion.user_upset", "bot", "fixture")]
    for quiet, said in ((_Bot(True), "hey"), (_Bot(False), "I'm devastated")):
        quiet._sec_companion_upset(PromptBuilder(), said)
        assert quiet._turn_context_block() is None


def test_turn_block_orders_gap_then_follow_up_then_upset():
    bot = _Bot(True)
    bot._turn_gap_note, bot._turn_follow_up, bot._turn_upset_note = "GAP", "ASK", "UPSET"
    assert bot._turn_context_block() == "GAP\n\nASK\n\nUPSET"
