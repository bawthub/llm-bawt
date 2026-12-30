"""TASK-4061: what a dream is made of, and how the bot reads it back."""

import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.memory.dream_recipe import MAX_WORDS, DreamFailed, dream_prompt, make_dream, waking_talk
from llm_bawt.memory.dreams import CONTEXT_MARK, Dream
from llm_bawt.models.message import Message
from llm_bawt.prompts.synced_defaults import synced_body
from llm_bawt.memory.context_selection import ContextLimits, select_context


@pytest.fixture(autouse=True)
def shipped_prompts(monkeypatch):
    from llm_bawt.memory import dream_recipe
    from llm_bawt.prompts.text import usable_text

    monkeypatch.setattr(dream_recipe, "prompt_text", lambda key, _bot, values=None: usable_text(key, None, values))


def talk(*lines):
    """Lines of chat, the user first, turn about."""
    return [Message("user" if i % 2 == 0 else "assistant", line, db_id=line) for i, line in enumerate(lines)]


def make(seed=1, recent=(), ask=None, conversation=("the gate is stuck", "Oil it.")):
    asked = []

    def default(prompt, temperature, conversation=()):
        asked.append((prompt, conversation))
        return f"I pull a rope {len(asked)}."

    made = make_dream(ask or default, bot_id="helper", recent=list(recent),
                      conversation=talk(*conversation), rng=random.Random(seed))
    return (*made, asked)


def test_a_dream_varies_and_its_odds_hold():
    recipes = [make(seed)[2] for seed in range(400)]
    assert 0.17 < sum(bool(r["fear"]) for r in recipes) / len(recipes) < 0.33
    assert len({r["shape"] for r in recipes}) == 4
    assert len({r["ending"] for r in recipes if not r["fear"]}) == 4
    assert len({r["fear"] for r in recipes if r["fear"]}) == 6


def test_the_conversation_is_there_and_the_prompt_never_points_at_it():
    dream, gist, recipe, asked = make()
    (writing, conversation), (gisting, none) = asked
    assert [m.content for m in conversation] == ["the gate is stuck", "Oil it."] and none == ()
    assert "gate" not in writing and "conversation" not in writing and "{" not in writing
    assert dream in gisting and gist == "I pull a rope 2."
    assert recipe["source_message_ids"] == ["the gate is stuck", "Oil it."]


def test_the_last_dreams_are_named_so_the_next_is_different():
    past = [{"gist": "I tied a rope.", "recipe": {"fear": "x"}}, {"gist": "I rode a goat.", "recipe": {}}]
    assert "I tied a rope. I rode a goat." in dream_prompt("helper", past)[0]
    assert "lately" not in dream_prompt("helper", [])[0]


def test_dreams_are_not_dreamed_from_dreams():
    rows = [Message("summary", "They fixed a gate. She dreamt of a goat. He left.\nDream, didn't happen: I sank."),
            *talk("bye", "Night.", "what did you dream?", "I rode a goat.", "ha", "Morning.")]
    got = waking_talk(rows)
    assert [m.content for m in got] == ["They fixed a gate. He left.", "bye", "Night.", "ha", "Morning."]
    assert {m.role for m in got} == {"user", "assistant"} and rows[0].role == "summary"


def test_a_line_the_bot_did_not_say_is_named():
    said = Message("assistant", "Opening the page.", db_id="lv-1")
    [line] = waking_talk([said])
    assert line.role == "user" and line.content.endswith("] Opening the page.") and said.role == "assistant"


@pytest.mark.parametrize("bad", ["I run. I run.", "Come in.\nCome in!", "word " * (MAX_WORDS + 1)])
def test_a_dream_that_repeats_or_runs_on_is_written_again(bad):
    drafts = iter([bad, "I run. I stop.", "I ran."])
    dream, _, recipe, _ = make(ask=lambda *_: next(drafts))
    assert dream == "I run. I stop." and recipe["tries"] == 2


@pytest.mark.parametrize("ask, conversation", [
    (lambda *_: "", ("one",)), (None, ()), (lambda *_: "Again. Again.", ("one",)),
])
def test_no_dream_rather_than_a_broken_one(ask, conversation):
    with pytest.raises(DreamFailed):
        make(ask=ask, conversation=conversation)


# ---------------------------------------------------------------- reading it back

def row(role, content, at, db_id=None):
    return Message(role=role, content=content, timestamp=at, db_id=db_id or content)


def a_dream(at, summary_id=None):
    return Dream("d1", at, "s", "a", "I carry a gate.", "I carried a gate.", summary_id)


def selected(messages, dream):
    limits = ContextLimits(history_tokens=0, max_age_hours=0, summary_count=5, compact_summaries=False)
    got = select_context(messages, limits=limits, default_system=lambda: "sys", dreams=[dream])
    return [*got.summary_messages, *got.conversation_messages]


def test_a_recent_dream_sits_where_it_happened():
    got = selected([row("user", "bye", 10), row("user", "morning", 50)], a_dream(30))
    assert [m.content for m in got[-3:]] == ["bye", f"{CONTEXT_MARK}\nI carry a gate.", "morning"]


def test_a_dream_never_follows_the_message_being_answered():
    got = selected([row("user", "bye", 10), row("user", "morning", None)], a_dream(30))
    assert got[-1].content == "morning" and got[-2].dream


def test_once_summarized_it_stays_whole_between_the_summaries():
    got = selected([row("summary", "Before.", 20, "old"), row("summary", "They talked.", 60, "sum"),
                    row("user", "hi", 90)], a_dream(30, "sum"))
    assert [m.dream for m in got] == [False, True, False, False]
    assert got[1].content == f"{CONTEXT_MARK}\nI carry a gate."
    assert got[2].content.endswith("They talked.") and "I carried a gate." not in str([m.content for m in got])


def many_dreams(count, words):
    """``count`` summaries, each covering one dream of about ``words`` tokens."""
    return ([row("summary", f"Day {i}.", i * 10 + 5, f"sum{i}") for i in range(count)],
            [Dream(f"d{i}", i * 10, "s", "a", f"Dream {i}." + " gate" * words, f"Line {i}.", f"sum{i}")
             for i in range(count)])


def carried(summaries, dreams, *, count=99, room=0):
    limits = ContextLimits(history_tokens=0, max_age_hours=0, summary_count=count, compact_summaries=False)
    got = select_context([*summaries, row("user", "hi", 999)], limits=limits, default_system=lambda: "sys",
                         dreams=dreams, max_tokens=room)
    return got, [m.content.split("\n")[1][:8] for m in got.summary_messages if m.dream]


@pytest.mark.parametrize("room", [0, 100_000])
def test_the_newest_dreams_stay_whole_and_older_ones_keep_a_line(room):
    summaries, dreams = many_dreams(6, 1500)
    got, whole = carried(summaries, dreams, room=room)
    assert 0 < len(whole) < 6 and whole == [f"Dream {i}." for i in range(6 - len(whole), 6)]
    text = "\n".join(m.content for m in got.summary_messages)
    for i in range(6):
        assert (f"Dream {i}." in text) != (f"Line {i}." in text)


def test_a_dream_never_costs_a_summary_its_place():
    summaries, dreams = many_dreams(4, 400)
    got, whole = carried(summaries, dreams, room=700)
    assert got.assembly["summaries_included"] == 4 and len(whole) < 4
    assert got.assembly["summary_tokens"] <= 700


def test_a_dream_leaves_with_its_summary():
    summaries, dreams = many_dreams(4, 10)
    got, whole = carried(summaries, dreams, count=2, room=100_000)
    assert whole == ["Dream 2.", "Dream 3."] and "Line" not in str([m.content for m in got.summary_messages])


def test_later_messages_do_not_change_what_is_sent_before_them():
    summaries, dreams = many_dreams(6, 1500)
    first, _ = carried(summaries, dreams, room=100_000)
    later, _ = carried([*summaries, row("user", "more", 500)], dreams, room=100_000)
    assert [m.content for m in first.summary_messages] == [m.content for m in later.summary_messages]


def test_the_bot_is_told_when_it_dreamed():
    when = "Thursday, December 24, 2026 at 2:54 PM EST"
    whole = selected([row("user", "bye", 10), row("user", "morning", 50)], replace(a_dream(30), when=when))
    assert whole[-2].content == f"{CONTEXT_MARK}\nDreamed {when}.\nI carry a gate."
    after = selected([row("summary", "They talked.", 60, "sum")], replace(a_dream(30, "sum"), when=when))
    assert after[0].content == whole[-2].content


@pytest.mark.parametrize("has_dream", [True, False])
@pytest.mark.parametrize("has_tool", [True, False])
def test_a_bot_that_never_dreamed_still_knows_the_tool(has_dream, has_tool):
    reader = SimpleNamespace(has_dream=lambda *, user_id: has_dream)
    bot = SimpleNamespace(
        bot_id="pixel", user_id="sam", _db_available=True,
        memory=SimpleNamespace(get_short_term_manager=lambda: reader),
        _offers_tool=lambda name, *, or_search: has_tool and name == "dreams" and or_search,
        config_resolver=SimpleNamespace(
            resolve_body=lambda key, **k: SimpleNamespace(body=synced_body(key), source="default")))
    bot._add_registry_section = PromptSectionsMixin._add_registry_section.__get__(bot)
    builder = PromptBuilder()
    PromptSectionsMixin._sec_dream_guidance(bot, builder, "hi")
    prompt = builder.build()
    assert (synced_body("chat.dream_guidance").strip() in prompt) == has_dream
    assert (synced_body("chat.dream_tool").strip() in prompt) == has_tool
