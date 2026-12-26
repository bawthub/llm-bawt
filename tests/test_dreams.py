"""TASK-4061: what a dream is made of, and how the bot reads it back."""

import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.memory.dream_recipe import DreamFailed, Scrap, dream_prompt, make_dream, repeats_itself
from llm_bawt.memory.dreams import CONTEXT_MARK, Dream
from llm_bawt.models.message import Message
from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.prompts.synced_defaults import synced_body
from llm_bawt.memory.context_selection import ContextLimits, select_context


@pytest.fixture(autouse=True)
def shipped_prompts(monkeypatch):
    from llm_bawt.memory import dream_recipe
    from llm_bawt.prompts.text import usable_text

    monkeypatch.setattr(dream_recipe, "prompt_text", lambda key, _bot, values=None: usable_text(key, None, values))


def lines(key):
    return DEFAULT_PROMPT_DEFINITIONS[key].default_body().splitlines()


def make(seed=1, recent=(), ask=None, scraps=("Sam one", "Sam two")):
    prompts = []

    def default(prompt, temperature):
        prompts.append(prompt)
        return "gate, Sam, rope" if prompt.startswith("Boil") else f"I pull a rope {len(prompts)}."

    made = make_dream(ask or default, bot_id="helper", user_name="Sam", recent=list(recent),
                      draw=lambda: [Scrap(s, s) for s in scraps], rng=random.Random(seed))
    return (*made, prompts)


def test_a_dream_varies_and_its_odds_hold():
    recipes = [make(seed)[2] for seed in range(400)]
    share = lambda key: sum(bool(r[key]) for r in recipes) / len(recipes)  # noqa: E731
    assert 0.17 < share("fear") < 0.33 and 0.17 < share("wrong_face") < 0.33
    assert 0.5 < share("user_present") < 0.7
    assert len({r["shape"] for r in recipes}) == 4
    assert len({r["ending"] for r in recipes if not r["fear"]}) == 4
    assert len({r["fear"] for r in recipes if r["fear"]}) == 6
    assert len({r["odd_thing"] for r in recipes}) > 100


def test_things_from_the_last_dreams_stay_away_but_people_may_return():
    odd = lines("dreams.odd_things")
    past = [{"content": "I tie the ropes.", "recipe": {"nouns": ["gate"], "odd_thing": o}} for o in odd[:200]]
    for seed in range(20):
        _, _, recipe, _ = make(seed, recent=past)
        assert recipe["nouns"] == ["Sam"]
        assert recipe["odd_thing"] in odd[200:]


def test_a_short_word_stays_away_too():
    past = [{"content": "The dogs watch the car.", "recipe": {}}]
    recipe = make(recent=past, scraps=("the dog by the car",),
                  ask=lambda p, t: "dog, car, gate" if p.startswith("Boil") else "I run.")[2]
    assert recipe["nouns"] == ["gate"]


def test_a_name_the_line_does_not_have_is_dropped():
    recipe = make(scraps=("swept the Garage with Ana, birdseed everywhere",),
                  ask=lambda p, t: "Mara, Ana, Birdseed" if p.startswith("Boil") else "I run.")[2]
    assert recipe["nouns"] == ["Ana", "birdseed"]


def test_a_dream_that_repeats_a_sentence_is_written_again():
    drafts = iter(["I run. I run.", "I run. I stop."])
    dream, _, recipe, _ = make(ask=lambda p, t: "gate" if p.startswith("Boil")
                               else next(drafts) if p.startswith("You are asleep") else "I ran.")
    assert dream == "I run. I stop." and recipe["tries"] == 2
    assert repeats_itself("Come in.\nCome in!") and not repeats_itself("Come in. Go out.")


@pytest.mark.parametrize("ask, scraps", [
    (lambda p, t: "", ("one",)), (None, ()),
    (lambda p, t: "gate" if p.startswith("Boil") else "Again. Again.", ("one",)),
])
def test_no_dream_rather_than_a_broken_one(ask, scraps):
    with pytest.raises(DreamFailed):
        make(ask=ask, scraps=scraps)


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


def test_a_bot_that_writes_its_own_dream_gets_the_whole_prompt():
    scraps = [Scrap("1", "the garden gate is stuck"), Scrap("2", "we fixed the accordion")]
    prompts = {dream_prompt(bot_id="helper", user_name="Sam", scraps=scraps, recent=[], rng=random.Random(seed))
               for seed in range(20)}
    assert len(prompts) == 20
    assert all('"the garden gate is stuck" / "we fixed the accordion"' in p and "{" not in p for p in prompts)
    with pytest.raises(DreamFailed):
        dream_prompt(bot_id="helper", user_name="Sam", scraps=[], recent=[])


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
