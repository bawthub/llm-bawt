"""TASK-4061: what a dream is made of, and how the bot reads it back."""

import random
from dataclasses import replace

import pytest

from llm_bawt.memory.dream_recipe import DreamFailed, Scrap, dream_prompt, make_dream, repeats_itself
from llm_bawt.memory.dreams import CONTEXT_MARK, Dream
from llm_bawt.models.message import Message
from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS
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


def test_once_summarized_only_its_line_is_left_and_marked():
    got = selected([row("summary", "They talked.", 60, "sum"), row("user", "hi", 90)], a_dream(30, "sum"))
    [summary] = [m for m in got if "They talked." in m.content]
    assert summary.content.endswith("Dream, didn't happen: I carried a gate.")
    assert not any("I carry a gate." in m.content for m in got)


def test_the_bot_is_told_when_it_dreamed():
    when = "Thursday, December 24, 2026 at 2:54 PM EST"
    whole = selected([row("user", "bye", 10), row("user", "morning", 50)], replace(a_dream(30), when=when))
    assert whole[-2].content == f"{CONTEXT_MARK}\nDreamed {when}.\nI carry a gate."
    line = selected([row("summary", "They talked.", 60, "sum")], replace(a_dream(30, "sum"), when=when))
    assert line[-1].content.endswith(f"I carried a gate. (dreamed {when})")


def test_a_bot_that_writes_its_own_dream_gets_the_whole_prompt():
    scraps = [Scrap("1", "the garden gate is stuck"), Scrap("2", "we fixed the accordion")]
    prompts = {dream_prompt(bot_id="helper", user_name="Sam", scraps=scraps, recent=[], rng=random.Random(seed))
               for seed in range(20)}
    assert len(prompts) == 20
    assert all('"the garden gate is stuck" / "we fixed the accordion"' in p and "{" not in p for p in prompts)
    with pytest.raises(DreamFailed):
        dream_prompt(bot_id="helper", user_name="Sam", scraps=[], recent=[])
