"""TASK-4746: what a caller can be shown without the bot, and what is said about it."""
import asyncio
import time

import pytest

from llm_bawt import ui_navigation as nav
from llm_bawt.calls import screen
from llm_bawt.calls import settings as call_setting
from llm_bawt.memory.speaker_attribution import live_voice_label, live_voice_speaker

PALETTE, HEADER = "pg_" + "A" * 26, "pg_" + "B" * 26
PAGES = [{"path": "/chat", "label": "Chat"}, {"path": "/settings/models", "label": "Models", "description": "Defaults"}]


def row(role, content, mid="m1", at=0.0, **extra):
    return {"id": mid, "role": role, "content": content, "timestamp": at, **extra}


def items(rows=(), **given):
    return screen.listed(list(rows), bot_id="rowan", **{"artifacts": [], "pages": [], "bots": {}, **given})


def test_the_latest_thing_in_the_chat_is_first_and_each_place_is_there_once():
    found = items([
        row("assistant", f"[Header](/media/playground?open={HEADER}) for TASK-12"),
        row("assistant", f"Here it is: {PALETTE}", "m2"),
        row("assistant", '```html-card title="Before and after" styles="app"\n<p>\n```', "m3"),
    ], artifacts=[{"id": PALETTE, "title": "Palette [options]", "note": None}], pages=PAGES, bots={"sam": "Sam"})
    assert [(i.label, i.path or i.task) for i in found] == [
        ("Before and after", "/chat/rowan?message=m3"),
        ("Palette options", f"/media/playground?open={PALETTE}"),
        ("Header", f"/media/playground?open={HEADER}"),
        ("TASK-12", "TASK-12"),
        ("Chat", "/chat/rowan"),
        ("Models", "/settings/models"),
        ("Sam's chat", "/chat/sam"),
    ]


def test_an_older_link_to_a_playground_item_is_the_same_place():
    found = items([row("assistant", f"[Palette](/bots/playground?open={PALETTE})")],
                  artifacts=[{"id": PALETTE, "title": "Palette", "note": None}])
    assert [i.path for i in found] == [f"/media/playground?open={PALETTE}"]


def test_a_card_and_a_page_say_what_they_are():
    """Without it the model left "open that task card" and "go to the bots page" to the bot."""
    card, _, models = items([row("assistant", "The work is on TASK-12.")], pages=PAGES)
    assert card.about == "a task card. The work is on TASK-12."
    assert models.about == "the Models page of the app. Defaults"


@pytest.mark.parametrize(("said", "left"), [
    # A page or another bot's chat is there only when it is named, also misheard.
    ("Open that task card.", ["TASK-12"]),
    ("Take me to the models page", ["TASK-12", "May chart", "June chart", "Chat", "Models"]),
    ("Take me to Snarc's chat", ["TASK-12", "May chart", "June chart", "Chat", "Snark's chat"]),
    # Of what the chat has, what the words fit; all of it when they fit nothing.
    ("Show me the charts", ["May chart", "June chart"]),
    ("Show me the June one", ["June chart"]),
    ("Show me that", ["TASK-12", "May chart", "June chart", "Chat"]),
])
def test_the_model_picks_only_from_what_the_words_can_mean(said, left):
    chat = [row("assistant", "The work is on TASK-12.")]
    everything = items(chat, artifacts=[{"id": PALETTE, "title": "May chart"}, {"id": HEADER, "title": "June chart"}],
                       pages=PAGES, bots={"rowan": "Rowan", "snark": "Snark"})
    assert [i.label for i in screen.meant(said, chat, everything)] == left


def test_the_answer_to_our_own_question_can_mean_either_one():
    asked = [row("assistant", "Which one, Models, or Snark's chat?", "lv-app-" + "0" * 28, time.time())]
    left = screen.meant("the first one", asked, items(pages=PAGES, bots={"snark": "Snark", "sam": "Sam"}))
    assert [i.label for i in left] == ["Chat", "Models", "Snark's chat"]


def test_words_near_a_card_do_not_make_it_what_they_mean():
    """"Show me what you just made" opened the card, whose line said "I made it"."""
    chat = [row("assistant", "I made it for TASK-12.")]
    both = items(chat, artifacts=[{"id": PALETTE, "title": "Palette"}])
    assert screen.meant("Show me what you just made", chat, both) == both


def test_what_the_user_asked_before_is_kept_from_the_model():
    """An earlier request still waiting for the bot was taken for part of the new one."""
    asked = screen.question("Open that card", [row("user", "Make the heading blue"), row("assistant", "Checking.", "m2")], [])
    assert "Checking." in asked and "heading" not in asked


def test_a_link_out_of_the_app_is_never_listed():
    assert items([row("assistant", "[a](//evil.example) [b](/api/x) [c](https://evil.example/tasks) [d](/tasks/../api)")]) == []


@pytest.mark.parametrize(("said", "asks"), [
    ("Show me the mockup", True), ("go back", True), ("close that", True), ("pull that card up", True),
    ("how many tests failed?", False), ("thanks", False), ("show me " + "x" * 300, False), ("the first one", False),
])
def test_only_words_that_may_ask_for_the_screen_cost_a_models_time(said, asks):
    assert screen.may_ask(said, [row("assistant", "Which do you want?", at=time.time())]) is asks


@pytest.mark.parametrize(("said", "do"), [
    *((said, "back") for said in (
        "Go back.", "Just go back.", "Okay, go back.", "Can you go back please?", "Let's go back.", "Let’s go back",
        "Take me back", "go back a page", "Go back to where I was.", "Go to the previous page.", "Go back now, thanks")),
    *((said, "close") for said in ("Close that.", "Just close it", "Can you close that popup please?", "close the window")),
    *((said, None) for said in (
        "Go back to the first version of that heading.", "go back and redo step 3", "Go back to what you were doing",
        "Take me back to our chat", "Don't go back", "I'll go back", "Close that card as done", "Close that card",
        "Close the window on the left and restart it", "Did you go back?", "close", "thanks", "")),
])
def test_go_back_and_close_that_alone_need_no_model(said, do):
    """TASK-5012: the model left "just go back" to a busy bot, depending on the bot's name."""
    choice = screen.plainly(said, [row("assistant", "It's open.", at=time.time())])
    assert (choice and choice.do) == do


def test_go_back_may_answer_what_the_bot_just_asked():
    asked = lambda ago: [row("assistant", "Keep this heading, or go back?", at=time.time() - ago)]  # noqa: E731
    assert screen.plainly("go back", asked(5)) is None and screen.plainly("go back", asked(600)).do == "back"


def test_the_answer_to_our_own_question_is_looked_at_for_a_while():
    asked = lambda ago: [row("assistant", "Which one, A, or B?", "lv-app-" + "0" * 28, time.time() - ago)]  # noqa: E731
    assert screen.may_ask("the first one", asked(5)) and not screen.may_ask("the first one", asked(600))


def test_only_an_exact_answer_moves_anything():
    two = items(pages=PAGES)
    opened = screen.parse("open 2", two)
    assert (opened.do, opened.path, opened.label) == ("open", "/settings/models", "Models")
    assert screen.parse(" Back.", two).do == "back" and screen.parse("close", two).do == "close"
    which = screen.parse("ask 1 2", two)
    assert (which.label, which.other) == ("Chat", "Models")
    for answer in (None, "", "bot", "open", "open 0", "open 3", "open 1 2", "open 1 1", "ask 1", "ask 1 1", "ask 1 9",
                   "open /etc", "open 1\nopen 2", "I'd open 1"):
        assert screen.parse(answer, two) is None, answer


def acted(monkeypatch, choice, answer):
    """What is said and kept when the window answers ``answer``, and the event it was sent."""
    sent = []

    async def window(_client, event):
        sent.append(event)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def with_redis(ask):
        return await ask(None)

    monkeypatch.setattr(screen, "_with_redis", with_redis)
    monkeypatch.setattr(nav, "publish_and_wait", window)
    monkeypatch.setattr(call_setting, "ask", window)
    monkeypatch.setattr(screen, "prompt_text", lambda key, bot, given=None: key.removeprefix("calls.screen_") + "".join(
        f" {value}" for value in (given or {}).values()))
    said, kept = asyncio.run(screen.act(screen.Choice(**choice), bot_id="rowan", user_id="sam"))
    return said, kept, sent


MODELS = {"do": "open", "path": "/settings/models", "label": "Models"}


@pytest.mark.parametrize(("outcome", "said", "link"), [
    (nav.NAVIGATED, "opened", ""), (nav.NO_PAGE, "missing", ""), (nav.UNCONFIRMED, "unsure", " [Models](/settings/models)"),
    (nav.OFFERED, "link", " [Models](/settings/models)"), (nav.NO_CLIENT, "link", " [Models](/settings/models)"),
])
def test_it_says_what_the_window_reported(monkeypatch, outcome, said, link):
    spoken, kept, [event] = acted(monkeypatch, MODELS, (outcome, None))
    assert (spoken, kept) == (said, said + link)
    assert (event["path"], event["on_call"], event["user_id"]) == ("/settings/models", True, "sam")


def test_a_card_opens_as_its_popup_and_otherwise_leaves_its_link(monkeypatch):
    card = {"do": "open", "task": "TASK-12", "label": "TASK-12"}
    _, kept, [event] = acted(monkeypatch, card, RuntimeError("no redis"))
    assert (event["path"], event["task"]) == ("", "TASK-12") and kept == "link [TASK-12](/tasks/tasks/TASK-12)"


@pytest.mark.parametrize(("do", "answer", "said"), [
    ("back", {"done": "Went back."}, "back"), ("close", {"done": "Closed."}, "closed"),
    ("close", {"error": "Nothing is open."}, "nothing"), ("back", call_setting.NO_WINDOW, "nothing"),
    ("back", call_setting.UNCONFIRMED, "unsure"), ("back", RuntimeError("gone"), "unsure"),
])
def test_back_and_close_say_what_happened(monkeypatch, do, answer, said):
    spoken, _, [event] = acted(monkeypatch, {"do": do}, answer)
    assert spoken == said and event["action"] == {"back": "back", "close": "close_popup"}[do]


def test_a_question_and_a_bad_address_move_nothing(monkeypatch):
    assert acted(monkeypatch, {"do": "ask", "label": "A", "other": "B"}, None) == ("which A B", "which A B", [])
    assert acted(monkeypatch, {**MODELS, "path": "https://evil.example"}, None) == ("missing", "missing", [])


def test_the_users_words_stay_their_own_and_the_line_is_narrators():
    mid = "lv-app-" + "1" * 28
    assert live_voice_speaker(mid, "user") is None and live_voice_label(mid, "user") is None
    assert live_voice_speaker(mid, "assistant") == "narrator"
    assert live_voice_label(mid, "assistant") == "Narrator (the app, not you, on a call)"
    for author in ({}, {"author": {"entity_type": "system", "entity_id": "narrator"}}):  # as it is saved
        talk = screen.question("the first one", [row("assistant", "A, or B?", mid, **author)], [])
        assert "Narrator: A, or B?" in talk and "Bot:" not in talk
