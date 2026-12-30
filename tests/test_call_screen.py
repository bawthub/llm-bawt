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
        row("assistant", f"[Header](/bots/playground?open={HEADER}) for TASK-12"),
        row("assistant", f"Here it is: {PALETTE}", "m2"),
        row("assistant", '```html-card title="Before and after" styles="app"\n<p>\n```', "m3"),
    ], artifacts=[{"id": PALETTE, "title": "Palette [options]", "note": None}], pages=PAGES, bots={"sam": "Sam"})
    assert [(i.label, i.path or i.task) for i in found] == [
        ("Before and after", "/chat/rowan?message=m3"),
        ("Palette options", f"/bots/playground?open={PALETTE}"),
        ("Header", f"/bots/playground?open={HEADER}"),
        ("TASK-12", "TASK-12"),
        ("Chat", "/chat/rowan"),
        ("Models", "/settings/models"),
        ("Sam's chat", "/chat/sam"),
    ]


def test_a_card_and_a_page_say_what_they_are():
    """Without it the model left "open that task card" and "go to the bots page" to the bot."""
    card, _, models = items([row("assistant", "The work is on TASK-12.")], pages=PAGES)
    assert card.about == "a task card. The work is on TASK-12."
    assert models.about == "the Models page of the app. Defaults"


def test_a_link_out_of_the_app_is_never_listed():
    assert items([row("assistant", "[a](//evil.example) [b](/api/x) [c](https://evil.example/tasks) [d](/tasks/../api)")]) == []


@pytest.mark.parametrize(("said", "asks"), [
    ("Show me the mockup", True), ("go back", True), ("close that", True), ("pull that card up", True),
    ("how many tests failed?", False), ("thanks", False), ("show me " + "x" * 300, False), ("the first one", False),
])
def test_only_words_that_may_ask_for_the_screen_cost_a_models_time(said, asks):
    assert screen.may_ask(said, [row("assistant", "Which do you want?", at=time.time())]) is asks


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
