"""TASK-3261: a bot's recent cards fold id and short-ref aliases into one row."""

from llm_bawt.bot_recent_work import merge_cards


def _card(task, last, turns, session="s1", compactions=0):
    card = {"task": task, "session": session, "last": last, "turns": turns, "resident_k": 100}
    if compactions:
        card["compactions"] = compactions
    return card


def test_aliases_fold_into_the_newest_row_and_turns_add_up():
    work = {"bot-a": {"main": "s1", "cards": [
        _card("TASK-2", "t3", 2, session="s2"),
        _card("cuid-1", "t2", 3, compactions=1),
        _card("TASK-1", "t1", 4, compactions=2),
    ]}}
    merge_cards(work, {"cuid-1": "TASK-1"}, limit=5)
    assert work["bot-a"]["cards"] == [
        _card("TASK-2", "t3", 2, session="s2"),
        _card("TASK-1", "t2", 7, compactions=2),
    ]


def test_cut_to_limit_after_folding():
    work = {"bot-a": {"main": None, "cards": [_card(f"TASK-{n}", f"t{9 - n}", 1) for n in range(6)]}}
    merge_cards(work, {}, limit=2)
    assert [c["task"] for c in work["bot-a"]["cards"]] == ["TASK-0", "TASK-1"]
