"""TASK-3268: the one spoken-answer matcher (moved from the chat client)."""
from llm_bawt.spoken_answer import match_spoken_option, parse_questions, question_key

SHIP = parse_questions({"questions": [{"question": "Ship it now?", "options": [
    {"label": "Yes, ship it"}, {"label": "No, wait"}, {"label": "Ask again later"}]}]})


def test_a_spoken_label_number_or_unique_first_word_picks_the_option():
    for said, label in [("Yes, ship it.", "Yes, ship it"), ("yes", "Yes, ship it"), ("No.", "No, wait"),
                        ("two", "No, wait"), ("Option 3", "Ask again later"),
                        ("the second one", "No, wait"), ("3", "Ask again later")]:
        assert match_spoken_option(said, SHIP) == label, said


def test_polite_wrapping_still_names_the_option():
    drink = parse_questions({"questions": [{"question": "Tea or coffee?", "options": [
        {"label": "Tea"}, {"label": "Coffee"}]}]})
    for said in ["Coffee, please.", "I'll have coffee.", "Coffee, thanks", "I'd like coffee please"]:
        assert match_spoken_option(said, drink) == "Coffee", said
    assert match_spoken_option("Coffee and a muffin, please.", drink) is None


def test_anything_else_stays_an_ordinary_message():
    assert match_spoken_option("yes but first fix the tests", SHIP) is None
    assert match_spoken_option("four", SHIP) is None
    assert match_spoken_option("", SHIP) is None
    assert match_spoken_option("yes", [{**SHIP[0], "multi": True}]) is None
    assert match_spoken_option("yes", [SHIP[0], SHIP[0]]) is None
    two_yes = parse_questions('{"questions": [{"question": "?", "options": [{"label": "Yes now"}, {"label": "Yes later"}]}]}')
    assert match_spoken_option("yes", two_yes) is None


def test_question_key_prefers_the_header():
    assert question_key(parse_questions({"questions": [{"question": "First?", "header": "First",
                                                          "options": [{"label": "Sure"}]}]})) == "First"
    assert question_key(SHIP) == "Ship it now?"


def test_non_ascii_digits_are_no_match() -> None:
    from llm_bawt.spoken_answer import match_spoken_option
    qs = [{"question": "Q", "header": "Q", "options": ["A", "B"], "multi": False}]
    assert match_spoken_option("²", qs) is None
