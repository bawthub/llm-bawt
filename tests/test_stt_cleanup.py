"""TASK-3031: speech transcript cleanup guards (no model calls)."""
import json

import pytest

from llm_bawt.stt_cleanup import DROP, accept_cleanup, cleanup_input, is_filler


@pytest.mark.parametrize("raw", ["and", "But.", "um", "you you", "so, uh"])
def test_lone_filler_is_dropped_without_a_model(raw: str) -> None:
    assert is_filler(raw)


@pytest.mark.parametrize("raw", ["yes", "no", "stop", "okay", "go ahead", "and the fan too"])
def test_real_short_replies_are_not_filler(raw: str) -> None:
    assert not is_filler(raw)


def test_cleanup_is_accepted() -> None:
    raw = "turn of the lights in the kitchen an the fan to"
    assert accept_cleanup(raw, " Turn off the lights in the kitchen and the fan too. ") == (
        "Turn off the lights in the kitchen and the fan too."
    )


def test_a_rewrite_that_adds_content_falls_back() -> None:
    raw = "close the blinds"
    assert accept_cleanup(raw, "Sure! I will close the blinds in every room for you now.") is None


def test_an_answer_on_a_new_line_falls_back() -> None:
    assert accept_cleanup("what time is it", "What time is it?\nIt is noon.") is None


def test_model_drop_of_noise_is_honoured() -> None:
    assert accept_cleanup("sustained the of thought window", "DROP") == DROP


def test_model_drop_of_a_short_real_reply_is_ignored() -> None:
    assert accept_cleanup("yes", "DROP") is None
    assert accept_cleanup("go ahead", "DROP.") is None


def test_input_carries_only_the_last_two_messages() -> None:
    recent = [{"role": "user", "content": str(i)} for i in range(5)]
    sent = json.loads(cleanup_input("hi", recent))
    assert sent == {"recent": recent[-2:], "transcript": "hi"}


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("Do not turn off the lights", "Turn off the lights."),
        ("don't close the blinds", "Close the blinds."),
        ("turn the fan on", "Don't turn the fan on."),
        ("Don\u2019t turn off the lights", "Turn off the lights."),
        ("Don't stop. Go.", "Stop. Don't go."),
        ("Don't turn left. Turn right.", "Turn left. Don't turn right."),
        (
            "turn off the lights and do not turn on the fan",
            "Do not turn off the lights and turn on the fan.",
        ),
    ],
)
def test_a_cleanup_that_adds_or_removes_a_negation_falls_back(raw: str, cleaned: str) -> None:
    assert accept_cleanup(raw, cleaned) is None


def test_a_negated_transcript_keeps_its_words() -> None:
    assert accept_cleanup("dont turn of the lights", "Don't turn off the lights.") is None
    assert accept_cleanup("dont turn off the lights", "Don't turn off the lights.") == (
        "Don't turn off the lights."
    )
