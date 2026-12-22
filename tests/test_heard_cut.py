"""TASK-2992: cutting a spoken reply to the part the user heard."""
from llm_bawt.memory.heard_cut import PendingCuts, apply_pending_cut, heard_text, PENDING_CUTS

M = "— (interrupted by user)"


def test_mark_says_the_user_interrupted():
    assert heard_text("Hello there, how are you", 13) == "Hello there,— (interrupted by user)"


def test_cut_snaps_back_to_word_start():
    text = "Hello there, how are you today?"
    # Offset 15 is inside "how": the half-heard word goes.
    assert heard_text(text, 15) == f"Hello there,{M}"


def test_cut_on_a_boundary_keeps_the_last_word():
    text = "Hello there, how are you"
    assert heard_text(text, 12) == f"Hello there,{M}"
    assert heard_text(text, 13) == f"Hello there,{M}"


def test_cut_at_or_past_the_end_changes_nothing():
    assert heard_text("All done.", 9) is None
    assert heard_text("All done.  ", 9) is None
    assert heard_text("All done.", 50) is None


def test_cut_before_anything_heard_leaves_only_the_mark():
    assert heard_text("Hello there", 0) == M
    assert heard_text("Hello there", 3) == M


def test_second_cut_keeps_one_mark():
    cut = heard_text("Hello there, how are you today?", 15)
    # Inside or past the existing mark: unchanged.
    assert heard_text(cut, len(cut) - 3) is None
    assert heard_text(cut, len("Hello there,")) is None
    assert heard_text(cut, 200) is None
    # Earlier than the first cut: one mark, at the new place.
    assert heard_text(cut, 6) == f"Hello{M}"


def test_pending_cut_applies_once():
    cuts = PendingCuts()
    cuts.put("m1", 5)
    assert cuts.take("m1") == (5, None)
    assert cuts.take("m1") is None
    assert cuts.take(None) is None


def test_apply_pending_cut_on_final_write():
    PENDING_CUTS.put("msg-a", 6)
    assert apply_pending_cut("msg-a", "Hello world and more") == f"Hello{M}"
    assert apply_pending_cut("msg-a", "Hello world and more") == "Hello world and more"


def _bounded(offset: int, before: str, after: str) -> str:
    PENDING_CUTS.put("msg-b", offset)
    PENDING_CUTS.bound("msg-b", len(before.encode("utf-16-le")) // 2)
    return apply_pending_cut("msg-b", before + after)


def test_talking_during_a_tool_keeps_the_answer_that_follows():
    # TASK-3806: nothing said yet, or all of it already heard.
    assert _bounded(0, "", "Pineapple.") == "Pineapple."
    assert _bounded(12, "Running it. ", "\n\nPineapple.") == "Running it. \n\nPineapple."


def test_a_cut_before_the_next_message_leaves_the_answer_alone():
    assert _bounded(6, "Hello 🐘 world", "\n\nPineapple.") == f"Hello{M}\n\nPineapple."


def test_bounding_without_a_cut_does_nothing():
    PENDING_CUTS.bound("msg-c", 4)
    PENDING_CUTS.bound(None, 4)
    assert apply_pending_cut("msg-c", "Hello world") == "Hello world"
