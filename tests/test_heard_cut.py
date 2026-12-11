"""TASK-2992: cutting a spoken reply to the part the user heard."""
from llm_bawt.memory.heard_cut import PendingCuts, apply_pending_cut, heard_text, PENDING_CUTS


def test_cut_snaps_back_to_word_start():
    text = "Hello there, how are you today?"
    # Offset 15 is inside "how": the half-heard word goes.
    assert heard_text(text, 15) == "Hello there,—"


def test_cut_on_a_boundary_keeps_the_last_word():
    text = "Hello there, how are you"
    assert heard_text(text, 12) == "Hello there,—"
    assert heard_text(text, 13) == "Hello there,—"


def test_cut_at_or_past_the_end_changes_nothing():
    assert heard_text("All done.", 9) is None
    assert heard_text("All done.  ", 9) is None
    assert heard_text("All done.", 50) is None


def test_cut_before_anything_heard_leaves_only_the_mark():
    assert heard_text("Hello there", 0) == "—"
    assert heard_text("Hello there", 3) == "—"


def test_pending_cut_applies_once():
    cuts = PendingCuts()
    cuts.put("m1", 5)
    assert cuts.take("m1") == 5
    assert cuts.take("m1") is None
    assert cuts.take(None) is None


def test_apply_pending_cut_on_final_write():
    PENDING_CUTS.put("msg-a", 6)
    assert apply_pending_cut("msg-a", "Hello world and more") == "Hello—"
    assert apply_pending_cut("msg-a", "Hello world and more") == "Hello world and more"
