"""Pure §4.2 classification and §4.3 projection (TASK-2480)."""
from llm_bawt.delivery.state import EventKind as E, ItemKind as I, RunClass as R, classify, project

C, A, S, REJ, DONE, NR, UNC = E.CLAIMED, E.ACCEPTED, E.STARTED, E.REJECTED, E.DONE, E.NOT_RUN, E.UNCERTAIN


def test_never_claimed_is_not_run():
    assert classify([], run_ended=True) is R.NOT_RUN


def test_rejected_without_started_is_not_run():
    assert classify([C, A, REJ], run_ended=True) is R.NOT_RUN


def test_missing_evidence_is_never_proof():
    assert classify([C], run_ended=True) is R.UNCERTAIN
    assert classify([C, A], run_ended=True) is R.UNCERTAIN


def test_started_and_finished_ran():
    assert classify([C, A, S], run_ended=True, finished=True) is R.RAN


def test_started_then_torn_down_is_uncertain():
    assert classify([C, A, S], run_ended=True, finished=False) is R.UNCERTAIN


def test_live_until_run_ends():
    assert classify([C, A], run_ended=False) is R.LIVE
    assert classify([C, A, S], run_ended=False) is R.LIVE


def test_conflicts():
    assert classify([S, REJ], run_ended=True) is R.CONFLICT
    assert classify([S, NR], run_ended=True) is R.CONFLICT
    assert classify([DONE, UNC], run_ended=True) is R.CONFLICT


def test_projection_rows():
    assert project(I.ADDITION, [S, REJ]).last_error == "outcome_unknown: evidence_conflict"  # 1
    assert project(I.ADDITION, [C, A, S]).status == "DELIVERED"  # 2
    assert project(I.USER_ADDITION, [S]).status == "DELIVERED"
    assert project(I.START, [C, S, DONE], done_ok=True).status == "DELIVERED"  # 3
    assert project(I.ADDITION, [C, A], cancelled=True).status == "CANCELLED"  # 4
    assert project(I.START, [C], failed_reason="max attempts").last_error == "max attempts"  # 5
    p = project(I.ADDITION, [C, A], unknown_reason="stopped")  # 6
    assert (p.status, p.last_error) == ("FAILED", "outcome_unknown: stopped")
    assert project(I.ADDITION, [C, A], live=True) is None  # 7-8 keep today's status
    assert project(I.ADDITION, []).status == "QUEUED"  # 9


def test_accepted_addition_is_not_delivered():
    # The root producing output proves nothing about an accepted addition.
    assert project(I.ADDITION, [C, A], live=True) is None


def test_only_output_or_a_failed_run_proves_execution():
    """TASK-2480 (Codex r2): setup, usage and bookkeeping are not STARTED."""
    from llm_bawt.service.turn_handle import is_execution_item

    for item in ("", {"_type": "turn_usage"}, {"_type": "tool_calls_finish"},
                 {"event": "tool_result"}, {"event": "approval_required"}):
        assert not is_execution_item(item)
    # "hi" has no sentence end: the run is proven before the reader sees it.
    for item in ("hi", {"_type": "tool_call_delta"}, {"_type": "reasoning_delta", "delta": "x"},
                 {"event": "tool_call"}, RuntimeError("upstream closed")):
        assert is_execution_item(item)
