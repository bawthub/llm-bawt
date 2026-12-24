"""Which stream items prove that a turn's run executed."""
from llm_bawt.service.turn_handle import is_execution_item


def test_only_output_or_a_failed_run_proves_execution():
    """TASK-2480 (Codex r2): setup, usage and bookkeeping are not STARTED."""
    for item in ("", {"_type": "turn_usage"}, {"_type": "tool_calls_finish"},
                 {"event": "tool_result"}, {"event": "approval_required"}):
        assert not is_execution_item(item)
    # "hi" has no sentence end: the run is proven before the reader sees it.
    for item in ("hi", {"_type": "tool_call_delta"}, {"_type": "reasoning_delta", "delta": "x"},
                 {"event": "tool_call"}, RuntimeError("upstream closed")):
        assert is_execution_item(item)
