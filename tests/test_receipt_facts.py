"""The short form of a finished job that stays in a bot's chat (TASK-4937)."""
import json

from llm_bawt.ops.receipt_facts import FAILED_OUTPUT_CHARS, OUTPUT_CHARS, receipt_facts


def _job(**fields):
    return {"job_id": "job-1", "operation": "repo.test-run", "state": "succeeded", "exit_code": 0,
            "error_text": None, "args": {"suite": "focused"}, "output_tail": "", "created_at": "x",
            "requested_by": "bot", **fields}


def test_a_success_keeps_only_what_the_bot_acts_on():
    assert receipt_facts(_job()) == {
        "job_id": "job-1", "operation": "repo.test-run", "state": "succeeded", "args": {"suite": "focused"}}


def test_a_long_argument_is_counted_not_repeated():
    facts = receipt_facts(_job(args={"tests": [f"tests/test_{i}.py" for i in range(40)]}))
    assert facts["args"] == {"tests": "40 items"}


def test_passing_tests_go_and_the_failure_stays():
    lines = [f"tests/test_a.py::test_{i} PASSED [ {i % 100}%]" for i in range(500)]
    lines.insert(3, "tests/test_a.py::test_broken FAILED")
    lines += ["E   assert 1 == 2", "= 1 failed, 500 passed ="]
    facts = receipt_facts(_job(state="failed", exit_code=1, output_tail="\n".join(lines)))
    assert facts["output_tail"].splitlines() == [
        "tests/test_a.py::test_broken FAILED", "E   assert 1 == 2", "= 1 failed, 500 passed ="]
    assert facts["exit_code"] == 1 and "output_cut" not in facts


def test_warnings_go_but_the_verdict_after_them_stays():
    output = "=== warnings summary ===\nx.py:1: DeprecationWarning\n-- Docs: https://example.test\n= 3 passed ="
    assert receipt_facts(_job(output_tail=output))["output_tail"] == "= 3 passed ="


def test_long_output_keeps_whole_lines_from_the_end_and_says_so():
    output = "\n".join(f"line {i}" for i in range(2_000))
    good = receipt_facts(_job(output_tail=output))
    bad = receipt_facts(_job(state="failed", output_tail=output))
    assert len(good["output_tail"]) <= OUTPUT_CHARS < len(bad["output_tail"]) <= FAILED_OUTPUT_CHARS
    for facts in (good, bad):
        assert facts["output_cut"] is True
        assert set(facts["output_tail"].splitlines()) <= set(output.splitlines())
        assert facts["output_tail"].endswith("line 1999")


def test_a_json_record_keeps_its_short_facts():
    record = {"schema": 1, "result": "loaded", "health": "ok", "log": "y" * 5_000}
    facts = receipt_facts(_job(output_tail=json.dumps(record)))
    assert facts["output_tail"] == {"result": "loaded", "health": "ok"} and facts["output_cut"] is True


def test_a_sequence_explains_only_the_step_that_failed():
    steps = [{"op": "a", "target": "web", "state": "succeeded", "output_tail": "long"},
             {"op": "a", "target": "worker", "state": "failed", "reason": "no disk", "output_tail": "boom"}]
    assert receipt_facts(_job(state="failed", sequence={"steps": steps}))["steps"] == [
        {"op": "a", "target": "web", "state": "succeeded"},
        {"op": "a", "target": "worker", "state": "failed", "reason": "no disk", "output_tail": "boom"}]
