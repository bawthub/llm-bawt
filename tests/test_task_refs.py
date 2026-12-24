"""One parser reads a card reference the same way everywhere (TASK-3991)."""
import pytest

from llm_bawt.recall.contracts import RecallRequest
from llm_bawt.task_refs import short_task_ref, task_ref

CUID = "cm1abcdefghijklmnopqrstu"


@pytest.mark.parametrize("raw,expected", [
    ("TASK-3705", "TASK-3705"), (" task-7 ", "TASK-7"), (CUID, CUID),
    ("/tasks/tasks/TASK-1", None), ("TASK-", None), ("TASK-1\nTASK-2", None),
    ("", None), (None, None), (7, None),
])
def test_task_ref(raw, expected):
    assert task_ref(raw) == expected


def test_short_task_ref_refuses_a_database_id():
    assert short_task_ref("task-7") == "TASK-7"
    assert short_task_ref(CUID) is None


def test_recall_accepts_a_lower_case_reference():
    request = RecallRequest(query="why", task_ids=("task-12", "TASK-12"))
    assert request.task_ids == ("TASK-12",)
