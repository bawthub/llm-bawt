"""TASK-1373 identity controls (from Codex review probe)."""
from types import SimpleNamespace

import pytest

from llm_bawt.utils.bot_identity import (
    MissingBotIdentity,
    configured_default_bot_id,
    require_bot_id,
)


@pytest.mark.parametrize("value", [None, "", " \t"])
def test_missing_identity_rejected(value):
    with pytest.raises(MissingBotIdentity):
        require_bot_id(value, "probe")


def test_identity_normalized():
    assert require_bot_id(" ALPHA ", "probe") == "alpha"
    assert configured_default_bot_id(SimpleNamespace(DEFAULT_BOT=" ALPHA ")) == "alpha"


@pytest.mark.parametrize("owner", ["backend", "short_term", "history", "summarizer", "task"])
def test_namespace_owners_reject_omission(owner):
    from llm_bawt.memory.postgresql import PostgreSQLMemoryBackend
    from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
    from llm_bawt.memory.summarization import HistorySummarizer
    from llm_bawt.service.tasks import Task, TaskType
    from llm_bawt.memory.history import HistoryManager

    constructors = {
        "backend": lambda: PostgreSQLMemoryBackend(None),
        "short_term": lambda: PostgreSQLShortTermManager(None),
        "history": lambda: HistoryManager(None, None),
        "summarizer": lambda: HistorySummarizer(None),
        "task": lambda: Task(task_type=next(iter(TaskType)), payload={}, user_id="system"),
    }
    with pytest.raises(MissingBotIdentity):
        constructors[owner]()

