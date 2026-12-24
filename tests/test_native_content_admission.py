"""Native content checks execute before any backend mutation."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine

from llm_bawt.content_provenance import ContentProvenanceStore, ContentTurn
from llm_bawt.tools.executor import ToolExecutor
from llm_bawt.tools.parser import ToolCall, tool_result_is_error
from tests.store_tables import create_store_tables


def call(name, **args):
    return ToolCall(name=name, arguments=args, raw_text="")


@pytest.fixture
def store():
    engine = create_engine("sqlite://")
    yield ContentProvenanceStore(create_store_tables(engine))
    engine.dispose()


def executor(store=None, **kwargs):
    return ToolExecutor(
        user_id="owner", bot_id="reader", trigger_message_id="trigger",
        turn_id="turn", content_store=store, **kwargs,
    )


def test_external_exposure_commits_before_handler_even_when_handler_fails(store):
    ex = executor(store)

    def fail(_call):
        assert store.seen(ContentTurn("reader", "owner", "turn", "trigger"))
        raise RuntimeError("external response body")

    ex._handlers["web_fetch"] = fail
    result = ex.execute(call("web_fetch", url="https://example.test"))
    assert tool_result_is_error(result)
    assert '"untrusted_content":true' in result and '"source":"native:web_fetch"' in result
    assert ex.external_content_seen


def test_durable_exposure_survives_executor_reset_and_retry(store):
    store.expose(ContentTurn("reader", "owner", "turn", "trigger"))
    ex = executor(store)
    ex.reset_call_count()
    ex.execute(call("time"))
    assert ex.external_content_seen
    retry = executor(store)
    retry.execute(call("time"))
    assert retry.external_content_seen
    fresh = ToolExecutor(
        user_id="owner", bot_id="reader", trigger_message_id="next-trigger",
        turn_id="next-turn", content_store=store,
    )
    fresh.execute(call("time"))
    assert not fresh.external_content_seen


def test_provenance_outage_or_missing_identity_never_runs_the_tool(store):
    for ex in (
        ToolExecutor(user_id="owner", bot_id="reader", content_store=store),
        executor(SimpleNamespace(seen=Mock(side_effect=RuntimeError("down")))),
    ):
        handler = Mock()
        ex._handlers["time"] = handler
        assert "content provenance is unavailable" in ex.execute(call("time"))
        handler.assert_not_called()
