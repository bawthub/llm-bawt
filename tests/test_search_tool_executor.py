"""The chat executor's page fetch."""

from llm_bawt.tools.executor import ToolExecutor
from llm_bawt.tools.parser import ToolCall


def test_a_failed_page_fetch_is_an_error_result() -> None:
    from llm_bawt.integrations.web_fetch.client import WebFetchClient

    executor = ToolExecutor(user_id="test-user", web_fetch_client=WebFetchClient(base_url="http://127.0.0.1:1"))
    calls = [("web_fetch", {"url": "https://example.com"}, "Cannot connect to web fetch service"),
             ("web_fetch", {"url": "ftp://example.com"}, "Invalid URL")]
    for name, arguments, problem in calls:
        result = executor.execute(ToolCall(name=name, arguments=arguments, raw_text=""))
        assert 'status="error"' in result and problem in result, name
