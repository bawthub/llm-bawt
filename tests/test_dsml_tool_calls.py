"""TASK-3471: DeepSeek DSML tool calls left in reply text run as tool calls;
web_fetch errors carry Crawl4AI's reason."""

import json
from types import SimpleNamespace

from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.tools.formats.dsml import held_suffix_start, parse_dsml_tool_calls

# Scout's leaked reply, verbatim: full-width bars, spaces, opener missing "function_".
LEAKED = (
    "<｜DSML｜ calls>\n"
    "<｜DSML｜ invoke name=\"x_search\">\n"
    "<｜DSML｜ parameter name=\"query\" string=\"true\">VODKA GTA 6 Xbox build</｜DSML｜ parameter>\n"
    "<｜DSML｜ parameter name=\"limit\" string=\"false\">10</｜DSML｜ parameter>\n"
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>"
)


def test_parses_scouts_leaked_markup():
    calls, rest = parse_dsml_tool_calls("Let me check.\n\n" + LEAKED)
    assert rest == "Let me check."
    assert [c["function"]["name"] for c in calls] == ["x_search"]
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "query": "VODKA GTA 6 Xbox build", "limit": 10}


def test_parses_canonical_ascii_multiple_invokes():
    text = (
        "<|DSML|function_calls>"
        "<|DSML|invoke name=\"a\"><|DSML|parameter name=\"q\" string=\"true\">x</|DSML|parameter></|DSML|invoke>"
        "<|DSML|invoke name=\"b\"></|DSML|invoke>"
        "</|DSML|function_calls>"
    )
    calls, rest = parse_dsml_tool_calls(text)
    assert [c["function"]["name"] for c in calls] == ["a", "b"]
    assert rest == ""


def test_plain_text_untouched():
    assert parse_dsml_tool_calls("a < b and <｜DSML｜ nothing") == ([], "a < b and <｜DSML｜ nothing")
    assert held_suffix_start("hello <｜DS") == 6
    assert held_suffix_start("a < b") == 5


def _chunk(text):
    delta = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class _Client(OpenAIClient):
    effective_max_tokens = 100


def _client(pieces):
    client = _Client.__new__(_Client)
    client.model = "deepseek-test"
    client.config = SimpleNamespace(TEMPERATURE=0.5, TOP_P=1.0)
    client._prepare_api_messages = lambda messages: []
    client._initial_token_param_key = lambda: "max_tokens"
    client._set_token_param = lambda payload, key, value: None
    client._model_supports_temperature_top_p = lambda: False
    client._chat_create_with_fallback = lambda payload: iter(pieces)
    client._usage_chunks = lambda stream: (_chunk(p) for p in stream)
    return client


def test_stream_holds_back_dsml_and_yields_tool_call():
    text = "Let me check.\n\n" + LEAKED
    pieces = [text[i:i + 3] for i in range(0, len(text), 3)]
    items = list(_client(pieces).stream_with_tools([], tools_schema=[{}]))
    visible = "".join(i for i in items if isinstance(i, str))
    assert "DSML" not in visible
    assert visible.strip() == "Let me check."
    final = items[-1]
    assert final["tool_calls"][0]["function"]["name"] == "x_search"
    assert "DSML" not in final["content"]


def test_stream_plain_text_passes_through():
    text = "Use a < b, then <b>bold</b>."
    items = list(_client([text[i:i + 2] for i in range(0, len(text), 2)]).stream_with_tools([]))
    assert "".join(items) == text


def test_web_fetch_error_names_crawl4ai_detail():
    import httpx

    from llm_bawt.integrations.web_fetch.client import WebFetchClient

    request = httpx.Request("POST", "http://crawl4ai/crawl")
    response = httpx.Response(
        500, request=request,
        json={"detail": "Crawl request failed: Blocked by anti-bot protection: HTTP 403"})
    error = httpx.HTTPStatusError("500", request=request, response=response)
    client = WebFetchClient.__new__(WebFetchClient)
    assert client._handle_http_error(error) == (
        "Error: Crawl4AI HTTP 500: Crawl request failed: Blocked by anti-bot protection: HTTP 403")
    bare = httpx.HTTPStatusError(
        "502", request=request, response=httpx.Response(502, request=request, text="bad gateway"))
    assert client._handle_http_error(bare) == "Error: Crawl4AI HTTP 502"
