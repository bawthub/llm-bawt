"""Hermetic adapter, scrubber and catalog contract checks."""
import json
from types import SimpleNamespace

import pytest

from llm_bawt.bot_access import BotAccessError
from llm_bawt.mcp_server import tool_call_tools as tools
from llm_bawt.retrieval.tool_call_scrub import MASK, arguments_view, scrub, scrub_text


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.parametrize("key", ["token", "nestedSecret", "PASSWORD", "api_key",
                                     "Authorization", "Cookie", "credential"])
def test_nested_secret_keys(key):
    assert scrub({"nested": [{key: "synthetic"}]}, field_chars=100) == {
        "nested": [{key: MASK}]}


@pytest.mark.parametrize("value", [
    "Bearer synthetic-token", "sk-syntheticabcdefgh", "ghp_syntheticabcdef",
    "github_pat_synthetic", "xoxb-synthetic123", "eyJabc.eyJdef.signature",
    "gho_syntheticabcdef", "ghs_syntheticabcdef", "xai-syntheticabcdefghijklmn",
    "hf_syntheticabcdefghijklm", "AIzasyntheticabcdefghijklmnopqrstuvw",
    "PRIVATE_KEY=synthetic", "ENCRYPTION_KEY=synthetic", "AWS_SECRET_ACCESS_KEY=synthetic",
    "X-LLM-Bawt-Key: synthetic",
    "TOKEN=synthetic", "password='some secret'", '"api_key": "synthetic"',
])
def test_free_text_patterns(value):
    assert "synthetic" not in scrub_text("run " + value)


@pytest.mark.parametrize("value,secret", [
    ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
    ("Authorization: token abc123secret", "abc123secret"),
    ("curl -H 'Authorization: Basic dXNlcjpwYXNz' host", "dXNlcjpwYXNz"),
    ('curl -H "Authorization: token abc123secret" host', "abc123secret"),
    ('Authorization="Basic dXNlcjpwYXNz"', "dXNlcjpwYXNz"),
    ("cmd --token abc123secret --safe keep", "abc123secret"),
    ('cmd --password "two words" --safe keep', "two words"),
    ("cmd --api-key 'abc123secret' --safe keep", "abc123secret"),
    ("postgres://user:hunter2@host/db", "hunter2"),
    ("https://user:abc123secret@example.test/path", "abc123secret"),
    ("curl -u user:abc123secret host", "abc123secret"),
    ("curl --user='user:abc123secret' host", "abc123secret"),
    ("sshpass -p abc123secret ssh host", "abc123secret"),
    ('curl --user "user:first abc123secret last" host', "abc123secret"),
    ("curl -u 'user:first abc123secret' host", "abc123secret"),
    ("curl -sSu 'user:first abc123secret' host", "abc123secret"),
    ("curl -u user:'first abc123secret' host", "abc123secret"),
    ("curl -u user:first\\ abc123secret host", "abc123secret"),
    ("curl -u 'user:first abc123secret", "abc123secret"),
    ('curl -u "user:a\\"b abc123secret" host', "abc123secret"),
    ('ssh host "curl -u \\"user:first abc123secret\\" x"', "abc123secret"),
    ("curl --proxy-user 'user:first abc123secret' host", "abc123secret"),
    ("sshpass -p 'first abc123secret' ssh host", "abc123secret"),
    ('ssh host "cmd --password \\"first abc123secret\\" x"', "abc123secret"),
    ('ssh host "DB_PASSWORD=\\"first abc123secret\\" cmd"', "abc123secret"),
    ("DB_PASSWORD=first\\ abc123secret cmd", "abc123secret"),
    ("cmd --password first\\ abc123secret x", "abc123secret"),
    ('curl -d "{\\"password\\": \\"abc123secret\\"}" host', "abc123secret"),
    ("-----BEGIN PRIVATE KEY-----\nabc123secret\n-----END PRIVATE KEY-----", "abc123secret"),
])
def test_review_secret_shapes_in_args_and_results(value, secret):
    assert secret not in scrub_text(value)
    for raw in (json.dumps({"command": value}), value):
        # Arguments and result bodies both use this view.
        view = arguments_view(raw, field_chars=1000, max_chars=2000)
        assert secret not in json.dumps(view)


def test_review_scrubbing_preserves_nonsecret_context():
    assert scrub_text("Authorization: Basic abc123secret") == "Authorization: " + MASK
    assert scrub_text("cmd --token abc123secret --safe keep") == f"cmd --token {MASK} --safe keep"
    assert scrub_text("postgres://user:hunter2@host/db") == f"postgres://{MASK}@host/db"
    assert scrub_text("curl -u user:hunter2 host") == f"curl -u user:{MASK} host"
    assert scrub_text("sudo -u user env") == "sudo -u user env"


def test_aws_key_ids_are_scrubbed_and_ordinary_key_names_kept():
    assert "AKIA" not in scrub_text("id AKIAABCDEFGHIJKLMNOP here")
    text = "session_key=abc:main idempotency_key=job-1 cache_key=v2 xai-oauth"
    assert scrub_text(text) == text


def test_structure_and_per_field_clipping():
    view = arguments_view(json.dumps({"path": "/actual/file", "long": "a" * 200}),
                          field_chars=30, max_chars=300)
    assert view["value"]["path"] == "/actual/file"
    assert len(view["value"]["long"]) == 30 and view["truncated"]
    assert "synthetic" not in str(arguments_view('{"token": "synthetic',
                                               field_chars=100, max_chars=100))


@pytest.mark.anyio
async def test_adapter_requires_trusted_caller(monkeypatch):
    def deny(*args):
        raise BotAccessError("caller_unavailable")
    monkeypatch.setattr(tools, "_caller", deny)
    monkeypatch.setattr(tools, "_runtime", lambda: pytest.fail("caller precedes source"))
    assert json.loads(await tools.tool_calls())["reason"] == "caller_unavailable"


@pytest.mark.anyio
async def test_fresh_resolve_and_forward(monkeypatch):
    resolved, looked_up = [], []
    caller = object()
    monkeypatch.setattr(tools, "_caller", lambda *args: (caller, "trigger"))
    async def resolve(value):
        resolved.append(value)
        return "fresh access"
    def lookup(access, request, *, trigger_id):
        looked_up.append((access, request, trigger_id))
        return '{"status":"ok"}'
    monkeypatch.setattr(tools, "_runtime", lambda: (
        SimpleNamespace(resolve=resolve), SimpleNamespace(lookup=lookup)))
    for _ in range(2):
        assert await tools.tool_calls(id=42, include_result=True) == '{"status":"ok"}'
    assert resolved == [caller, caller]
    assert all(access == "fresh access" and request.id == 42 and request.include_result
               and trigger == "trigger" for access, request, trigger in looked_up)


@pytest.mark.anyio
async def test_sanitized_failure_and_bad_time(monkeypatch):
    monkeypatch.setattr(tools, "_caller", lambda *args: ("caller", None))
    monkeypatch.setattr(tools, "_runtime", lambda: (_ for _ in ()).throw(RuntimeError("secret detail")))
    assert json.loads(await tools.tool_calls())["reason"] == "source_unavailable"
    assert json.loads(await tools.tool_calls(since="bad"))["reason"] == "invalid_request"


@pytest.mark.parametrize("values", [
    {"id": 1, "turn_id": "turn"}, {"id": 1, "since": 1},
    {"id": 1, "errors_only": True}, {"include_result": True}, {"limit": 0},
    {"max_chars": 9000}, {"before": "x" * 200},
])
def test_invalid_combinations_fail_before_io(values):
    from llm_bawt.retrieval.tool_calls import CallRequest, ToolCallLookup
    with pytest.raises(ValueError):
        ToolCallLookup(None).lookup(None, CallRequest(**values))


@pytest.mark.anyio
async def test_guessed_or_filtered_id_gets_hint(monkeypatch):
    """TASK-3579: models guessed ids or mixed id with filters; the reply says how to list."""
    monkeypatch.setattr(tools, "_caller", lambda *args: ("caller", None))
    async def resolve(value):
        return "access"
    monkeypatch.setattr(tools, "_runtime", lambda: (
        SimpleNamespace(resolve=resolve),
        SimpleNamespace(lookup=lambda *a, **k: '{"status":"not_found"}')))
    missing = json.loads(await tools.tool_calls(id=999999999))
    assert missing == {"status": "not_found", "hint": tools.ID_HINT}
    monkeypatch.setattr(tools, "_runtime", lambda: (
        SimpleNamespace(resolve=resolve), tools.ToolCallLookup(engine=None)))
    mixed = json.loads(await tools.tool_calls(id=1, tool_name="Bash"))
    assert mixed["reason"] == "invalid_request" and mixed["hint"] == tools.ID_HINT
    assert "hint" not in json.loads(await tools.tool_calls(since="bad"))


@pytest.mark.anyio
@pytest.mark.parametrize("pgcode,reason", [("57014", "timeout"), ("08006", "source_unavailable")])
async def test_statement_timeout_is_reported_as_timeout(monkeypatch, pgcode, reason):
    """TASK-3719: a query past its budget said source_unavailable."""
    from sqlalchemy.exc import OperationalError

    class _Pg(Exception):
        pass

    _Pg.pgcode = pgcode

    async def resolve(value):
        return "access"

    def lookup(*args, **kwargs):
        raise OperationalError("SELECT 1", {}, _Pg("canceled"))

    monkeypatch.setattr(tools, "_caller", lambda *args: ("caller", None))
    monkeypatch.setattr(tools, "_runtime", lambda: (
        SimpleNamespace(resolve=resolve), SimpleNamespace(lookup=lookup)))
    assert json.loads(await tools.tool_calls(since="4d"))["reason"] == reason
