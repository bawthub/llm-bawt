"""A Codex turn sent to the bots' workspace (TASK-4939)."""
from __future__ import annotations

import asyncio
import json
import tomllib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent_bridge.bot_workspace import door_pass as passes
from agent_bridge.bot_workspace.door_pass import Opening, Pass, WorkspaceUnavailable
from agent_bridge.bot_workspace.relay import start_message
from agent_bridge.bot_workspace.users import home_of, project_of
from agent_bridge.computer_lock import WORKSPACE
from agent_bridge.events import AgentEventKind
from codex_bridge import workspace_run as runs
from codex_bridge.event_ops import PLACE_KEY, CodexEventMixin
from codex_bridge.rollout_usage import parse_latest_turn, reported_turn
from tests import codex_app_server_fake as fake
from tests.test_codex_app_server_send import SESSION, _published, _send, fake_codex  # noqa: F401
from tests.test_codex_bridge_usage import TURN_1, TURN_2, TURN_3, build_rollout

DOOR = "http://172.30.0.2:8790"
SECRET = "real-secret"
ENVIRONMENT = {"LLM_BAWT_TASK_TURN_CONTEXT": SECRET, "LLM_BAWT_MCP_REQUEST_CONTEXT": SECRET,
               "SOME_NEW_VARIABLE": SECRET, "CODEX_HOME": "/bridge/only"}
PLACED = "bot-7:user"  # SESSION, by the name of its bot's files
REAL = pytest.mark.real_process(reason="runs the fake codex app-server as a child process")


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    login = {"tokens": {"access_token": SECRET, "account_id": "acct", "refresh_token": SECRET}}
    monkeypatch.setattr(runs, "validate_auth_json", lambda: login)
    monkeypatch.setattr("codex_bridge.command_ops.validate_auth_json", lambda: login)
    monkeypatch.setattr(runs, "_models", AsyncMock(return_value=b'{"models":[{}]}'))


class Issued:
    """Stands in for the Claude bridge: gives passes and records what was asked."""

    def __init__(self, program="relay", up=True):
        self.program, self.up = program, up
        self.asked: list[dict[str, Opening]] = []
        self.live = 0

    @asynccontextmanager
    async def __call__(self, openings):
        if not self.up:
            raise WorkspaceUnavailable
        self.asked.append(openings)
        self.live += 1
        try:
            yield Pass("tok", DOOR, self.program)
        finally:
            self.live -= 1


async def settled(issued):
    async with asyncio.timeout(20):
        while issued.live:
            await asyncio.sleep(0.005)


def with_passes(issued, tmp_path, monkeypatch, check):
    socket = tmp_path / "door.sock"
    monkeypatch.setattr(runs, "door_pass", lambda openings: passes.door_pass(openings, socket))

    async def run():
        server = await passes.serve_passes(issued, socket)
        try:
            assert socket.stat().st_mode & 0o777 == 0o600
            return await check()
        finally:
            server.close()
    return asyncio.run(run())


def test_a_run_there_gets_a_token_and_no_secret(tmp_path, monkeypatch):
    issued = Issued()

    async def check():
        async with runs.workspace_run(SESSION, ENVIRONMENT, remote_mcp=["notes"], overrides=["a=1"]) as run:
            assert issued.live == 1
            sent = start_message(["app-server", *run.overrides], run.environment)
        await settled(issued)  # the pass ends with the block
        return run, sent

    run, sent = with_passes(issued, tmp_path, monkeypatch, check)
    assert SECRET not in json.dumps(sent) and "/bridge/only" not in json.dumps(sent)
    assert sent["env"]["BAWT_DOOR_TOKEN"] == "tok" and sent["program"] == "codex" and sent["key"] == SESSION
    assert sent["session"] == ".codex/models.json"
    assert run.cwd == str(project_of(SESSION)) and run.overrides[0] == "a=1"

    (openings,) = issued.asked
    assert set(openings) == {"model", "mcp-bawthub", "mcp-notes"}
    assert openings["model"].headers == {"Authorization": f"Bearer {SECRET}", "chatgpt-account-id": "acct"}
    assert openings["model"].calls == {("POST", "responses"), ("POST", "responses/compact")}
    assert set(openings["mcp-notes"].headers) == {"X-LLM-Bawt-Task-Turn-Context"}
    assert len(openings["mcp-bawthub"].headers) == 2


def test_every_address_codex_is_given_is_the_doors(tmp_path, monkeypatch):
    config = tomllib.loads("\n".join(runs.overrides_for(["model", "mcp-bawthub", "mcp-notes"], DOOR, "/m.json")))
    provider = config["model_providers"][config["model_provider"]]
    header = {"X-BawtHub-Door": "BAWT_DOOR_TOKEN"}
    assert provider["base_url"] == f"{DOOR}/model" and provider["env_http_headers"] == header
    assert not provider["requires_openai_auth"] and not provider["supports_websockets"]
    assert config["chatgpt_base_url"].startswith(DOOR)
    assert config["mcp_servers"] == {
        name: {"url": f"{DOOR}/mcp-{name}", "env_http_headers": header} for name in ("bawthub", "notes")}
    # Its shell and files stay on; what needs a desktop or an account is off.
    assert not any(config["features"].values()) and "shell_tool" not in config["features"]


def test_without_a_model_list_codex_uses_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "_models", AsyncMock(return_value=None))

    async def check():
        async with runs.workspace_run(SESSION, ENVIRONMENT) as run:
            return run

    run = with_passes(Issued(), tmp_path, monkeypatch, check)
    assert not any("model_catalog_json" in value for value in run.overrides)
    assert start_message([], run.environment)["session"] is None


def test_a_missing_workspace_is_a_clear_error(tmp_path, monkeypatch):
    async def check():
        async with runs.workspace_run(SESSION, ENVIRONMENT):
            pass

    with pytest.raises(WorkspaceUnavailable):
        with_passes(Issued(up=False), tmp_path, monkeypatch, check)
    with pytest.raises(WorkspaceUnavailable):  # nobody listens at all
        asyncio.run(check())


# ---- a whole send ----------------------------------------------------------


def whole_send(bridge, issued, tmp_path, monkeypatch, **extra):
    bridge._set_thread_session = AsyncMock(return_value=True)
    bridge._turn_snapshot_hook = AsyncMock()
    bridge._model_info = SimpleNamespace(get=AsyncMock(return_value={}))

    async def check():
        await _send(bridge, SimpleNamespace(xack=AsyncMock()), computer_access="locked", workspace_bot="bot-7",
                    thread_session_id="t-1", **extra)
        await settled(issued)

    with_passes(issued, tmp_path, monkeypatch, check)


@REAL
def test_a_locked_turn_runs_there_with_its_shell(tmp_path, fake_codex, monkeypatch):  # noqa: F811
    argv = tmp_path / "argv.json"
    bridge = fake_codex(mode="complete", argv=str(argv))
    issued = Issued(str(tmp_path / "codex"))
    # Only the relay can start this turn.
    monkeypatch.setattr("codex_bridge.app_server_send.codex_executable", lambda: "/nonexistent")
    whole_send(bridge, issued, tmp_path, monkeypatch)

    (done,) = _published(bridge, AgentEventKind.ASSISTANT_DONE)
    usage = done["token_usage"]
    assert (usage["input_tokens"], usage["cache_read_tokens"], usage["output_tokens"]) == (6, 4, 3)
    bridge._rollout_usage.resolve.assert_not_called()
    bridge._turn_snapshot_hook.assert_not_called()
    assert bridge._set_thread_session.await_args.kwargs["place"] == WORKSPACE
    start = next(m for m in fake.read_log(tmp_path / "received.jsonl") if m.get("method") == "thread/start")
    assert start["params"]["sandbox"] == "danger-full-access"
    assert start["params"]["cwd"] == str(project_of(PLACED))
    arguments = argv.read_text()
    assert "shell_tool" not in arguments and "enabled=false" not in arguments.replace("analytics.enabled=false", "") \
        .replace("feedback.enabled=false", "").replace("bundled.enabled=false", "")
    assert str(home_of(PLACED)) in arguments
    fake.assert_matches_schema(tmp_path)


@REAL
def test_without_the_workspace_the_turn_says_so(tmp_path, fake_codex, monkeypatch):  # noqa: F811
    bridge = fake_codex(mode="complete")
    whole_send(bridge, Issued(up=False), tmp_path, monkeypatch)
    (error,) = _published(bridge, AgentEventKind.ERROR)
    assert "workspace isn't running" in error["text"] and "OAuth" not in error["text"]
    assert not (tmp_path / "received.jsonl").exists()


# ---- what the bridge can't read there ----------------------------------------


@pytest.mark.parametrize("turns", [[TURN_1], [TURN_1, TURN_2], [TURN_1, TURN_2, TURN_3]])
def test_reported_counts_give_the_rollouts_usage(turns):
    lines, _ = build_rollout(turns)
    events = [json.loads(line)["payload"] for line in lines]
    start = max(i for i, event in enumerate(events) if event.get("type") == "task_started")
    counts = [event["info"] for event in events[start:] if event.get("type") == "token_count" and event["info"]]
    assert reported_turn(counts) == parse_latest_turn(lines) is not None
    assert reported_turn([]) is None


@pytest.mark.parametrize("place,read", [(None, True), (WORKSPACE, False)])
def test_a_picture_named_there_is_not_read_from_the_bridge(tmp_path, place, read):
    """The path is the workspace's. Here it could be any file of the bridge's."""
    picture = tmp_path / "private.png"
    picture.write_bytes(b"picture")
    bridge = CodexEventMixin()
    bridge._persist_screenshot_artifacts = AsyncMock(return_value=[])
    asyncio.run(bridge._persist_viewed_image({"id": "i-1", "path": str(picture)}, SESSION, {PLACE_KEY: place}))
    assert bridge._persist_screenshot_artifacts.called is read


def test_a_sent_picture_goes_in_the_request(tmp_path):
    attachment = {"mimeType": "image/png", "content": "aGk="}
    items, paths = CodexEventMixin()._build_prompt_input("look", [attachment], system_prompt=None, image_dir=None)
    assert items[1] == {"type": "image", "url": "data:image/png;base64,aGk="} and paths == []
