"""A Claude turn sent to the bots' workspace (TASK-4939)."""
from __future__ import annotations

import asyncio
import json
import os

import pytest
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

from agent_bridge import computer_lock as lock
from agent_bridge.bot_workspace.hub import WorkspaceHub
from agent_bridge.bot_workspace.relay import start_message
from agent_bridge.bot_workspace.users import home_of
from agent_bridge.continuity import SeedFraming
from claude_code_bridge import workspace_sessions
from claude_code_bridge.native_auth import GATEWAY_LOGIN
from claude_code_bridge.session_ops import ClaudeSessionMixin
from claude_code_bridge.tool_hooks import ClaudeToolHooksMixin
from claude_code_bridge.workspace_door import Door
from claude_code_bridge.workspace_turn import Workspace, WorkspaceUnavailable, openings_for
from tests.test_computer_lock import claude_options

KEY = "sample:alice:main"
GATEWAY = "http://127.0.0.1:4999/claude-oauth/account/2"
SECRET = "real-secret"
ENV = {
    "ANTHROPIC_BASE_URL": GATEWAY, "CLAUDE_CODE_OAUTH_TOKEN": GATEWAY_LOGIN, "ANTHROPIC_API_KEY": "",
    "LLM_BAWT_TASK_TURN_CONTEXT": SECRET, "SOME_NEW_VARIABLE": SECRET,
}


def options(**overrides):
    return claude_options(computer_locked=True, task_turn_capability=SECRET,
                          **{"sdk_env": ENV, "stderr": lambda line: None, **overrides})


def sent(built):
    """What the relay sends over for these options."""
    command = SubprocessCLITransport(prompt="", options=built)._build_command()
    return start_message(command[1:], {**os.environ, "POSTGRES_PASSWORD": SECRET, **built.env})


@pytest.fixture
def workspace(tmp_path):
    hub = WorkspaceHub("s3", port=0, socket=tmp_path / "hub.sock")
    hub.address = "172.30.0.2"
    made = Workspace(hub, Door(), door_port=0)

    def use(check):
        async def run():
            await made.start()
            try:
                return check(made)
            finally:
                await made.close()
        return asyncio.run(run())
    return use


def test_a_turn_there_has_its_shell_and_only_a_token(workspace):
    def check(made):
        with made.turn(options(), KEY) as built:
            return built, sent(built), dict(made._door._grants)
    built, start, grants = workspace(check)
    assert SECRET not in json.dumps(start)
    assert start["program"] == "claude" and start["key"] == KEY and start["session"] is None
    assert built.tools is None and not built.verbatim_prompts and built.strict_mcp_config
    assert "disableSkillShellExecution" not in json.loads(built.settings)
    (token, grant), = grants.items()
    assert token in start["env"]["ANTHROPIC_CUSTOM_HEADERS"]
    assert start["env"]["ANTHROPIC_BASE_URL"].startswith("http://172.30.0.2:")
    assert start["env"]["CLAUDE_CONFIG_DIR"] == f"{home_of(KEY)}/.claude"
    assert grant.openings["model"].upstream == GATEWAY
    assert set(grant.openings) == {"model", "mcp-bawthub"}  # no server from inside the home network
    assert grant.openings["mcp-bawthub"].headers["X-LLM-Bawt-Task-Turn-Context"] == SECRET


def test_workspace_preserves_privacy_defaults(workspace):
    from agent_bridge.harness_telemetry import claude_telemetry_env

    privacy = claude_telemetry_env({})

    def check(made):
        with made.turn(options(sdk_env={**ENV, **privacy}), KEY) as built:
            return sent(built)

    assert privacy.items() <= workspace(check)["env"].items()


def test_the_token_ends_with_the_turn(workspace):
    def check(made):
        with pytest.raises(RuntimeError, match="turn failed"), made.turn(options(), KEY):
            raise RuntimeError("turn failed")
        return dict(made._door._grants)
    assert workspace(check) == {}


def test_a_real_login_never_crosses(workspace):
    def check(made):
        with made.turn(options(sdk_env={**ENV, "ANTHROPIC_API_KEY": SECRET}), KEY) as built:
            return sent(built)
    assert workspace(check)["env"]["ANTHROPIC_API_KEY"] == ""


def test_without_the_gateway_the_turn_is_refused():
    with pytest.raises(RuntimeError, match="local proxy"):
        openings_for(options(sdk_env={"CLAUDE_CODE_OAUTH_TOKEN": SECRET}))


def test_a_proxied_turn_may_only_use_its_own_models():
    env = {**ENV, "ANTHROPIC_CUSTOM_HEADERS": "X-One: a: b\nX-Two: c", "CLAUDE_CODE_SUBAGENT_MODEL": "local/small"}
    model = openings_for(options(sdk_env=env, model="local/big"))["model"]
    assert model.headers == {"X-One": "a: b", "X-Two": "c"} and model.models == {"local/big", "local/small"}


def test_a_resumed_turn_reads_the_hooks_first_and_can_bring_its_session(workspace, tmp_path):
    def check(made):
        with made.turn(options(resume_id="sid"), KEY, tmp_path / "copy.jsonl") as built:
            return sent(built)
    start = workspace(check)
    assert "--await-initialize" in start["argv"]
    assert start["session"] == ".claude/projects/-workspace-sample-alice/sid.jsonl"


def test_a_missing_workspace_is_a_clear_error(workspace, monkeypatch):
    monkeypatch.setattr("agent_bridge.bot_workspace.hub.WAIT_SECONDS", 0.01)
    with pytest.raises(WorkspaceUnavailable, match="workspace isn't running"):
        asyncio.run(Workspace(WorkspaceHub("s3"), Door()).ready())


def test_history_for_a_workspace_session_stays_out_of_the_bridges_own(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    class Bridge(ClaudeSessionMixin):
        _cwd = "/app"
        stored: dict = {}

        async def _set_thread_session(self, *args, place=None, **kwargs):
            self.stored["place"] = place
            return True

        async def _record_continuity_receipt(self, *args, **kwargs):
            pass

    stats = asyncio.run(Bridge()._seed_new_session(
        "sample", "m", injected=[{"role": "user", "content": "hello"}], thread_session_id="t",
        framing=SeedFraming(briefing="b {messages}", ack="ok"), workspace_key=KEY))
    path = workspace_sessions.find(stats["session_id"])
    assert path.parent.name == "-workspace-sample-alice" and Bridge.stored == {"place": lock.WORKSPACE}
    assert json.loads(path.read_text().splitlines()[0])["cwd"] == "/workspace/sample/alice"
    assert not (tmp_path / ".claude" / "projects").exists()


@pytest.mark.parametrize("locked, tool, refused, watches", [
    (True, "Read", False, False), (True, "mcp__bawthub__ops_run", True, False),
    (True, "mcp__other__thing", True, False), (False, "Read", False, True),
])
def test_what_a_turn_may_call_and_whose_files_are_watched(locked, tool, refused, watches):
    class Bridge(ClaudeToolHooksMixin):
        _app_api_url = ""
        watched: list = []

        def _publish_event(self, *args, **kwargs):
            pass

        async def _observe_tool_for_turn_snapshot(self, *args):
            self.watched.append(tool)

    hook = Bridge()._make_pre_tool_use_hook(
        request_id="r", session_key=KEY, seq_holder=[0], computer_locked=locked)
    answer = asyncio.run(hook({"tool_name": tool, "tool_input": {}}, "t", None))
    assert (answer != {}) is refused and bool(Bridge.watched) is watches
