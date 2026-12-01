"""Vendor harness telemetry is off by default on every turn (TASK-2683)."""
from __future__ import annotations

import pytest

from agent_bridge.harness_telemetry import (
    CLAUDE_TELEMETRY_OFF_ENV,
    CODEX_TELEMETRY_OFF_OVERRIDES,
    OPT_IN_ENV,
    claude_telemetry_env,
    codex_telemetry_overrides,
    harness_telemetry_enabled,
)
from claude_code_bridge.native_auth import LegacyNativeRoute
from claude_code_bridge.send_stream import ClaudeStreamMixin
from codex_bridge import app_server, exec_patch
from llm_bawt.service.providers import claude_sub


@pytest.fixture(autouse=True)
def _no_inherited_opt_in(monkeypatch):
    monkeypatch.delenv(OPT_IN_ENV, raising=False)


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "maybe"])
def test_off_unless_explicitly_opted_in(value):
    env = {OPT_IN_ENV: value}
    assert not harness_telemetry_enabled(env)
    assert claude_telemetry_env(env) == {"DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1"}
    assert codex_telemetry_overrides(env) == ("analytics.enabled=false", "feedback.enabled=false")


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_opt_in_restores_vendor_defaults(value):
    env = {OPT_IN_ENV: value}
    assert harness_telemetry_enabled(env)
    assert claude_telemetry_env(env) == {}
    assert codex_telemetry_overrides(env) == ()


def test_returned_env_is_a_copy():
    claude_telemetry_env()["DISABLE_TELEMETRY"] = "0"
    assert CLAUDE_TELEMETRY_OFF_ENV["DISABLE_TELEMETRY"] == "1"


def _sdk_env(*, use_proxy: bool) -> dict:
    bridge = ClaudeStreamMixin()
    bridge._proxy_base_url = "http://127.0.0.1:9"
    return bridge._build_sdk_env(
        use_proxy=use_proxy,
        model="openai_chatgpt/gpt-5" if use_proxy else "claude-opus-5-5",
        subagent_model=None, force_refresh=False, bot_id="b", session_key="b:u",
        thread_session_id="t", request_id="r",
        native_route=None if use_proxy else LegacyNativeRoute(),
    )


@pytest.mark.parametrize("use_proxy", [False, True])
def test_claude_sdk_env_disables_telemetry_on_every_route(use_proxy, monkeypatch):
    monkeypatch.setattr("claude_code_bridge.send_stream.ClaudeStreamMixin._oauth_gateway_base_url",
                        lambda self, route: None)
    env = _sdk_env(use_proxy=use_proxy)
    assert env["DISABLE_TELEMETRY"] == "1"
    assert env["DISABLE_ERROR_REPORTING"] == "1"
    assert "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC" not in env


def test_claude_sdk_env_opt_in(monkeypatch):
    monkeypatch.setenv(OPT_IN_ENV, "1")
    monkeypatch.setattr("claude_code_bridge.send_stream.ClaudeStreamMixin._oauth_gateway_base_url",
                        lambda self, route: None)
    env = _sdk_env(use_proxy=False)
    assert "DISABLE_TELEMETRY" not in env
    assert "DISABLE_ERROR_REPORTING" not in env


class _Spawned(Exception):
    pass


async def _spawned_argv(monkeypatch, overrides) -> tuple:
    seen = {}

    async def fake_exec(*argv, **_kw):
        seen["argv"] = argv
        raise _Spawned

    monkeypatch.setattr(app_server.asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(_Spawned):
        await app_server.spawn_app_server("codex", overrides=overrides, env={}, cwd=None, timeout=1)
    return seen["argv"]


@pytest.mark.asyncio
async def test_codex_app_server_gets_telemetry_off_before_turn_overrides(monkeypatch):
    argv = await _spawned_argv(monkeypatch, ("a=1",))
    assert argv == ("codex",
                    "--config", "analytics.enabled=false",
                    "--config", "feedback.enabled=false",
                    "--config", "a=1", "app-server")


@pytest.mark.asyncio
async def test_codex_app_server_opt_in(monkeypatch):
    monkeypatch.setenv(OPT_IN_ENV, "1")
    argv = await _spawned_argv(monkeypatch, ())
    assert argv == ("codex", "app-server")


@pytest.mark.asyncio
async def test_codex_exec_gets_telemetry_off(monkeypatch):
    from openai_codex_sdk import exec as exec_mod

    seen = {}

    async def fake_exec(*argv, **_kw):
        seen["argv"] = argv
        raise _Spawned

    monkeypatch.setattr(exec_mod.CodexExec, "run", exec_mod.CodexExec.run)
    exec_patch.install()
    monkeypatch.setattr(exec_patch.asyncio, "create_subprocess_exec", fake_exec)
    token = exec_patch.CONFIG_OVERRIDES.set(("skills.bundled.enabled=false",))
    try:
        runner = exec_mod.CodexExec(executable_path="codex", env={})
        with pytest.raises(_Spawned):
            async for _ in runner.run(exec_mod.CodexExecArgs(input="hi")):
                pass
    finally:
        exec_patch.CONFIG_OVERRIDES.reset(token)
    argv = list(seen["argv"])
    assert argv[1:3] == ["exec", "--experimental-json"]
    pairs = [argv[i + 1] for i, part in enumerate(argv) if part == "--config"]
    assert pairs[:2] == list(CODEX_TELEMETRY_OFF_OVERRIDES)
    assert "skills.bundled.enabled=false" in pairs


class _Execd(BaseException):
    """Escapes the login child's ``except Exception`` like a real exec would."""


def test_claude_sign_in_cli_runs_with_telemetry_off(monkeypatch, tmp_path):
    seen = {}

    def fake_execv(binary, argv):
        seen["env"] = dict(claude_sub.os.environ)
        seen["argv"] = argv
        raise _Execd

    monkeypatch.setattr(claude_sub.os, "environ", {"HOME": str(tmp_path)})
    monkeypatch.setattr(claude_sub.os, "execv", fake_execv)
    monkeypatch.setattr(claude_sub.os, "_exit", lambda code: pytest.fail(f"child exited {code}"))
    monkeypatch.setattr(claude_sub.pty, "fork", lambda: (0, -1))  # run the child branch
    monkeypatch.setattr(claude_sub, "_reap", lambda: None)
    monkeypatch.setattr(claude_sub, "_claude_binary", lambda: "/bin/claude-fixture")
    adapter = claude_sub.ClaudeSubAdapter.__new__(claude_sub.ClaudeSubAdapter)
    monkeypatch.setattr(adapter, "_login_config_dir", lambda: tmp_path / "login")

    with pytest.raises(_Execd):
        adapter.start_cli_login()

    assert seen["argv"] == ["/bin/claude-fixture", "setup-token"]
    assert seen["env"]["DISABLE_TELEMETRY"] == "1"
    assert seen["env"]["DISABLE_ERROR_REPORTING"] == "1"
