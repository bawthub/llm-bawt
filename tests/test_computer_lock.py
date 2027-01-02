"""TASK-4073: a locked turn runs in the workspace, without BawtHub's tools that reach the computer."""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from agent_bridge import computer_lock as lock
from agent_bridge.bot_workspace.users import private_key
from agent_bridge.chat_command import ChatSendCommand
from agent_bridge.command_publisher import CommandPublisherMixin
from agent_bridge.private_home import session_digest
from agent_bridge.publisher import COMMANDS_STREAM
from claude_code_bridge.send_stream import ClaudeStreamMixin
from llm_bawt import computer_access as access
from llm_bawt.bawthub_auth import TokenCheck
from llm_bawt.mcp_server import computer_tools, server  # noqa: F401  (registers every tool)
from llm_bawt.mcp_server.registry import mcp
from llm_bawt.prompts.text import prompt_text
from llm_bawt import bot_admin_access
from llm_bawt.service.routes import computer_access as route
from llm_bawt.service.routes import service_auth
from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER
from llm_bawt.tools.executor import ToolExecutor
from llm_bawt.tools.parser import ToolCall
from tests.bridge_command_support import command_for

@pytest.fixture(autouse=True)
def _name(monkeypatch):
    """What the bot's files go by; the table is PostgreSQL's (test_workspace_names_pg)."""
    from llm_bawt.agent_backends import agent_bridge, workspace_files

    for module in (workspace_files, agent_bridge):
        monkeypatch.setattr(module, "name_for", lambda engine, bot: {"sample": "bot-7"}[bot])


FIELDS = {"request_id": "r", "session_key": "sample:operator", "bot_id": "sample",
          "message": "hello", "model": "test-model"}

#: Every BawtHub tool a locked bot keeps. A new tool belongs here only if it
#: can't run a command, read a file or reach the home network; otherwise add it
#: to ``computer_lock.HELD_MCP_TOOLS``.
FREE_MCP_TOOLS = frozenset("""
    activity_get admin_change agent_context_compact agent_context_health agent_context_reset attachment_get
    avatar_animation avatar_preset bots_create bots_deliveries_list bots_delivery_cancel bots_delivery_get bots_grant_set
    bots_list_available bots_profile_patch bots_role_create bots_send_message bug_report calendar_events call_action call_settings call_switch companion_memory_search companion_remember
    computer_access_request context_get_recent context_recall dreams email_draft email_read email_search
    email_send generate_image home_audio_cancel home_audio_status initiative_state messages_context
    messages_find messages_get messages_get_by_id messages_ignore_by_id messages_ignore_recent
    messages_ignore_since_minutes messages_preview_ignored messages_preview_recent
    messages_preview_since_minutes messages_restore_ignored messages_search_all monitors_list
    monitors_mute notifications_list notify_user ops_approval_withdraw ops_approvals_get
    ops_approvals_list ops_job_cancel ops_job_status ops_list_operations ops_quiesce_ack pdf_convert
    playground_read playground_send profile projects_create projects_delete projects_get
    projects_get_context projects_list projects_update provider_key schedule_wakeup secret_request secret_show
    self_house self_model self_system_prompt self_tail sessions_close sessions_get sessions_get_active
    sessions_list sessions_rotate speech_generate steps_add steps_delete steps_reorder steps_set
    steps_update system_stats tasks_add_dependency tasks_associate_current tasks_board tasks_create
    tasks_delete tasks_get tasks_get_context tasks_list tasks_remove_dependency tasks_reviews_add
    tasks_reviews_list tasks_reviews_resolve_finding tasks_search_semantic tasks_update tool_calls topic_report
    ui_navigate usage_utility_rollup web_fetch web_search working_memory_create working_memory_list
    working_memory_update youtube_analytics youtube_channel youtube_comments
    youtube_delete_video youtube_update_video youtube_upload youtube_videos
""".split())


@pytest.fixture
def engine(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False, "detect_types": 1}, poolclass=StaticPool)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE computer_access (id INTEGER PRIMARY KEY, allowed BOOLEAN,"
                          " changed_by TEXT, changed_at TIMESTAMP)"))
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda config: engine)
    yield engine
    engine.dispose()


def set_row(engine, allowed):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM computer_access"))
        conn.execute(text("INSERT INTO computer_access VALUES (1, :a, 'setup', '2026-01-01 00:00:00')"), {"a": allowed})


# ---- what is held --------------------------------------------------------------


def test_every_bawthub_tool_is_either_held_or_known_to_be_free():
    names = {tool.name for tool in asyncio.run(mcp.list_tools())}
    assert names == FREE_MCP_TOOLS | lock.HELD_MCP_TOOLS
    assert not FREE_MCP_TOOLS & lock.HELD_MCP_TOOLS


@pytest.mark.parametrize("tool", ["mcp__playwright__browser_navigate", "mcp__bawthub__ops_run",
                                  "mcp__other__lookup"])
def test_a_locked_claude_turn_may_not_call(tool):
    assert not lock.claude_tool_allowed(tool, ("granted",))


@pytest.mark.parametrize("tool", ["Bash", "Read", "WebFetch", "SomeToolFromAnUpdate", "mcp__bawthub__tasks_create",
                                  "mcp__bawthub__computer_access_request", "mcp__bawthub__web_fetch",
                                  "mcp__granted__lookup"])
def test_a_locked_claude_turn_keeps(tool):
    assert lock.claude_tool_allowed(tool, ("granted",))


# ---- the field reaches the bridge ----------------------------------------------


class Publisher(CommandPublisherMixin):
    def __init__(self):
        self._pub_redis = SimpleNamespace(xadd=AsyncMock(return_value="1-0"))


@pytest.mark.parametrize("state, sent", [(None, {}), ("open", {"computer_open": "1"}),
                                         ("locked", {"computer_access": "locked"}),
                                         ("unknown", {"computer_access": "unknown"})])
def test_the_command_says_open_or_why_it_is_locked(state, sent):
    assert command_for({}, computer_access=state)["computer_access"] == state
    publisher = Publisher()
    asyncio.run(publisher.send_command(
        backend="claude-code", session_key="s", message="hi", request_id="r", computer_access=state))
    (call,) = [c for c in publisher._pub_redis.xadd.call_args_list if c.args[0] == COMMANDS_STREAM]
    assert {k: v for k, v in call.args[1].items() if k in (lock.FIELD, lock.OPEN_FIELD)} == sent
    assert ChatSendCommand.from_fields(call.args[1]).computer_locked is (state != "open")


@pytest.mark.parametrize("sent, locked", [
    ({lock.OPEN_FIELD: "1"}, False),
    ({}, True), ({lock.OPEN_FIELD: ""}, True), ({lock.OPEN_FIELD: "yes"}, True),
    *(({lock.FIELD: value}, True) for value in ("locked", "unknown", "", "open", "a later release's word")),
    ({lock.FIELD: "locked", lock.OPEN_FIELD: "1"}, True),
])
def test_only_the_open_mark_alone_opens_the_turn(sent, locked):
    assert ChatSendCommand.from_fields({**FIELDS, **sent}).computer_locked is locked


# ---- claude --------------------------------------------------------------------


class ClaudeBridge(ClaudeStreamMixin):
    _add_dirs = None
    _permission_mode = "bypassPermissions"
    _cwd = "/tmp"
    _mcp_servers = {"bawthub": {"type": "http", "url": "http://app.test/mcp"},
                    "crawl4ai": {"type": "http", "url": "http://crawl.test/mcp"}}

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return MagicMock()


def claude_options(**overrides):
    return ClaudeBridge()._build_agent_options(**{
        "model": "test-model", "system_prompt": "s", "disallowed_tools": [], "resume_id": None,
        "sdk_env": {}, "settings_path": None, "bot_effort": None, "bot_max_turns": None,
        "can_use_tool_cb": None, "pre_tool_use_cb": None, "post_tool_use_cb": None,
        "stderr": None, "task_turn_capability": "cap", **overrides})


@pytest.mark.parametrize("state, private, key", [
    ("locked", None, "bot-7:b"), (None, None, "bot-7:b"), ("open", None, None), ("open", "private-1", None),
    ("locked", "private-1", private_key("bot-7:b", session_digest("a", "private-1"))),
])
def test_every_locked_turn_runs_in_the_workspace(state, private, key):
    command = ChatSendCommand(session_key="a:b", message="hi", request_id="r", bot_id="a",
                              computer_access=state, private_session=private, workspace_bot="bot-7")
    assert command.workspace_key == key and command.place == ("workspace" if key else None)


def test_locked_claude_options_keep_the_clis_tools_and_bawthubs_server():
    locked = claude_options(computer_locked=True)
    assert locked.tools is None and locked.strict_mcp_config
    assert set(locked.mcp_servers) == {"bawthub"}


def test_an_open_claude_turn_is_unchanged():
    opened = claude_options()
    assert not opened.strict_mcp_config
    assert set(opened.mcp_servers) == {"bawthub", "crawl4ai"}


# ---- the app -------------------------------------------------------------------


def test_no_row_is_open_and_a_new_install_is_locked(engine):
    assert access.lock_state(engine) is None
    set_row(engine, False)
    assert access.lock_state(engine) == lock.LOCKED
    set_row(engine, True)
    assert access.lock_state(engine) is None


def test_an_unreadable_state_locks_without_telling_the_bot_a_story(engine):
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE computer_access"))
    assert access.turn_lock(engine, "codex") == access.UNKNOWN
    assert with_notice("hi", access.UNKNOWN, engine=engine) == "hi"


def test_a_backend_the_lock_does_not_cover_may_not_run_while_locked(engine):
    set_row(engine, True)
    assert access.turn_lock(engine, "someone-elses") is None
    set_row(engine, False)
    with pytest.raises(access.BackendNotLockable):
        access.turn_lock(engine, "someone-elses")


@pytest.mark.parametrize("allowed", [True, False])
def test_every_agent_turn_carries_the_lock_to_its_bridge(engine, monkeypatch, allowed):
    from llm_bawt.agent_backends import agent_bridge as module

    set_row(engine, allowed)
    sent: dict = {}

    class Subscriber:
        def __init__(self, _url):
            pass

        async def connect(self):
            pass

        async def send_command(self, **kwargs):
            sent.update(kwargs)

        async def subscribe_run(self, *_args, **_kwargs):
            if False:
                yield None

        async def close(self):
            pass

    monkeypatch.setattr(module, "_turn_log_engine", lambda: engine)
    monkeypatch.setattr(module, "get_agent_subscriber",
                        lambda: SimpleNamespace(_redis_url="redis://fixture.invalid/0"))
    monkeypatch.setattr("agent_bridge.subscriber.RedisSubscriber", Subscriber)
    backend = module.AgentBridgeBackend()
    config = {"bot_id": "sample", "user_id": "operator", "model": "test-model", "session_key": "sample:operator"}
    attachment = {"mimeType": "text/csv", "content": "bWFyaWdvbGQ=", "filename": "a.csv", "save_only": True}
    if not allowed:
        with pytest.raises(access.BackendNotLockable):
            list(backend.stream_raw("hello", config))
        assert not sent
    monkeypatch.setattr(backend, "name", "codex")
    list(backend.stream_raw("hello", config, attachments=[attachment]))
    assert "marigold" not in sent["message"] and sent["attachments"] == [attachment]
    list(backend.stream_raw("/compact", config, attachments=[attachment]))
    assert sent["message"] == "/compact" and sent["attachments"] == [attachment]
    assert sent["workspace_bot"] == (None if allowed else "bot-7")
    for command in ({}, {"bridge_reset_action": "reset_only"}):
        sent.clear()
        list(backend.stream_raw("/new", {**config, **command}))
        assert sent["message"] == "/new" and sent["workspace_bot"] == (None if allowed else "bot-7")
    list(backend.stream_raw("hello", config))
    assert sent["computer_access"] == (lock.OPEN if allowed else lock.LOCKED)
    assert sent["workspace_bot"] == (None if allowed else "bot-7")
    assert sent["message"].endswith("hello") and (sent["message"] == "hello") is allowed


def test_the_notice_names_the_request_tool_and_skips_commands():
    notice = prompt_text(access.NOTICE_KEY, None, FOLDER)
    assert "/workspace/bot-7/operator" in notice
    assert "computer_access_request" in notice
    assert with_notice("hi", lock.LOCKED) == f"{notice}\n\nhi"
    assert with_notice("hi", lock.LOCKED, backend="local") == "hi"  # it has no tools, so no workspace
    assert with_notice("/compact", lock.LOCKED) == "/compact"
    assert with_notice("hi", None) == "hi"


def test_the_notices_commands_hand_a_project_to_one_bot(tmp_path):
    """TASK-5078: the other bot clones it with its history, and no third bot can read it."""
    notice = prompt_text(access.NOTICE_KEY, None, FOLDER)
    inbox_command = re.search(r"`(d=\$\(mktemp [^`]+)`", notice).group(1)
    command = re.search(r"`(git fetch [^`]+)`", notice).group(1)
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}

    def sh(script, cwd):
        return subprocess.run(["bash", "-c", f"umask 002; {script}"], cwd=cwd, env=env, check=True,
                              capture_output=True, text=True, timeout=30).stdout.strip()
    commit = "git -c user.name=a -c user.email=a@example.test commit -q --allow-empty -m"
    sh(f"git init -q -b main full && cd full && {commit} one && git switch -q -c feature && {commit} two", tmp_path)
    # Bots often clone only the last commit, and a bundle of that alone can't be cloned.
    sh(f"git clone -q --depth 1 file://{tmp_path}/full mine", tmp_path)
    inbox = Path(sh(inbox_command, tmp_path))
    try:
        bundle = Path(sh(command.replace("INBOX", str(inbox)), tmp_path / "mine"))
        # Anyone may add a file and nobody else list them; each file goes to the folder's
        # group, which is the receiving bot's own, and is closed to all others.
        assert bundle.parent == inbox and inbox.stat().st_mode & 0o7777 == 0o3733
        assert bundle.stat().st_mode & 0o777 == 0o640 and bundle.stat().st_gid == inbox.stat().st_gid
        sh(f"git clone -q {bundle} theirs", tmp_path)
        log = "git log --format='%H %s'"
        assert sh(log, tmp_path / "theirs") == sh(log, tmp_path / "full")
        assert sh("git branch --show-current", tmp_path / "theirs") == "feature"
    finally:
        shutil.rmtree(inbox)


FOLDER = {"folder": "/workspace/bot-7/operator"}


def with_notice(prompt, state, *, engine=None, backend="claude-code", session="sample:operator"):
    return access.with_access_notice(prompt, state, engine=engine, backend=backend, bot_id="sample",
                                     session_key=session)


@pytest.fixture
def turns(engine):
    """Adds ended turns to the chat; access came on at 00:00 on 2026-01-01."""
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE turn_logs (bot_id TEXT, agent_session_key TEXT, created_at TIMESTAMP,"
                          " status TEXT, user_prompt TEXT)"))

    def add(created_at, status="ok", prompt="hello"):
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO turn_logs VALUES ('sample', 'sample:operator', :at, :status, :prompt)"),
                         {"at": created_at, "status": status, "prompt": prompt})
    return add


BEFORE, AFTER = "2025-12-31 23:00:00", "2026-01-01 01:00:00"


def test_locked_local_answer_notice_has_no_workspace_instructions():
    prompt = "Can you check my computer?"
    notice = access.with_access_notice(
        prompt, lock.LOCKED, engine=None, backend="claude-code", bot_id=None,
        session_key="sample:operator", local_answer_only=True,
    )
    assert "cannot see the user's computer" in notice
    assert "workspace" not in notice
    assert notice.endswith(f"\n\n{prompt}")


def test_a_chat_from_before_access_came_on_is_told_until_a_turn_ends_normally(engine, turns):
    set_row(engine, True)
    told = f"{prompt_text(access.UNLOCKED_NOTICE_KEY, None, FOLDER)}\n\nhi"
    assert with_notice("hi", None, engine=engine) == "hi"  # a new chat has nothing to correct
    turns(BEFORE)
    assert with_notice("hi", None, engine=engine) == told
    assert with_notice("/compact", None, engine=engine) == "/compact"
    assert with_notice("hi", None, engine=engine, session="sample:other") == "hi"
    assert with_notice("hi", None, engine=engine, backend="local") == "hi"  # it has no tools to get back
    turns(AFTER, status="error")
    turns(AFTER, prompt="/compact")
    assert with_notice("hi", None, engine=engine) == told
    turns(AFTER)
    assert with_notice("hi", None, engine=engine) == "hi"


def test_an_install_that_was_never_locked_is_told_nothing(engine, turns):
    turns(BEFORE)
    assert with_notice("hi", None, engine=engine) == "hi"


def test_held_mcp_tools_are_refused_only_while_locked(engine, monkeypatch):
    ran = []

    async def policy(self, name, arguments, context=None):
        ran.append(name)
        return []

    monkeypatch.setattr("llm_bawt.mcp_server.approval_interceptor.ApprovalAwareFastMCP.call_tool", policy)
    monkeypatch.setattr(mcp, "bot_access", SimpleNamespace(preflight=AsyncMock()))
    monkeypatch.setattr(mcp, "content_provenance", SimpleNamespace(check=AsyncMock()))
    set_row(engine, False)
    held = asyncio.run(mcp.call_tool("ops_run", {"operation": "x"}))
    assert ran == [] and lock.HELD_MESSAGE in str(held)
    asyncio.run(mcp.call_tool("ui_navigate", {"path": "/"}))
    set_row(engine, True)
    asyncio.run(mcp.call_tool("ops_run", {"operation": "x"}))
    assert ran == ["ui_navigate", "ops_run"]


@pytest.mark.parametrize("state, kind, status", [
    (lock.LOCKED, "turn", "requested"), (None, "turn", "already_on"),
    (access.UNKNOWN, "turn", "unavailable"), (lock.LOCKED, "service", "unauthorized")])
def test_the_request_tool_only_ever_asks(monkeypatch, state, kind, status):
    monkeypatch.setattr(computer_tools, "trusted_caller", lambda: SimpleNamespace(kind=kind))
    monkeypatch.setattr(computer_tools, "get_shared_engine", lambda config: None)
    monkeypatch.setattr(access, "lock_state", lambda engine: state)
    asked = AsyncMock(return_value='{"status": "requested", "task": "TASK-7"}')
    monkeypatch.setattr(computer_tools, "_forward", asked)
    reply = asyncio.run(computer_tools.computer_access_request("find a model"))
    assert reply.status == status
    assert asked.await_count == (status == "requested")
    assert "find a model" not in str(asked.await_args)  # what it is for stays in the chat
    assert ("TASK-7" in (reply.next_step or "")) == (status == "requested")


def test_a_request_that_was_not_recorded_is_not_called_requested(monkeypatch):
    monkeypatch.setattr(computer_tools, "trusted_caller", lambda: SimpleNamespace(kind="turn"))
    monkeypatch.setattr(computer_tools, "get_shared_engine", lambda config: None)
    monkeypatch.setattr(access, "lock_state", lambda engine: lock.LOCKED)
    monkeypatch.setattr(computer_tools, "_forward", AsyncMock(return_value='{"error": "unavailable"}'))
    assert asyncio.run(computer_tools.computer_access_request("find a model")).status == "unavailable"


# ---- only a person turns it on -------------------------------------------------


@pytest.fixture
def client(monkeypatch):
    written, dismissed = [], []
    monkeypatch.setattr(route.changes, "read_state", lambda: {"allowed": False, "requests": []})

    async def set_allowed(allowed, *, actor):
        written.append(allowed)
        return {"allowed": allowed, "requests": []}

    async def dismiss(*, turn_id, user_id):
        dismissed.append((turn_id, user_id))
        return {"allowed": False, "requests": []}

    monkeypatch.setattr(route.changes, "set_allowed", set_allowed)
    monkeypatch.setattr(route.changes, "dismiss", dismiss)
    monkeypatch.setattr(service_auth, "service_token_source", lambda: SimpleNamespace(
        check=lambda header: TokenCheck.OK if header == "Bearer person" else TokenCheck.INVALID))
    app = FastAPI()
    app.include_router(route.router)
    with TestClient(app) as client:
        client.written, client.dismissed = written, dismissed
        yield client


@pytest.mark.parametrize("admin_setting", [True, False])
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer guess"},
                                     {TASK_TURN_CONTEXT_HEADER: "good"}])
def test_the_route_refuses_a_bot_whatever_the_admin_setting(client, monkeypatch, admin_setting, headers):
    monkeypatch.setattr(bot_admin_access, "is_enabled", lambda: admin_setting)
    monkeypatch.setattr(service_auth, "_bot_admitted", AsyncMock(return_value=True))
    body = {"allowed": True, "actor": "sam"}
    assert client.put("/v1/admin/computer-access", json=body, headers=headers).status_code == 401
    assert client.get("/v1/admin/computer-access", headers=headers).status_code == 401
    assert client.post("/v1/admin/computer-access/dismiss", json={"turn_id": "turn-1", "actor": "sam"},
                       headers=headers).status_code == 401
    assert client.written == client.dismissed == []


def test_the_route_is_not_among_those_opened_to_bots():
    assert "computer-access" not in str(bot_admin_access.RULES)


def test_a_signed_in_person_turns_it_on_and_off(client):
    person = {"Authorization": "Bearer person"}
    for allowed in (True, False):
        reply = client.put("/v1/admin/computer-access", json={"allowed": allowed, "actor": "sam"}, headers=person)
        assert reply.status_code == 200
    assert client.written == [True, False]
    assert client.post("/v1/admin/computer-access/dismiss", json={"turn_id": "turn-1", "actor": "sam"},
                       headers=person).status_code == 200
    assert client.dismissed == [("turn-1", "sam")]
    assert client.put("/v1/admin/computer-access", json={"allowed": "yes", "actor": "sam"},
                      headers=person).status_code == 422


@pytest.mark.parametrize("allowed", [False, True])
def test_the_regular_chat_tools_that_reach_the_home_network_are_held(engine, monkeypatch, allowed):
    set_row(engine, allowed)
    reached = []
    executor = ToolExecutor(
        user_id="sam", bot_id="sample",
        ha_native_client=SimpleNamespace(call_tool=lambda name, args: reached.append(name) or "Done",
                                         is_ha_tool=lambda name: name == "HassTurnOff"),
        web_fetch_client=SimpleNamespace(fetch=lambda url: reached.append(url) or "page"))
    monkeypatch.setattr(executor, "_provenance_store", lambda: SimpleNamespace())
    monkeypatch.setattr(executor, "_admit_content", lambda call, source: None)
    ha = executor.execute(ToolCall("HassTurnOff", {"area": "Kitchen"}, ""))
    monkeypatch.setattr("llm_bawt.integrations.web_fetch.public_page.read_public_page",
                        lambda url: f"public reader: {url}")
    page = executor.execute(ToolCall("web_fetch", {"url": "http://192.0.2.1/"}, ""))
    assert reached == (["HassTurnOff", "http://192.0.2.1/"] if allowed else [])
    assert (lock.HELD_MESSAGE in ha, "public reader: http://192.0.2.1/" in page) == (not allowed, not allowed)
