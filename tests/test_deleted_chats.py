"""A deleted chat's transcripts go from every place a bridge keeps them (TASK-4766)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import fakeredis
import pytest

from agent_bridge import deleted_chats
from agent_bridge.bot_workspace import gone, supervisor
from agent_bridge.bridge_shell import BridgeShell
from claude_code_bridge.command_ops import ClaudeCommandMixin
from claude_code_bridge.workspace_turn import Workspace
from codex_bridge.command_ops import CodexCommandMixin

GONE = "00000001-0000-4000-8000-000000000001"
KEPT = "00000002-0000-4000-8000-000000000002"


def write(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("chat")


def left(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    return tmp_path


def claude_chat(session):
    return [f"{session}.jsonl", f"{session}/subagents/one.jsonl"]


def test_claude_deletes_its_own_and_its_workspace_copies(home):
    for root in (".claude/projects/-work", ".claude/workspace-projects/-workspace-nova-alex"):
        write(home / root, *claude_chat(GONE), *claude_chat(KEPT), f"{GONE}.owner", "notes.md")
    kept_for_workspace = []
    bridge = ClaudeCommandMixin.__new__(ClaudeCommandMixin)
    bridge.workspace = SimpleNamespace(forget_chats=kept_for_workspace.append, forgot_chats=lambda ids: False)
    bridge._delete_chats(frozenset({GONE}))
    assert not [name for name in left(home) if GONE in name]
    assert len(left(home)) == 6
    assert kept_for_workspace == [frozenset({GONE})]
    assert not bridge._chats_deleted(frozenset({GONE}))  # not before the workspace says so


def test_the_workspace_has_deleted_them_when_it_names_the_same_chats():
    link = Workspace.__new__(Workspace)
    link._gone, link._hub = "the list's file", SimpleNamespace(forgotten_chats=None)
    assert not link.forgot_chats(frozenset({GONE}))  # not connected
    link._hub.forgotten_chats = deleted_chats.digest({KEPT})
    assert not link.forgot_chats(frozenset({GONE, KEPT}))
    link._hub.forgotten_chats = deleted_chats.digest([KEPT, GONE])
    assert link.forgot_chats(frozenset({GONE, KEPT}))


def test_codex_deletes_its_rollouts(home):
    day = home / ".codex/sessions/2026/12/31"
    write(day, f"rollout-2026-12-31T10-00-00-{GONE}.jsonl", f"rollout-2026-12-31T10-00-00-{KEPT}.jsonl")
    CodexCommandMixin.__new__(CodexCommandMixin)._delete_chats(frozenset({GONE}))
    assert left(day) == [f"rollout-2026-12-31T10-00-00-{KEPT}.jsonl"]


def test_the_workspace_deletes_its_own_when_it_is_back(tmp_path):
    state = tmp_path / "state"
    write(state / "homes/bot-1=3Aalex/.claude/projects/-workspace", *claude_chat(GONE), *claude_chat(KEPT))
    boss = supervisor.Supervisor.__new__(supervisor.Supervisor)
    boss._gone, boss._places, boss._forgotten_chats = tmp_path / "gone", SimpleNamespace(state=state), frozenset()
    boss._forget_chats()
    assert len(left(state)) == 4  # nothing was said yet
    gone.keep({GONE}, tmp_path / deleted_chats.FILE)
    boss._forget_chats()
    assert len(left(state)) == 2 and not [name for name in left(state) if GONE in name]


@pytest.mark.parametrize("is_house", [False, True])
def test_a_bridge_deletes_them_and_says_so_once_everyone_has(monkeypatch, is_house):
    monkeypatch.setattr(deleted_chats, "ASK_SECONDS", 0)

    async def run():
        server = fakeredis.FakeServer()
        redis = fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
        said = fakeredis.FakeRedis(server=server)
        await redis.sadd(deleted_chats.KEY, GONE)
        deleted, acked, workspace = [], [], [False, True]

        class Bridge(BridgeShell):
            HARNESS = _backend_name = "any"
            _house_slot = SimpleNamespace(is_house=is_house)

            def _delete_chats(self, ids):
                deleted.append(ids)

            def _chats_deleted(self, ids):
                assert not said.exists(deleted_chats.deleted_key("any"))
                return workspace.pop(0)

            async def _ack(self, _redis, msg_id):
                acked.append(msg_id)

        bridge = Bridge()
        await bridge._dispatch_command({"action": deleted_chats.ACTION}, "1-0", redis)
        await bridge._forget_chats_task
        assert acked == ["1-0"]
        assert deleted == ([] if is_house else [frozenset({GONE})])  # a house has the mansion's files
        assert await redis.smembers(deleted_chats.deleted_key("any")) == (set() if is_house else {GONE})

    asyncio.run(run())
