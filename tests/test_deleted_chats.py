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
    bridge.workspace = SimpleNamespace(forget_chats=kept_for_workspace.append)
    bridge._delete_chats(frozenset({GONE}))
    assert not [name for name in left(home) if GONE in name]
    assert len(left(home)) == 6
    assert kept_for_workspace == [frozenset({GONE})]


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


def test_every_bridge_acts_on_the_command_whatever_its_harness():
    async def run():
        redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        await redis.sadd(deleted_chats.KEY, GONE)
        deleted, acked = [], []

        class Bridge(BridgeShell):
            _backend_name = "any"

            def _delete_chats(self, ids):
                deleted.append(ids)

            async def _ack(self, _redis, msg_id):
                acked.append(msg_id)

        bridge = Bridge()
        await bridge._dispatch_command({"action": deleted_chats.ACTION}, "1-0", redis)
        await bridge._forget_chats_task
        assert deleted == [frozenset({GONE})] and acked == ["1-0"]

    asyncio.run(run())
