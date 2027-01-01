"""A deleted chat's transcripts go from every place a bridge keeps them (TASK-4766)."""
from __future__ import annotations

import asyncio
import shutil
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import fakeredis
import pytest

from agent_bridge import deleted_chats
from agent_bridge.bot_workspace import gone, supervisor
from agent_bridge.bot_workspace.users import WorkspaceUsers, home_of, private_key, project_of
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


def test_codex_deletes_what_its_databases_repeat(home):
    (home / ".codex").mkdir()
    with closing(sqlite3.connect(home / ".codex/state_5.sqlite")) as db, db:
        db.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, title TEXT)")
        db.execute("CREATE TABLE items (n INTEGER, thread TEXT REFERENCES threads(id), said BLOB)")
        db.execute("CREATE TABLE settings (name TEXT)")
        db.execute("INSERT INTO settings VALUES ('kept')")
        for chat in (GONE, KEPT):
            db.execute("INSERT INTO threads VALUES (?, 'hello')", (chat,))
            db.execute("INSERT INTO items VALUES (1, ?, 'hello')", (chat,))
    CodexCommandMixin.__new__(CodexCommandMixin)._delete_chats(frozenset({GONE}))
    with closing(sqlite3.connect(home / ".codex/state_5.sqlite")) as db:
        assert db.execute("SELECT id FROM threads").fetchall() == [(KEPT,)]
        assert db.execute("SELECT thread FROM items").fetchall() == [(KEPT,)]
        assert db.execute("SELECT name FROM settings").fetchall() == [("kept",)]


def test_claude_deletes_what_it_keeps_beside_the_transcripts(home):
    write(home / ".claude", f"file-history/{GONE}/a", f"todos/{GONE}-agent.json", f"todos/{KEPT}.json", "settings.json")
    bridge = ClaudeCommandMixin.__new__(ClaudeCommandMixin)
    bridge.workspace = SimpleNamespace(forget_chats=lambda ids: None)
    bridge._delete_chats(frozenset({GONE}))
    assert left(home) == [".claude/settings.json", f".claude/todos/{KEPT}.json"]


def test_the_workspace_deletes_a_persons_homes_once(tmp_path, monkeypatch):
    """Every home goes, whatever is in it; the bots' project folders and whoever takes the name next stay."""
    monkeypatch.setattr(supervisor, "stop_all", lambda uid: None)
    places = supervisor.Places(projects=tmp_path / "projects", state=tmp_path / "state", turns=tmp_path / "turns",
                               bridge=0, reader=0)
    monkeypatch.setattr(supervisor.Places, "sweep", lambda self, uid: None)
    places.state.mkdir()
    keys = {"ada:alex", "ada:alex:side", "bob:alex", "ada:sam", "ada:alexa"}

    def start(*new):
        boss = supervisor.Supervisor.__new__(supervisor.Supervisor)
        boss._gone, boss._places, boss._user_locks = tmp_path / "gone", places, {}
        boss._users, boss._forgotten_chats = WorkspaceUsers(places.state / "users.json"), frozenset()
        for key in new:
            boss._users.get(key)
            if "private" not in key:
                write(project_of(key, places.projects), "work.txt")
                write(home_of(key, places.state), "notes.md")  # no transcript: the harness drops old ones
        return boss

    def homes(boss):
        asyncio.run(boss._forget_chats())
        return {key for key in keys if home_of(key, places.state).exists()}

    boss = start(*keys, private_key("ada:alex", "1" * 32))
    assert homes(boss) == keys  # nothing was said yet
    mark = deleted_chats.person_mark("alex")
    assert "alex" not in mark
    gone.keep([GONE, mark], tmp_path / deleted_chats.FILE)

    delete = shutil.rmtree
    monkeypatch.setattr(supervisor.shutil, "rmtree",
                        lambda path: pytest.fail("no") if "bob" in path.name else delete(path))
    with pytest.raises(BaseException, match="no"):
        homes(boss)
    assert boss._forgotten_chats == frozenset()
    monkeypatch.setattr(supervisor.shutil, "rmtree", delete)
    assert homes(boss) == {"ada:sam", "ada:alexa"} == set(boss._users.keys())
    assert boss._forgotten_chats == {GONE, mark}
    assert all((project_of(key, places.projects) / "work.txt").exists() for key in keys)

    assert homes(start("ada:alex")) == {"ada:alex", "ada:sam", "ada:alexa"}  # a new Alex, after a restart


def test_a_bot_with_a_private_chat_can_be_deleted(tmp_path):
    places = supervisor.Places(projects=tmp_path / "projects", state=tmp_path / "state", turns=tmp_path, bridge=0, reader=0)
    users = WorkspaceUsers(tmp_path / "users.json")
    users.get("ada:sam")
    users.get(private_key("ada:sam", "1" * 32))
    write(home_of("ada:sam", places.state), ".claude.json")
    places.forget_bot(users.of_bot("ada"))
    assert left(places.state) == []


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
