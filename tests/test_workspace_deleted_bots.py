"""A deleted bot's files in the workspace go, and no other bot ever gets them (TASK-5002)."""
from __future__ import annotations

import asyncio
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent_bridge.bot_workspace import gone, supervisor
from agent_bridge.bot_workspace.users import WorkspaceUsers, home_of, project_of, workspace_key
from claude_code_bridge import workspace_sessions
from claude_code_bridge.command_ops import ClaudeCommandMixin
from claude_code_bridge.workspace_turn import Workspace


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A workspace with files; ``restart`` gives it a new supervisor, as a new container would."""
    projects, state = tmp_path / "workspace", tmp_path / "state"
    projects.mkdir()
    (state / "homes").mkdir(parents=True)
    stopped: list[int] = []
    monkeypatch.setattr(supervisor, "stop_all", stopped.append)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)  # `find` over this machine's own /tmp

    def restart():
        made.boss = supervisor.Supervisor(
            host="", port=0, secret="s", internet=SimpleNamespace(check=AsyncMock()),
            users=WorkspaceUsers(state / "users.json"), gone=tmp_path / "gone",
            places=supervisor.Places(projects=projects, state=state, turns=tmp_path / "turns"),
            program=lambda name: "/bin/sh")

    def work(key):
        """What a turn of ``key`` leaves."""
        user = made.boss._users.get(key)
        for path in (project_of(key, projects), home_of(key, state)):
            path.mkdir(parents=True, exist_ok=True)
            (path / "notes").write_text(key)
        return user

    made = SimpleNamespace(
        stopped=stopped, restart=restart, work=work, gone=tmp_path / "gone",
        files=lambda: {str(path.relative_to(tmp_path)): path.read_text() for path in tmp_path.rglob("notes")},
        tidy=lambda: asyncio.run(made.boss._tidy(())))
    restart()
    return made


def test_a_name_stays_with_the_bot_and_not_with_its_id():
    assert workspace_key("ada:sam:side", "bot-7") == "bot-7:sam:side"
    with pytest.raises(ValueError):
        workspace_key("ada", "bot-7")


def test_only_a_deleted_bots_files_go(place):
    # "ada" is from v0.1.232, which named the files after the ID.
    old = place.work("ada:sam"), place.work("ada:sam:side"), place.work("ada:kim")
    others = [place.work(key) for key in ("bot-2:sam", "ada-lee:sam", "bot-22:sam")]
    kept = {name: text for name, text in place.files().items() if not text.startswith("ada:")}
    place.tidy()
    assert len(place.files()) == 11  # nothing was said yet
    gone.keep({"ada"}, place.gone)
    place.restart()  # it was offline when the bot was deleted
    place.tidy()
    assert place.files() == kept and len(kept) == 6
    assert set(place.stopped) == {user.uid for user in old}
    # Their users are given to nobody else, even after a restart.
    place.restart()
    new = place.work("bot-3:sam")
    assert not {new.uid, new.gid} & {n for user in (*old, *others) for n in (user.uid, user.gid)}
    assert place.boss._users.get("bot-2:sam") == others[0]


def test_a_start_that_was_waiting_never_brings_a_deleted_bot_back(place, monkeypatch):
    place.work("bot-1:sam")

    async def deleted_meanwhile():
        gone.keep({"bot-1"}, place.gone)
        await place.boss._tidy(())

    place.boss._internet = SimpleNamespace(check=deleted_meanwhile)  # between its user and its folders
    monkeypatch.setattr(supervisor.Places, "prepare", lambda *a: pytest.fail("prepared"))
    with pytest.raises(RuntimeError, match="was deleted"):
        asyncio.run(place.boss._run({"key": "bot-1:sam", "program": "claude", "files": {}}, None, None))
    assert place.files() == {}


def test_a_program_still_running_is_stopped_before_its_files_go(place, monkeypatch):
    uid = place.work("bot-1:sam").uid
    gone.keep({"bot-1"}, place.gone)

    async def check():
        lock = place.boss._user_locks.setdefault(uid, asyncio.Lock())
        await lock.acquire()
        loop = asyncio.get_running_loop()
        # The program ends only once it is stopped, and its turn then lets go.
        monkeypatch.setattr(supervisor, "stop_all", lambda uid: loop.call_soon_threadsafe(
            lambda: ended or (ended.append(len(place.files())), lock.release())))
        await place.boss._tidy(())

    ended: list[int] = []
    asyncio.run(check())
    assert ended == [2] and place.files() == {}


def test_files_that_could_not_go_are_tried_again(place, monkeypatch):
    place.work("bot-1:sam"), place.work("bot-2:sam")
    gone.keep({"bot-1", "bot-2"}, place.gone)
    real = supervisor.Places.forget_bot
    monkeypatch.setattr(supervisor.Places, "forget_bot",
                        lambda self, keys: 1 / 0 if "bot-1:sam" in keys else real(self, keys))
    place.tidy()
    assert set(place.files().values()) == {"bot-1:sam"}
    monkeypatch.setattr(supervisor.Places, "forget_bot", real)
    place.tidy()
    assert place.files() == {}


@pytest.fixture
def copies(tmp_path, monkeypatch):
    """The bridge's copies of sessions, and a turn's way of adding to them."""
    monkeypatch.setattr(workspace_sessions, "folder", lambda: tmp_path / "copies")
    monkeypatch.setattr(workspace_sessions, "_deleted", frozenset())

    def say(key, session, subpath=None, folder_too=True):
        cwd = str(project_of(key))
        where = {"project_key": workspace_sessions.project_folder(cwd), "session_id": session,
                 **({"subpath": subpath} if subpath else {})}
        # The first line of a session has no folder.
        lines = [{"type": "mode"}, *([{"cwd": cwd}] if folder_too else [])]
        asyncio.run(workspace_sessions.WorkspaceSessions(key).append(where, lines))

    return SimpleNamespace(say=say, kept=lambda: sorted(
        str(path.relative_to(tmp_path / "copies")) for path in (tmp_path / "copies").rglob("*.jsonl")))


@pytest.fixture
def bridge(tmp_path):
    made = ClaudeCommandMixin.__new__(ClaudeCommandMixin)
    made.workspace = Workspace(None, None, gone=tmp_path / "gone")
    made._ack, made._handle_send = AsyncMock(), None
    made.redis = SimpleNamespace(get=AsyncMock(return_value=gone.dump({"ada"})))

    async def told():
        made._forgetting = asyncio.Lock()
        await made._command_handlers()[gone.ACTION]({}, "5-0", made.redis)

    made.told = lambda: asyncio.run(told())
    return made


def test_the_bridge_drops_a_deleted_bots_copies_and_takes_no_more(tmp_path, copies, bridge):
    copies.say("ada:sam", "s1")
    copies.say("ada:sam", "s1", "subagents/agent-1")
    copies.say("ada:sam", "s2", "subagents/agent-2")  # its own lines never came
    copies.say("ada:lee-kim", "s3")
    copies.say("ada-lee:kim", "s4")  # another bot, in the same folder as s3
    copies.say("bot-2:sam", "s5")
    for session in ("ada-sam/s1", "bot-2-sam/s5"):
        (tmp_path / f"copies/-workspace-{session}.reasoning.json").write_text("{}")
    bridge.told()
    assert [path.stem for path in tmp_path.rglob("*.reasoning.json")] == ["s5.reasoning"]
    assert not (tmp_path / "copies/-workspace-ada-sam").exists()
    assert gone.read(tmp_path / "gone") == {"ada"}
    left = ["-workspace-ada-lee-kim/s4.jsonl", "-workspace-bot-2-sam/s5.jsonl"]
    assert copies.kept() == left
    copies.say("ada:sam", "s1")  # its last turn was still ending
    assert copies.kept() == left
    with pytest.raises(workspace_sessions.BotDeleted), workspace_sessions.writing("ada:sam", tmp_path / "s1"):
        pytest.fail("written")


@pytest.mark.parametrize("from_232", [False, True])
def test_a_session_that_has_not_said_its_folder_goes_only_with_its_own_bot(tmp_path, copies, bridge, from_232):
    copies.say("ada:lee-kim", "s1", folder_too=False)
    copies.say("ada-lee:kim", "s2", folder_too=False)  # another bot, in the same folder
    copies.say("ada:lee-kim", "s3")
    copies.say("ada-lee:kim", "s4")
    if from_232:  # it wrote no owners
        for owner in (tmp_path / "copies").rglob("*.owner"):
            owner.unlink()
    bridge.told()
    # Without an owner nothing says whose s1 is, so it stays.
    left = ["s1", "s2", "s4"] if from_232 else ["s2", "s4"]
    assert copies.kept() == [f"-workspace-ada-lee-kim/{session}.jsonl" for session in left]
    owners = [path.stem for path in (tmp_path / "copies").rglob("*.owner")]
    assert sorted(owners) == ([] if from_232 else left)


def test_a_list_the_bridge_could_not_save_is_tried_again(tmp_path, copies, bridge, monkeypatch):
    copies.say("ada:sam", "s1")
    real, tries = gone.keep, []

    def full(names, path):
        tries.append(names)
        if len(tries) == 1:
            raise OSError("no space left on device")
        real(names, path)

    monkeypatch.setattr(gone, "keep", full)
    monkeypatch.setattr("claude_code_bridge.command_ops._GONE_RETRY_SECONDS", 0)
    bridge.told()
    assert len(tries) == 2 and copies.kept() == [] and gone.read(tmp_path / "gone") == {"ada"}


def test_a_bridge_that_starts_looks_for_itself(tmp_path, copies, bridge):
    copies.say("ada:sam", "s1")
    bridge.approvals, bridge._redis = SimpleNamespace(listen_for_reloads=lambda url: None), bridge.redis

    async def listening():
        bridge._forgetting = asyncio.Lock()
        bridge._on_listening("")
        await bridge._forget_task

    asyncio.run(listening())
    assert copies.kept() == [] and gone.read(tmp_path / "gone") == {"ada"}


def test_a_redis_that_lost_the_list_changes_nothing(tmp_path, bridge):
    gone.keep({"ada"}, tmp_path / "gone")
    bridge.redis.get.return_value = None
    bridge.told()
    assert gone.read(tmp_path / "gone") == {"ada"}
