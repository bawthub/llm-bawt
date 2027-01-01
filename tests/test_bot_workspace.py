"""The workspace's fence and users (TASK-4939)."""
from __future__ import annotations

import asyncio
import ipaddress
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent_bridge import private_home, turn_files
from agent_bridge.bot_workspace import hub as hub_module
from agent_bridge.bot_workspace import supervisor
from agent_bridge.bot_workspace.fence import NOT_PUBLIC, TABLE, Fence, FenceError
from agent_bridge.bot_workspace.hub import WorkspaceHub
from agent_bridge.bot_workspace.relay import private_arguments, start_message
from agent_bridge.bot_workspace.users import (
    WorkspaceUser,
    WorkspaceUsers,
    home_of,
    name_user,
    pair_of,
    private_key,
    project_of,
)
from claude_code_bridge.turn_activity import WorkspaceActivityProbe


class Kernel:
    """Applies the ``ip`` calls to a table, and answers whether a user gets out."""

    def __init__(self) -> None:
        self.routes: set[str] = set()
        self.ruled = False
        self.door: tuple[str, str] | None = None
        self.open_before_rule: bool | None = None

    def __call__(self, argv) -> None:
        argv = list(argv)
        if "rule" in argv:
            if "dport" in argv:
                assert argv[argv.index("ipproto") + 1] == "tcp"
                self.door = (argv[argv.index("to") + 1], argv[argv.index("dport") + 1])
            elif argv[0] == "-4":
                self.open_before_rule = self.reaches("1.1.1.1")
                self.ruled = True
            return
        if argv[0] == "-6":
            return
        assert argv[-2:] == ["table", TABLE]
        assert argv[2] == "prohibit"  # nothing private is ever opened here
        target = argv[3]
        target = "0.0.0.0/0" if target == "default" else target
        if argv[1] == "del":
            self.routes.remove(target)
        else:
            self.routes.add(target)

    def reaches(self, address: str, port: int = 443) -> bool:
        if self.door == (f"{address}/32", str(port)):
            return True
        return not any(ipaddress.ip_address(address) in ipaddress.ip_network(net) for net in self.routes)


@pytest.fixture
def up():
    kernel = Kernel()
    fence = Fence(kernel, ipv6=True)
    fence.raise_up(door="172.30.0.2", port=8700)
    return kernel, fence


def test_only_the_door_is_open_until_the_public_address_is_known(up):
    kernel, fence = up
    assert kernel.ruled and kernel.open_before_rule is False
    assert kernel.reaches("172.30.0.2", 8700) and not kernel.reaches("172.30.0.2", 8642)
    assert not kernel.reaches("172.30.0.3") and not kernel.reaches("1.1.1.1")
    assert not fence.internet


def test_the_internet_opens_without_the_home_or_its_public_address(up):
    kernel, fence = up
    fence.refuse_own(["203.0.113.7"])
    assert kernel.reaches("1.1.1.1") and fence.internet
    for address in ("10.0.0.1", "192.168.1.1", "172.18.0.1", "169.254.169.254", "100.64.0.1", "203.0.113.7"):
        assert not kernel.reaches(address), address


def test_a_changed_address_swaps_and_an_unknown_one_closes_the_internet(up):
    kernel, fence = up
    fence.refuse_own(["203.0.113.7"])
    fence.refuse_own(["203.0.113.8"])
    assert not kernel.reaches("203.0.113.8") and kernel.reaches("203.0.113.7")
    fence.refuse_own([])
    assert not kernel.reaches("1.1.1.1") and not fence.internet
    fence.refuse_own(["203.0.113.8"])
    assert kernel.reaches("1.1.1.1") and not kernel.reaches("203.0.113.8")


def test_a_kernel_without_ipv6_is_not_asked_for_its_rules():
    asked = []
    Fence(lambda argv: asked.append(argv[0]), ipv6=False).raise_up(door="172.30.0.2", port=8700)
    assert "-6" not in asked and "-4" in asked


def test_a_rule_that_fails_is_an_error_not_an_open_fence():
    def broken(argv):
        raise FenceError("no permission")

    with pytest.raises(FenceError):
        Fence(broken).raise_up(door="172.30.0.2", port=8700)


def test_every_private_range_python_knows_is_refused():
    refused = [ipaddress.ip_network(net) for net in NOT_PUBLIC]
    for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10"):
        assert any(ipaddress.ip_network(net).subnet_of(big) for big in refused)


def test_each_chat_has_its_own_user_and_a_pair_shares_its_group(tmp_path):
    users = WorkspaceUsers(tmp_path / "users.json")
    main, side = users.get("ada:sam"), users.get("ada:sam:side")
    other_person, other_bot = users.get("ada:kim"), users.get("bix:sam")
    assert main.gid == side.gid
    assert len({main.uid, side.uid, other_person.uid, other_bot.uid}) == 4
    assert len({main.gid, other_person.gid, other_bot.gid}) == 3
    assert not {u.uid for u in (main, side, other_person, other_bot)} & {main.gid, other_person.gid, other_bot.gid}


def test_numbers_survive_a_restart_and_a_damaged_file_stops_it(tmp_path):
    path = tmp_path / "users.json"
    first = WorkspaceUsers(path).get("ada:sam")
    again = WorkspaceUsers(path)
    assert again.get("ada:sam") == first and again.get("bix:sam").uid > first.uid
    assert path.stat().st_mode & 0o077 == 0
    path.write_text("{")
    with pytest.raises(ValueError):
        WorkspaceUsers(path)


@pytest.mark.parametrize("key", ["", "ada", "ada:", ":sam", "main"])
def test_a_key_without_a_bot_and_person_gets_no_user(key):
    with pytest.raises(ValueError):
        pair_of(key)


def test_private_arguments_cross_as_files(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text('{"a": 1}')
    argv, files = private_arguments(
        ["--verbose", "--system-prompt=be kind", "--mcp-config", '{"mcpServers": {}}', "--settings", str(settings)])
    assert "be kind" not in " ".join(argv)
    assert argv[0] == "--verbose" and argv[1] == "--system-prompt-file"
    assert list(files.values()) == ["be kind", '{"mcpServers": {}}', '{"a": 1}']


def test_only_named_variables_cross():
    message = start_message([], {"BAWT_WORKSPACE_PROGRAM": "claude", "BAWT_WORKSPACE_KEY": "ada:sam",
                                 "BAWT_WORKSPACE_ENV": "GOOD,MISSING", "GOOD": "1", "SECRET": "no"})
    assert message["env"] == {"GOOD": "1"}


def test_the_kill_never_aims_at_an_ordinary_account():
    with pytest.raises(ValueError):
        supervisor.stop_all(1000)


def test_a_relay_cannot_name_its_own_program():
    with pytest.raises(ValueError):
        supervisor.find_program("/bin/sh")


@pytest.fixture
def running(tmp_path, monkeypatch):
    """A hub and a supervisor joined for real; programs run as this test's own user."""
    stopped: list[int] = []
    monkeypatch.setattr(supervisor, "stop_all", stopped.append)
    monkeypatch.setattr(supervisor, "command_for", lambda user, program, argv, turn: [program, *argv])
    monkeypatch.setattr(supervisor, "_as", lambda uid: {})
    monkeypatch.setattr(supervisor.Places, "prepare", lambda self, key, user, files: (tmp_path,) * 3)

    monkeypatch.setattr(supervisor, "name_user", lambda user, key, home: "ada")

    async def join(check, secret="s3"):
        hub = WorkspaceHub("s3", port=0, socket=tmp_path / "hub.sock")
        await hub.start()
        internet = supervisor.Internet(Fence(lambda argv: None), look_up=lambda: "198.51.100.7")
        served = asyncio.create_task(supervisor.Supervisor(
            host="127.0.0.1", port=hub.port, secret=secret, internet=internet,
            users=WorkspaceUsers(tmp_path / "users.json"), program=lambda name: "/bin/sh").serve())
        try:
            async with asyncio.timeout(20):
                return await check(hub)
        finally:
            await hub.close()
            served.cancel()

    def relay(script, **extra):
        return asyncio.create_subprocess_exec(
            sys.executable, "-m", "agent_bridge.bot_workspace.relay", "-c", script,
            env={**os.environ, "BAWT_WORKSPACE_SOCKET": str(tmp_path / "hub.sock"),
                 "BAWT_WORKSPACE_PROGRAM": "claude", "BAWT_WORKSPACE_KEY": "ada:sam", **extra},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    return join, relay, stopped


def test_a_program_runs_through_the_relay(running):
    join, relay, stopped = running

    async def check(hub):
        process = await relay("cat; echo oops >&2; exit 7")
        return *await process.communicate(b"x" * 300_000), process.returncode

    out, err, code = asyncio.run(join(check))
    assert (len(out), err, code) == (300_000, b"oops\n", 7)
    assert set(stopped) == {20_001}


def test_a_session_is_in_place_before_the_program_starts(running, tmp_path):
    join, relay, _ = running
    kept = tmp_path / "kept.jsonl"
    kept.write_bytes(b"line\n" * 50_000)

    async def check(hub):
        process = await relay(
            f"cat {tmp_path}/.claude/projects/p/s.jsonl; cat", BAWT_WORKSPACE_SESSION_FROM=str(kept),
            BAWT_WORKSPACE_SESSION_TO=".claude/projects/p/s.jsonl")
        out, err = await process.communicate(b"then input")
        escape = await relay("echo ran", BAWT_WORKSPACE_SESSION_FROM=str(kept), BAWT_WORKSPACE_SESSION_TO="../x")
        return out, err, *await escape.communicate(), escape.returncode

    out, err, refused, why, code = asyncio.run(join(check))
    assert (out, err) == (kept.read_bytes() + b"then input", b"")
    assert (refused, code) == (b"", 1) and b"not a place" in why


def test_skills_are_linked_and_a_folder_of_the_bots_own_stays(running, tmp_path, monkeypatch):
    join, relay, _ = running
    store = tmp_path / "store"
    for name in ("one", "two"):
        (store / name / "notes").mkdir(parents=True)
        (store / name / "notes" / "SKILL.md").write_text(name)
    (tmp_path / ".agents" / "skills").mkdir(parents=True)

    async def check(hub):
        found = []
        for name in ("one", "two", "two"):
            monkeypatch.setenv("SKILL_SOURCES_CURRENT", str(store / name))
            process = await relay(f"cat {tmp_path}/.claude/skills/notes/SKILL.md; ls {tmp_path}/.agents/skills")
            found.append((await process.communicate())[0])
        return found

    assert asyncio.run(join(check)) == [b"one", b"two", b"two"]


def test_private_sessions_share_nothing_with_the_chat(tmp_path):
    users = WorkspaceUsers(tmp_path / "users.json")
    chat, one, two = "ada:sam", private_key("ada:sam", "1" * 32), private_key("ada:sam", "2" * 32)
    assert users.get(one) == users.get(two) and users.get(one).gid != users.get(chat).gid
    assert users.get(one).uid != users.get(chat).uid
    assert len({home_of(k) for k in (chat, one, two)} | {project_of(k) for k in (chat, one, two)}) == 6
    assert "1" * 32 not in (tmp_path / "users.json").read_text()
    with pytest.raises(ValueError):
        home_of("ada:sam:private:../../etc")


def test_the_web_server_is_let_into_project_folders_only(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_bridge.bot_workspace.users.PRIVATE", tmp_path / "private")
    me = WorkspaceUser(uid=os.getuid(), gid=os.getgid())
    places = supervisor.Places(projects=tmp_path, state=tmp_path / "state", turns=tmp_path / "turns",
                               bridge=os.getuid(), reader=4242)
    places.state.mkdir()
    chat, home, _ = places.prepare("ada:sam", me, {})
    private, _, _ = places.prepare(private_key("ada:sam", "1" * 32), me, {})
    assert "system.posix_acl_access" in os.listxattr(chat)
    assert b"\x02\x00\x05\x00" + (4242).to_bytes(4, "little") in os.getxattr(chat, "system.posix_acl_access")
    assert chat.stat().st_mode & 0o7777 == 0o2770
    assert not any("posix_acl" in name for path in (private, home, chat.parent) for name in os.listxattr(path))
    # Nothing made in there passes the permission on.
    (chat / "app").mkdir()
    assert not os.listxattr(chat / "app")
    # The next turn sets the same folder up again.
    assert places.prepare("ada:sam", me, {})[0].stat().st_mode & 0o7777 == 0o2770

    def unsupported(*_):
        raise OSError(95, "not supported")
    monkeypatch.setattr(os, "setxattr", unsupported)
    places.prepare("ada:sam", me, {})


def test_an_ended_private_session_leaves_nothing_there(running, tmp_path, monkeypatch):
    join, _, stopped = running
    monkeypatch.setattr(supervisor, "PRIVATE", tmp_path / "private")
    monkeypatch.setattr(supervisor, "FIRST_ID", 0)
    monkeypatch.setattr(private_home, "ROOT", tmp_path / "bridge")
    monkeypatch.setattr(hub_module, "PRIVATE_SECONDS", 0.05)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)  # `find` over this machine's own /tmp
    live = Path(private_home.claude_env("ada", "s-1")["CLAUDE_CONFIG_DIR"])
    for name in (live.name, "e" * 32):
        (tmp_path / "private" / name / "project").mkdir(parents=True)

    async def check(hub):
        while (tmp_path / "private" / ("e" * 32)).exists():
            await asyncio.sleep(0.02)
        assert (tmp_path / "private" / live.name).exists()
        private_home.end("claude", "ada", "s-1")
        while (tmp_path / "private" / live.name).exists():
            await asyncio.sleep(0.02)

    asyncio.run(join(check))
    assert stopped


def test_homes_are_apart_and_fit_in_a_search_path():
    keys = ("ada:sam", "ada:sam:side", "ada:s:am", "ada%3Asam:x", "ada=3Asam:x")
    homes = {str(home_of(key)) for key in keys}
    assert len(homes) == len(keys)
    assert not any(":" in home or "%" in home or home.count("/") != 5 for home in homes)


def test_a_stop_signal_reaches_the_program(running):
    join, relay, _ = running

    async def check(hub):
        process = await relay("trap 'echo bye; exit 3' TERM; echo up; while :; do sleep 0.1; done")
        assert await process.stdout.readline() == b"up\n"
        process.terminate()
        return await process.stdout.read(), await process.wait()

    assert asyncio.run(join(check)) == (b"bye\n", 3)


def test_the_program_ends_with_its_relay(running, tmp_path):
    join, relay, _ = running

    async def check(hub):
        process = await relay("echo $$; exec sleep 300")
        pid = int(await process.stdout.readline())
        process.kill()
        while Path(f"/proc/{pid}").exists():
            await asyncio.sleep(0.05)

    asyncio.run(join(check))


def test_the_bridge_hears_which_programs_work(running, monkeypatch):
    join, relay, _ = running
    monkeypatch.setattr(supervisor, "WORK_SECONDS", 0.05)
    # The test's programs run as this user, not as the workspace's.
    real = supervisor.work_of
    monkeypatch.setattr(supervisor, "work_of", lambda uid: real(os.getuid()))

    async def check(hub):
        process = await relay("echo $$; while read line; do i=0; while [ $i -lt 200000 ]; do i=$((i+1)); done; "
                              "echo done; done")
        pid = int(await process.stdout.readline())
        probe = WorkspaceActivityProbe(lambda: hub.work.get("ada:sam"))
        while not (idle := probe.sample(0.0)):
            await asyncio.sleep(0.02)
        assert idle.root[0] == pid and idle.names[pid] == "sh"
        process.stdin.write(b"go\n")
        await process.stdout.readline()
        used = idle.ticks[idle.root]
        while (busy := probe.sample(1.0)).ticks[busy.root] <= used:
            await asyncio.sleep(0.02)
        process.kill()
        while hub.work:
            await asyncio.sleep(0.02)
        assert probe.sample(2.0) is None

    asyncio.run(join(check))


def test_a_user_is_listed_by_name_once(tmp_path):
    for file in ("passwd", "group"):
        (tmp_path / file).write_text("root:x:0:0\n")
    main, side = WorkspaceUser(20_001, 20_000), WorkspaceUser(20_002, 20_000)
    for _ in range(2):
        assert name_user(main, "ada:sam", Path("/h/main"), tmp_path) == "ada-20001"
    name_user(side, "ada:sam:side", Path("/h/side"), tmp_path)
    assert (tmp_path / "passwd").read_text().splitlines()[1:] == [
        "ada-20001:x:20001:20001::/h/main:/bin/bash", "ada-20002:x:20002:20002::/h/side:/bin/bash"]
    assert (tmp_path / "group").read_text().count("ada-20000:x:20000:") == 1


def test_a_shared_user_is_listed_with_its_latest_home(tmp_path):
    for file in ("passwd", "group"):
        (tmp_path / file).write_text("root:x:0:0\n")
    user = WorkspaceUser(20_005, 20_005)
    for home in ("/h/1", "/h/2"):
        name_user(user, "ada:sam:private:x", Path(home), tmp_path)
    assert (tmp_path / "passwd").read_text().splitlines() == ["root:x:0:0", "ada-20005:x:20005:20005::/h/2:/bin/bash"]


def test_a_private_sessions_attachments_go_with_it(tmp_path, monkeypatch):
    monkeypatch.setattr(private_home, "SENT", tmp_path / "sent")
    monkeypatch.setattr(private_home, "ROOT", tmp_path / "bridge")
    (tmp_path / "sent").mkdir()
    private_home.claude_env("ada", "s-1")
    turn, root = turn_files.workspace_turn_files("claude", "ada", "s-1")
    turn_files.save_turn_files([{"mimeType": "text/plain", "content": "aGk=", "save_only": True}], turn, root)
    assert (root / turn).exists() and root.stat().st_mode & 0o044 == 0
    private_home.end("claude", "ada", "s-1")
    assert list((tmp_path / "sent").iterdir()) == []


def test_attached_files_go_where_only_the_turn_finds_them(tmp_path, monkeypatch):
    monkeypatch.setattr(private_home, "SENT", tmp_path)
    names = set()
    for _ in range(2):
        turn, root = turn_files.workspace_turn_files("claude", "ada", None)
        _, note = turn_files.save_turn_files(
            [{"mimeType": "text/plain", "content": "aGk=", "filename": "a.txt", "save_only": True}], turn, root)
        path = tmp_path / turn / "a.txt"
        assert str(path) in note and path.read_text() == "hi" and path.stat().st_mode & 0o004
        names.add(turn)
    assert len(names) == 2 and all(len(name) == 32 for name in names)


def test_attached_files_go_without_another_turn(tmp_path, monkeypatch):
    for name in ("ROOT", "SENT"):
        monkeypatch.setattr(turn_files, name, tmp_path / name)
        for turn in ("old", "new"):
            (tmp_path / name / turn).mkdir(parents=True)
        os.utime(tmp_path / name / "old", (1, 1))
    turn_files.sweep_all()
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.glob("*/*")) == ["ROOT/new", "SENT/new"]


def test_a_wrong_secret_is_not_the_workspace(running, monkeypatch):
    join, relay, _ = running
    monkeypatch.setattr(hub_module, "WAIT_SECONDS", 0.3)

    async def check(hub):
        process = await relay("echo no")
        return *await process.communicate(), process.returncode, hub.connected

    out, err, code, connected = asyncio.run(join(check, secret="guess"))
    assert out == b"" and code == 75 and not connected and b"stopped" in err


def test_failed_address_lookups_close_the_internet_until_one_answers(monkeypatch):
    monkeypatch.setattr(supervisor, "ADDRESS_SECONDS", 0.3)
    kernel = Kernel()
    fence = Fence(kernel)
    fence.raise_up(door="10.1.2.3", port=80)
    answers = iter(["198.51.100.7", "", "198.51.100.8"])

    def look_up():
        if address := next(answers):
            return address
        raise OSError("no answer")

    internet = supervisor.Internet(fence, frozenset({"203.0.113.9"}), look_up=look_up)

    async def check():
        assert await internet.check()
        assert not await internet.check()
        # One failure changes nothing yet.
        assert {"198.51.100.7/32", "203.0.113.9/32"} <= kernel.routes and fence.internet
        await asyncio.sleep(0.5)
        assert "0.0.0.0/0" in kernel.routes and not fence.internet
        assert await internet.check()
        assert {"198.51.100.8/32", "203.0.113.9/32"} <= kernel.routes and fence.internet

    asyncio.run(check())
