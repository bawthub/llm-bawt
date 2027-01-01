"""The workspace's root process: raises the fence, then runs each bot's program as its own user.

Everything a bot runs is a child of this, without capabilities or any way to gain them.
Nothing starts until the fence is up; without the fence this process ends instead.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any

from ..memory_guard import MemoryGuard, Process
from ..skill_selection import legacy_claude_skill_roots
from .. import deleted_chats
from . import gone as deleted_bots
from .fence import Fence
from .link import (
    CHUNK,
    ENDED,
    ERRORS,
    INPUT,
    LINK_PORT,
    OUTPUT,
    SESSION,
    SIGNAL,
    START,
    receive,
    receive_line,
    send,
    send_line,
)
from .users import (
    FIRST_ID,
    PRIVATE,
    PROJECTS,
    SENT,
    STATE,
    WorkspaceUser,
    WorkspaceUsers,
    has_home,
    home_of,
    name_of,
    name_user,
    person_of,
    private_digest,
    project_of,
)

log = logging.getLogger(__name__)

#: How long an answer about this network's own public address counts. Without a newer
#: one the internet closes, so a new address is never open for longer than this.
ADDRESS_SECONDS = 60.0
#: How often it is checked, which leaves time to try again after a failure.
CHECK_SECONDS = 40.0
RETRY_SECONDS = 4.0
#: How often the bridge hears what the running programs are doing.
WORK_SECONDS = 5.0
_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
#: Signals a relay may pass on.
_SIGNALS = {signal.SIGTERM, signal.SIGINT, signal.SIGKILL}
#: Run as the user itself. The kernel signals everything that user owns in one go, so a
#: program that keeps forking can't outrun it.
_KILL_ALL = "import os\ntry: os.kill(-1, 9)\nexcept ProcessLookupError: pass"
#: Also run as the user: its home can hold links that root must not follow.
_SAVE = """import os, shutil, sys
path = sys.argv[1]
os.makedirs(os.path.dirname(path), 0o700, True)
with open(path + ".new", "wb") as file:
    shutil.copyfileobj(sys.stdin.buffer, file)
os.replace(path + ".new", path)"""


#: Where each program looks for skills. A folder the bot made there itself stays.
_LINK_SKILLS = """import os, sys
for folder in (".claude", ".agents"):
    link = os.path.join(sys.argv[1], folder, "skills")
    if os.path.islink(link):
        if os.readlink(link) == sys.argv[2]: continue
        os.unlink(link)
    elif os.path.exists(link): continue
    os.makedirs(os.path.dirname(link), 0o700, True)
    os.symlink(sys.argv[2], link)"""


def find_program(name: str) -> str:
    """The program a relay may ask for. Never a path of the caller's choosing."""
    if name == "claude":
        import claude_agent_sdk

        return str(Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude")
    if name == "codex":
        from codex_cli_bin import bundled_codex_path

        return str(bundled_codex_path())
    raise ValueError(f"not a program the workspace runs: {name!r}")


def processes_of(uid: int, proc: Path = Path("/proc")) -> list[int]:
    """What ``uid`` still runs. A dead process nobody has collected yet doesn't count."""
    found = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = dict(line.split(":", 1) for line in (entry / "status").read_text().splitlines() if ":" in line)
        except OSError:
            continue  # it just ended
        if int(fields["Uid"].split()[0]) == uid and fields["State"].split()[0] != "Z":
            found.append(int(entry.name))
    return found


def work_of(uid: int, proc: Path = Path("/proc")) -> list[list[Any]]:
    """Each process of ``uid``: its number, start time, processor time so far and name."""
    found: list[list[Any]] = []
    for pid in processes_of(uid, proc):
        try:
            before, _, rest = (proc / str(pid) / "stat").read_text().rpartition(")")
        except OSError:
            continue  # it just ended
        fields = rest.split()
        found.append([pid, int(fields[19]), sum(map(int, fields[11:15])), before.partition("(")[2]])
    return found


def _as(uid: int) -> dict[str, Any]:
    return {"user": uid, "group": uid, "extra_groups": []}


def stop_all(uid: int) -> None:
    """End everything ``uid`` runs, and check it is gone."""
    if uid < FIRST_ID:
        raise ValueError(f"{uid} is not a workspace user")
    for _ in range(5):
        if not processes_of(uid):
            return
        subprocess.run([sys.executable, "-I", "-S", "-c", _KILL_ALL], **_as(uid), timeout=10, check=False)
    if left := processes_of(uid):
        raise RuntimeError(f"user {uid} still runs {len(left)} processes")


@dataclass(frozen=True)
class Places:
    """Where the workspace keeps things."""

    projects: Path = PROJECTS
    #: Homes and the list of users: the workspace's own volume.
    state: Path = STATE
    #: Files one turn's program reads.
    turns: Path = Path("/run/bawt-turns")
    #: Who owns the project folders: the bridge, so a bot that may use the computer
    #: can still read what it made here.
    bridge: int = 0
    #: Who else may look into them: the web server, which shows the projects in Repos.
    reader: int = 0

    def prepare(self, session_key: str, user: WorkspaceUser, files: Mapping[str, str]) -> tuple[Path, Path, Path]:
        """The project folder, home and turn folder of one program, ready for ``user``.

        Call it with nothing of the user's running: root works in folders the user owned.
        """
        project = project_of(session_key, self.projects)
        if private_digest(session_key):
            project.parent.mkdir(mode=0o711, parents=True, exist_ok=True)
            self.own(project, user.uid, user.uid, 0o700)
        else:
            project.parent.mkdir(mode=0o755, exist_ok=True)
            self.own(project, self.bridge, user.gid, 0o2770)
            if self.reader:
                self.let_read(project, self.reader)
            self.state.joinpath("homes").mkdir(mode=0o711, exist_ok=True)
        home = self.own(home_of(session_key, self.state), user.uid, user.uid, 0o700)
        turn = self.turns / str(user.uid)
        if turn.exists():
            shutil.rmtree(turn)
        turn.mkdir(mode=0o700, parents=True)
        for name, text in files.items():
            if "/" in name:
                raise ValueError(f"not a file name: {name!r}")
            path = turn / name
            path.write_text(text)
            os.chmod(path, 0o600)
            os.chown(path, user.uid, user.uid)
        temp = turn / "tmp"
        temp.mkdir()
        os.chown(temp, user.uid, user.uid)
        os.chown(turn, user.uid, user.uid)
        return project, home, turn

    def forget(self, digest: str, uid: int) -> None:
        """Delete all a private session left. Call it with nothing of ``uid`` running."""
        self.sweep(uid)
        shutil.rmtree(PRIVATE / digest)

    def sweep(self, uid: int) -> None:
        """Delete what ``uid`` left in the folders everyone shares."""
        # As the user: root must not follow what it put there.
        subprocess.run(["find", "/tmp", "/var/tmp", "/dev/shm", "-xdev", "-user", str(uid), "-delete"],
                       **_as(uid), env={"PATH": _PATH}, cwd="/", stderr=subprocess.DEVNULL, timeout=60, check=False)
        shutil.rmtree(self.turns / str(uid), ignore_errors=True)

    def forget_bot(self, keys: Iterable[str]) -> None:
        """Delete the project folders and homes of one bot's keys. Call it with none of them running."""
        keys = [key for key in keys if has_home(key)]
        for folder in {project_of(key, self.projects).parent for key in keys}:
            if folder.exists():
                shutil.rmtree(folder)
        self.forget_homes(keys)

    def forget_homes(self, keys: Iterable[str]) -> None:
        """Delete these keys' homes. Call it with none of them running."""
        for home in (home_of(key, self.state) for key in keys if has_home(key)):
            if home.exists():
                shutil.rmtree(home)

    @staticmethod
    def own(path: Path, uid: int, gid: int, mode: int) -> Path:
        path.mkdir(exist_ok=True)
        if path.is_symlink():
            raise RuntimeError(f"{path} is a link")
        os.chown(path, uid, gid)
        os.chmod(path, mode)
        # Without CAP_FSETID the kernel drops the shared-group bit and says nothing.
        if stat.S_IMODE(path.stat().st_mode) != mode:
            raise RuntimeError(f"{path} didn't take its permissions")
        return path

    @staticmethod
    def let_read(path: Path, uid: int) -> None:
        """Let ``uid`` list and enter a 2770 folder, and nobody else but its owner and group."""
        everyone = 0xFFFFFFFF
        # (kind, permissions, user): owner, that user, group, the most those two get, others.
        entries = ((0x01, 7, everyone), (0x02, 5, uid), (0x04, 7, everyone), (0x10, 7, everyone), (0x20, 0, everyone))
        acl = struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in entries)
        try:
            os.setxattr(path, "system.posix_acl_access", acl)
        except OSError as error:  # Repos then leaves these projects out; the bot works all the same.
            log.warning("Repos can't show the projects in %s: %s", path, error)
        if stat.S_IMODE(path.stat().st_mode) != 0o2770:
            raise RuntimeError(f"{path} didn't keep its permissions")


def private_homes() -> set[str]:
    """The private sessions that still have files here."""
    return {entry.name for entry in PRIVATE.iterdir()} if PRIVATE.exists() else set()


def command_for(user: WorkspaceUser, program: str, argv: Iterable[str], turn: Path) -> list[str]:
    return [
        "/usr/bin/setpriv", f"--reuid={user.uid}", f"--regid={user.uid}", f"--groups={user.gid}",
        "--no-new-privs", "--inh-caps=-all", "--bounding-set=-all", "--",
        program, *(arg.replace("{file:", f"{turn}/").removesuffix("}") if arg.startswith("{file:") else arg
                   for arg in argv),
    ]


def environment_for(name: str, passed: Mapping[str, str], project: Path, home: Path, turn: Path) -> dict[str, str]:
    """The passed variables, with everything that names a place set here."""
    return {
        **passed,
        "HOME": str(home), "PWD": str(project), "TMPDIR": str(turn / "tmp"),
        "USER": name, "LOGNAME": name, "SHELL": "/bin/bash", "LANG": "C.UTF-8",
        "PATH": f"{home}/.local/bin:{_PATH}",
        # Main and side chat own files in the same project folder.
        # The image's own settings point at a file only the bridge may read.
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": str(project),
        "GIT_CONFIG_KEY_1": "safe.directory", "GIT_CONFIG_VALUE_1": f"{project}/*",
    }


def link_skills(user: WorkspaceUser, home: Path, skills: Path) -> None:
    """Let the programs of ``user`` find the skills, which nobody here can change."""
    done = subprocess.run([sys.executable, "-I", "-S", "-c", _LINK_SKILLS, str(home), str(skills)],
                          **_as(user.uid), env={}, capture_output=True, text=True, timeout=10, check=False)
    if done.returncode:  # the turn is worth more than its skills
        log.warning("skills not linked for %s: %s", user.uid, done.stderr[-200:])


async def save_session(user: WorkspaceUser, home: Path, name: str, reader: asyncio.StreamReader) -> None:
    """Put the session the bridge sends at ``name`` in the user's home."""
    if name.startswith("/") or ".." in Path(name).parts:
        raise ValueError(f"not a place in a home: {name!r}")
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-S", "-c", _SAVE, str(home / name), **_as(user.uid), env={},
        stdin=subprocess.PIPE, stderr=subprocess.PIPE, umask=0o077)
    assert process.stdin and process.stderr
    try:
        while True:
            frame = await receive(reader)
            if frame is None or frame[0] != SESSION:
                raise ConnectionError("the session stopped halfway")
            if not frame[1]:
                break
            try:
                process.stdin.write(frame[1])
                await process.stdin.drain()
            except ConnectionError:
                break  # it gave up; its error says why
        process.stdin.close()
        errors = await process.stderr.read()
        if await process.wait():
            raise RuntimeError(f"session not saved: {errors.decode(errors='replace')[-200:]}")
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


def own_public_address() -> str:
    from llm_bawt.integrations.web_fetch.public_page import own_public_address as look_up
    from llm_bawt.utils.public_http import Deadline

    return look_up(Deadline(8.0))


@dataclass
class Internet:
    """Keeps the fence told which public addresses are the home's own."""

    fence: Fence
    always_refused: frozenset[str] = frozenset()
    look_up: Callable[[], str] = own_public_address
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _closing: asyncio.TimerHandle | None = None

    async def check(self) -> bool:
        """Whether the address was found. Each answer keeps the internet open for ADDRESS_SECONDS."""
        async with self._lock:
            loop = asyncio.get_running_loop()
            asked = loop.time()
            try:
                address = await asyncio.to_thread(self.look_up)
            except Exception as exc:  # noqa: BLE001 - whatever went wrong, the address isn't known
                log.warning("own public address not found (%s); internet %s", type(exc).__name__,
                            "open" if self.fence.internet else "closed")
                return False
            if self._closing:
                self._closing.cancel()
            self.fence.refuse_own({address, *self.always_refused})
            # Counted from the question: the address may have changed right after it.
            self._closing = loop.call_at(asked + ADDRESS_SECONDS, self._close)
            return True

    def _close(self) -> None:
        log.warning("own public address not confirmed for %.0f seconds; internet closed", ADDRESS_SECONDS)
        self.fence.refuse_own(())

    async def watch(self) -> None:
        while True:
            await asyncio.sleep(CHECK_SECONDS if await self.check() else RETRY_SECONDS)


class Supervisor:
    def __init__(self, *, host: str, port: int, secret: str, internet: Internet, users: WorkspaceUsers,
                 places: Places = Places(), program: Callable[[str], str] = find_program,
                 gone: Path | None = None) -> None:
        self._host = host
        self._port = port
        self._secret = secret
        self._internet = internet
        self._users = users
        self._places = places
        self._program = program
        self._jobs: set[asyncio.Task[None]] = set()
        self._user_locks: dict[int, asyncio.Lock] = {}
        #: Where the bridge keeps the list of deleted bots.
        self._gone = gone
        self._forgotten_chats: frozenset[str] = frozenset()
        self._tidying = asyncio.Lock()
        #: The user and first process of each running program, by key.
        self._running: dict[str, tuple[int, int]] = {}

    def is_command(self, process: Process) -> bool:
        """Whether a bot started this, rather than it being the bot's own program."""
        # Root can't read these users' environments here, so it goes by user and session.
        return process.uid >= FIRST_ID \
            and process.session not in {first for _, first in self._running.copy().values()}

    async def serve(self) -> None:
        """Wait for work on one connection to the bridge, until it closes."""
        reader, writer = await asyncio.open_connection(self._host, self._port)
        telling: asyncio.Task[None] | None = None
        try:
            await send_line(writer, {"secret": self._secret})
            log.info("connected to the bridge")
            telling = asyncio.create_task(self._tell_work(writer))
            while message := await receive_line(reader):
                if "job" in message:
                    task = asyncio.create_task(self._job(str(message["job"])))
                else:
                    # Listed now, before the next message: a session that starts after
                    # this list was sent isn't on it.
                    ended = private_homes() - set(message["private"])
                    task = asyncio.create_task(self._tidy(ended))
                self._jobs.add(task)
                task.add_done_callback(self._jobs.discard)
        finally:
            if telling:
                telling.cancel()
            writer.close()

    async def _forget(self, ended: Iterable[str]) -> None:
        for digest in ended:
            try:
                uid = (PRIVATE / digest / "project").stat().st_uid
                lock = self._user_locks.setdefault(uid, asyncio.Lock())
                if lock.locked():
                    continue  # its user is at work; the next list tries again
                async with lock:
                    await asyncio.to_thread(stop_all, uid)
                    await asyncio.to_thread(self._places.forget, digest, uid)
            except FileNotFoundError:
                pass  # an earlier list's task got to it
            except Exception:
                log.exception("a private session's files are still here")  # the next list tries again

    async def _tidy(self, ended: Iterable[str]) -> None:
        await self._forget(ended)
        if self._tidying.locked():
            return  # an earlier list's task is still at it
        async with self._tidying:
            for name in self._deleted():
                if users := self._users.of_bot(name):
                    try:
                        await self._forget_bot(users)
                        log.info("files of deleted bot %s deleted", name)
                    except Exception:
                        log.exception("a deleted bot's files are still here")  # the next list tries again
            try:
                await self._forget_chats()
            except Exception:
                log.exception("a deleted chat's transcript is still here")  # the next list tries again

    async def _forget_chats(self) -> None:
        """Delete the homes of whoever deleted their account (TASK-4766).

        The list names chats. A home with one of them is that person's, and so are all their
        others. The bots' project folders stay, as the work they made does.
        """
        ids = deleted_bots.read(self._gone.with_name(deleted_chats.FILE)) if self._gone else frozenset()
        if ids != self._forgotten_chats:
            for person in await asyncio.to_thread(self._people_of, ids):
                await self._forget_users(self._users.of_person(person), self._places.forget_homes)
                log.info("a deleted person's files deleted")
            self._forgotten_chats = ids

    def _people_of(self, chats: frozenset[str]) -> set[str]:
        """Whose homes have a transcript of one of these chats."""
        def has_one(home: Path) -> bool:
            files = chain(deleted_chats.claude_files(home / ".claude" / "projects"),
                          deleted_chats.codex_files(home / ".codex"))
            return any(chat in chats for chat, _ in files)
        return {person_of(key) for key in self._users.keys()
                if has_home(key) and has_one(home_of(key, self._places.state))}

    def _deleted(self) -> frozenset[str]:
        return deleted_bots.read(self._gone) if self._gone else frozenset()

    async def _forget_bot(self, users: Mapping[str, int]) -> None:
        """Delete all a deleted bot left, whatever it is doing. No program of it starts any more."""
        await self._forget_users(users, self._places.forget_bot)

    async def _forget_users(self, users: Mapping[str, int], delete: Callable[[Iterable[str]], None]) -> None:
        """Stop these users, ``delete`` what their keys own and give up their numbers."""
        async with AsyncExitStack() as held:
            for uid in users.values():
                await held.enter_async_context(self._stopped(uid))
                await asyncio.to_thread(self._places.sweep, uid)
            await asyncio.to_thread(delete, users)
            self._users.drop(users)

    @asynccontextmanager
    async def _stopped(self, uid: int) -> AsyncIterator[None]:
        """``uid`` runs nothing in this block."""
        lock = self._user_locks.setdefault(uid, asyncio.Lock())
        while True:
            await asyncio.to_thread(stop_all, uid)
            with suppress(TimeoutError):  # a program that was about to start is stopped next time
                await asyncio.wait_for(lock.acquire(), 1)
                break
        try:
            await asyncio.to_thread(stop_all, uid)
            yield
        finally:
            lock.release()

    async def _tell_work(self, writer: asyncio.StreamWriter) -> None:
        """The bridge can't see these processes, and ends a turn that does nothing."""
        while True:
            await asyncio.sleep(WORK_SECONDS)
            running = dict(self._running)
            work = await asyncio.to_thread(
                lambda: {key: {"first": first, "processes": work_of(uid)} for key, (uid, first) in running.items()})
            await send_line(writer, {"work": work, "forgotten_chats": deleted_chats.digest(self._forgotten_chats)})

    async def _job(self, job: str) -> None:
        try:
            reader, writer = await asyncio.open_connection(self._host, self._port)
        except OSError:
            log.warning("could not open a program's connection")
            return
        try:
            await send_line(writer, {"secret": self._secret, "job": job})
            frame = await receive(reader)
            if not frame or frame[0] != START:
                return
            try:
                code = await self._run(json.loads(frame[1]), reader, writer)
            except ConnectionError:
                raise
            except Exception as exc:
                log.exception("program not run")
                await send(writer, ERRORS, f"The workspace couldn't run this: {exc}\n".encode())
                code = 1
            await send(writer, ENDED, str(code).encode())
        except ConnectionError:
            pass
        finally:
            writer.close()

    async def _run(self, start: dict[str, Any], reader: asyncio.StreamReader,
                   writer: asyncio.StreamWriter) -> int:
        key = str(start["key"])
        program = self._program(str(start["program"]))
        user = self._users.get(key)
        await self._internet.check()
        # The bridge runs one turn at a time per key. A leftover of the last one ends
        # here, before this turn's login exists anywhere in the workspace.
        await asyncio.to_thread(stop_all, user.uid)
        async with self._user_locks.setdefault(user.uid, asyncio.Lock()):
            await asyncio.to_thread(stop_all, user.uid)
            # Asked with the lock held: whoever deletes the bot's files needs it too.
            if name_of(key) in self._deleted():
                raise RuntimeError("this bot was deleted")
            project, home, turn = self._places.prepare(key, user, start["files"])
            await asyncio.to_thread(link_skills, user, home, legacy_claude_skill_roots()[0])
            if session := start.get("session"):
                await save_session(user, home, str(session), reader)
            process = await asyncio.create_subprocess_exec(
                *command_for(user, program, start["argv"], turn),
                env=environment_for(name_user(user, key, home), start["env"], project, home, turn), cwd=project,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                umask=0o002, start_new_session=True,
            )
            self._running[key] = user.uid, process.pid
            try:
                return await self._carry(process, user, reader, writer)
            finally:
                del self._running[key]
                await asyncio.to_thread(stop_all, user.uid)
                await process.wait()

    @staticmethod
    async def _carry(process: asyncio.subprocess.Process, user: WorkspaceUser, reader: asyncio.StreamReader,
                     writer: asyncio.StreamWriter) -> int:
        assert process.stdin and process.stdout and process.stderr
        turn = asyncio.Lock()

        async def pass_output(kind: bytes, stream: asyncio.StreamReader) -> None:
            while data := await stream.read(CHUNK):
                async with turn:
                    await send(writer, kind, data)

        async def pass_input() -> None:
            """Returns once the relay is gone, which ends the program."""
            while frame := await receive(reader):
                kind, payload = frame
                if kind == INPUT and not payload:
                    process.stdin.close()
                elif kind == INPUT:
                    try:
                        process.stdin.write(payload)
                        await process.stdin.drain()
                    except (ConnectionError, RuntimeError):
                        pass  # it stopped reading; how it ends is reported below
                elif kind == SIGNAL and int(payload) in _SIGNALS and process.returncode is None:
                    process.send_signal(int(payload))

        outputs = [asyncio.create_task(pass_output(OUTPUT, process.stdout)),
                   asyncio.create_task(pass_output(ERRORS, process.stderr))]
        ended = asyncio.create_task(process.wait())
        feeding = asyncio.create_task(pass_input())
        try:
            await asyncio.wait({ended, feeding}, return_when=asyncio.FIRST_COMPLETED)
            # Whatever it left running would hold the output open, and a turn's
            # login must not outlive the turn.
            # By number first: it may not have become that user yet.
            if process.returncode is None:
                process.kill()
            await asyncio.to_thread(stop_all, user.uid)
            code = await ended
            await asyncio.gather(*outputs)
            return code
        finally:
            for task in (*outputs, feeding, ended):
                task.cancel()


async def _address_of(host: str) -> str | None:
    """None while it has no address: Docker only names a running container."""
    try:
        return await asyncio.to_thread(socket.gethostbyname, host)
    except OSError:
        return None


async def _main() -> None:
    env = os.environ
    host = env["BAWT_WORKSPACE_BRIDGE"]
    secret = Path(env["BAWT_WORKSPACE_SECRET_FILE"])
    while not secret.exists():  # the bridge makes it on its first start
        await asyncio.sleep(1)
    while (door := await _address_of(host)) is None:
        await asyncio.sleep(1)
    fence = Fence()
    fence.raise_up(door=door, port=int(env["BAWT_WORKSPACE_DOOR_PORT"]))
    refused = frozenset(part for part in env.get("BAWT_WORKSPACE_REFUSED", "").replace(",", " ").split())
    internet = Internet(fence, refused)
    places = Places(bridge=secret.stat().st_uid, reader=int(env.get("BAWT_WORKSPACE_READER") or 0))
    places.state.mkdir(mode=0o711, parents=True, exist_ok=True)
    places.own(SENT, places.bridge, 0, 0o711)
    supervisor = Supervisor(host=door, port=LINK_PORT, secret=secret.read_text().strip(), internet=internet,
                            users=WorkspaceUsers(places.state / "users.json"), places=places,
                            gone=secret.with_name(deleted_bots.FILE))
    MemoryGuard(supervisor.is_command, as_user=_as).start()
    watching = asyncio.create_task(internet.watch())
    while not watching.done():
        try:
            await supervisor.serve()
        except OSError:
            pass
        await asyncio.sleep(1)
        # A new bridge container can have a new address. The rules name the old one,
        # so end here; the restarted workspace begins with clean rules.
        if await _address_of(host) not in (door, None):
            log.warning("the bridge moved; restarting")
            return
    watching.result()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line a minute otherwise
    asyncio.run(_main())


if __name__ == "__main__":
    main()
