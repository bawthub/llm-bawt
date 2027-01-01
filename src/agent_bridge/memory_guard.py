"""Stops a bot's biggest command before it uses up the computer's memory (TASK-5062).

A small computer without swap doesn't end a program when memory runs out: it freezes,
re-reading its own programs from disk. So this looks every second, and when almost
nothing is left it stops the one command that uses the most and says so in that
command's own output. Only commands bots started are ever stopped, never a bot itself
or a part of BawtHub.

"Left" is whichever is less: what the computer has, or what this container may still use.
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_MB = 1 << 20
#: Memory kept free: an eighth of it all, and at most this.
KEEP_FREE = 1024 * _MB
#: Stopping anything smaller wouldn't help.
WORTH_STOPPING = 200 * _MB
LOOK_SECONDS = 1.0
#: How long a command gets to end by itself, and memory to come back.
ENDING_SECONDS = 4.0
#: Claude Code and Codex set these for the commands they run, not for themselves.
_COMMAND_MARKS = (b"CLAUDECODE=", b"CODEX_CI=")
_OWN_PROGRAMS = ("claude", "codex")


@dataclass(frozen=True)
class Room:
    free: int
    total: int

    @property
    def low(self) -> bool:
        return self.free < min(KEEP_FREE, self.total // 8)


@dataclass(frozen=True)
class Process:
    pid: int
    uid: int
    #: Memory only it uses. Program files it shares can be dropped without stopping it.
    size: int
    name: str
    #: The session it belongs to. Every command gets its own; a bot's tool servers share the bot's.
    session: int = 0
    #: When it started. With the pid, this tells it from a later process given the same pid.
    started: int = 0


def _numbers(text: str) -> dict[str, int]:
    """``name value`` lines, as in /proc/meminfo and memory.stat."""
    return {parts[0].rstrip(":"): int(parts[1]) for parts in map(str.split, text.splitlines())
            if len(parts) > 1 and parts[1].isdigit()}


def room(proc: Path = Path("/proc"), cgroup: Path = Path("/sys/fs/cgroup")) -> Room:
    computer = _numbers((proc / "meminfo").read_text())
    left = Room(computer["MemAvailable"] * 1024, computer["MemTotal"] * 1024)
    try:
        limit = int((cgroup / "memory.max").read_text())
        used = int((cgroup / "memory.current").read_text())
        files = _numbers((cgroup / "memory.stat").read_text())
    except (OSError, ValueError):  # no limit ("max"), or an older kernel
        return left
    # File cache counts as used here, but most of it is given up when needed.
    spare = files["inactive_file"] + (files["active_file"] + files.get("slab_reclaimable", 0)) // 2
    return min(left, Room(limit - used + spare, limit), key=lambda one: one.free)


def processes(proc: Path = Path("/proc")) -> Iterator[Process]:
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            values = _numbers((entry / "status").read_text())
            name, session, started = _identity(int(entry.name), proc)
        except OSError:
            continue  # it just ended
        yield Process(int(entry.name), values["Uid"],
                      (values.get("RssAnon", 0) + values.get("RssShmem", 0)) * 1024, name, session, started)


def _identity(pid: int, proc: Path = Path("/proc")) -> tuple[str, int, int]:
    """Name, session and start time."""
    before, _, after = (proc / str(pid) / "stat").read_text().rpartition(")")
    fields = after.split()
    return before.partition("(")[2], int(fields[3]), int(fields[19])


def _send(process: Process, how: signal.Signals) -> None:
    """Signal this very process, never a later one that was given its pid."""
    try:
        handle = os.pidfd_open(process.pid)
    except ProcessLookupError:
        return
    try:
        if _identity(process.pid)[2] == process.started:
            signal.pidfd_send_signal(handle, how)
    except (ProcessLookupError, FileNotFoundError):
        pass
    finally:
        os.close(handle)


def started_by_a_bot(process: Process, proc: Path = Path("/proc")) -> bool:
    """For the bridge, whose bots all run as its own user."""
    try:
        return any(value.startswith(_COMMAND_MARKS)
                   for value in (proc / str(process.pid) / "environ").read_bytes().split(b"\0"))
    except OSError:  # another user's, or it just ended
        return False


#: $1 is the notice, $2 the pid, $3 the blank room. Output sent to a file with ``>`` goes on
#: from where the command was, not from the end, so what the command's shell says next
#: ("Terminated") would replace the start of the notice. It replaces the blanks instead.
#: A pipe, or a file opened with ``>>`` (2000 in its flags), needs none.
_SAY = r'''
out=/proc/$2/fd/2 room=
if [ -f "$out" ] && ! grep -q '^flags:.*[2367][0-7][0-7][0-7]$' "/proc/$2/fdinfo/2"; then room=$3; fi
printf '%s\n%s\n' "$room" "$1" >> "$out"
'''
_BLANK_ROOM = " " * 2048


def _say(process: Process, text: str, who: Mapping[str, Any]) -> None:
    """Write to the command's own error output, where the bot reads it."""
    try:
        subprocess.run(["/bin/sh", "-c", _SAY, "sh", text, str(process.pid), _BLANK_ROOM],
                       **who, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2, check=False)
    except (OSError, subprocess.SubprocessError):
        pass  # stopping it matters more


class MemoryGuard:
    def __init__(self, is_command: Callable[[Process], bool] = started_by_a_bot, *,
                 as_user: Callable[[int], Mapping[str, Any]] = lambda uid: {},
                 look: Callable[[], Room] = room, running: Callable[[], Iterator[Process]] = processes) -> None:
        self._is_command = is_command
        self._as_user = as_user
        self._look = look
        self._running = running
        self._was_low = False
        self._asked: tuple[int, int] | None = None

    def check(self) -> bool:
        """Look once. True when a command was told to stop, which takes a moment."""
        left = self._look()
        # One short dip isn't a shortage, unless there is hardly anything left.
        act = left.low and (self._was_low or left.free < min(KEEP_FREE, left.total // 8) // 2)
        self._was_low = left.low
        if not act:
            if not left.low:
                self._asked = None
            return False
        biggest_first = sorted(self._running(), key=lambda one: one.size, reverse=True)
        # The bots themselves, and the tool servers they started.
        spared = {one.session for one in biggest_first if one.name.startswith(_OWN_PROGRAMS)}
        found = next((one for one in biggest_first
                      if one.size >= WORTH_STOPPING and one.session not in spared and self._is_command(one)), None)
        if found is None:
            return False
        again = self._asked == (found.pid, found.started)
        if not again:
            _say(found, f"BawtHub stopped this command ({found.name}, {found.size / _MB / 1024:.1f} GB): only "
                 f"{left.free / _MB / 1024:.1f} of {left.total / _MB / 1024:.1f} GB of memory was left, and running out "
                 "freezes the computer. Don't start it again as it was. Use something lighter, or say plainly that "
                 "there isn't enough memory for it.", self._as_user(found.uid))
        log.warning("memory low (%d of %d MB left): %s command %s (pid %d, %d MB)", left.free // _MB,
                    left.total // _MB, "killing" if again else "stopping", found.name, found.pid, found.size // _MB)
        _send(found, signal.SIGKILL if again else signal.SIGTERM)
        self._asked = (found.pid, found.started)
        return True

    def _watch(self) -> None:
        while True:
            try:
                stopped = self.check()
            except Exception:  # noqa: BLE001 - it must still be here for the next look
                log.exception("memory not checked")
                stopped = False
            time.sleep(ENDING_SECONDS if stopped else LOOK_SECONDS)

    def start(self) -> None:
        threading.Thread(target=self._watch, name="memory-guard", daemon=True).start()
