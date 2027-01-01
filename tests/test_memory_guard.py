"""TASK-5062: a bot's command is stopped before the computer runs out of memory."""
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from agent_bridge import memory_guard
from agent_bridge.bot_workspace.supervisor import Supervisor
from agent_bridge.bot_workspace.users import FIRST_ID
from agent_bridge.memory_guard import MemoryGuard, Process, Room, processes, room, started_by_a_bot

GB = 1 << 30
LOW, ROOMY = Room(GB // 2 + GB // 4, 8 * GB), Room(3 * GB, 8 * GB)


def _files(tmp_path: Path, *, available_kb: int, limit: str | None = None, used: int = 0, cache: int = 0):
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    proc.mkdir()
    cgroup.mkdir()
    (proc / "meminfo").write_text(f"MemTotal:  8000000 kB\nMemFree:  1 kB\nMemAvailable:  {available_kb} kB\n")
    if limit is not None:
        (cgroup / "memory.max").write_text(limit + "\n")
        (cgroup / "memory.current").write_text(f"{used}\n")
        (cgroup / "memory.stat").write_text(f"anon 5\ninactive_file {cache}\nactive_file 0\n")
    return proc, cgroup


def test_room_is_the_computers_without_a_container_limit(tmp_path):
    assert room(*_files(tmp_path, available_kb=2000)) == Room(2000 * 1024, 8000000 * 1024)


def test_no_limit_counts_as_none(tmp_path):
    assert room(*_files(tmp_path, available_kb=2000, limit="max")).total == 8000000 * 1024


def test_the_containers_own_limit_counts_when_it_is_nearer(tmp_path):
    files = _files(tmp_path, available_kb=7000000, limit=str(4 * GB), used=3 * GB, cache=GB)
    assert room(*files) == Room(2 * GB, 4 * GB)


@pytest.mark.parametrize("free, total, low", [
    (0.9, 8, True), (1.1, 8, False),    # a gigabyte on an 8 GB computer and up
    (1.1, 64, False), (0.9, 64, True),
    (0.4, 4, True), (0.6, 4, False),    # an eighth below that
])
def test_low(free, total, low):
    assert Room(int(free * GB), total * GB).low is low


class Bench:
    """A guard over made-up processes; remembers what it told and stopped."""

    def __init__(self, monkeypatch, looks, running):
        self.told, self.sent, looks = [], [], iter(looks)
        monkeypatch.setattr(memory_guard, "_say", lambda one, text, who: self.told.append((one.pid, text)))
        monkeypatch.setattr(memory_guard, "_send", lambda one, how: self.sent.append((one.pid, how)))
        self.guard = MemoryGuard(lambda one: True, look=lambda: next(looks),
                                 running=lambda: iter(running))


NODE, BUILD = Process(10, 1, GB // 2, "node", 10), Process(11, 1, GB, "vite", 11)
BOT, TOOL_SERVER = Process(12, 1, 3 * GB, "claude", 12), Process(13, 1, 2 * GB, "node", 12)


def test_the_biggest_command_is_stopped_and_told_why(monkeypatch):
    bench = Bench(monkeypatch, [LOW, LOW], [NODE, BUILD, BOT, TOOL_SERVER])
    assert [bench.guard.check(), bench.guard.check()] == [False, True]
    assert bench.sent == [(11, signal.SIGTERM)]
    [(pid, text)] = bench.told
    assert pid == 11
    assert "0.8 of 8.0 GB of memory was left" in text


def test_a_short_dip_stops_nothing(monkeypatch):
    bench = Bench(monkeypatch, [LOW, ROOMY, LOW, ROOMY], [BUILD])
    assert not any(bench.guard.check() for _ in range(4))
    assert bench.sent == []


def test_hardly_anything_left_acts_at_once(monkeypatch):
    bench = Bench(monkeypatch, [Room(GB // 4, 8 * GB)], [BUILD])
    assert bench.guard.check()


def test_a_command_that_ignores_it_is_killed_and_told_once(monkeypatch):
    bench = Bench(monkeypatch, [LOW] * 3, [BUILD])
    for _ in range(3):
        bench.guard.check()
    assert bench.sent == [(11, signal.SIGTERM), (11, signal.SIGKILL)]
    assert len(bench.told) == 1


def test_a_new_process_with_the_same_pid_is_asked_first(monkeypatch):
    running = [BUILD]
    bench = Bench(monkeypatch, [LOW] * 3, running)
    bench.guard.check()
    bench.guard.check()
    running[:] = [Process(11, 1, GB, "vite", 11, started=99)]
    bench.guard.check()
    assert bench.sent == [(11, signal.SIGTERM)] * 2


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="needs /proc")
def test_only_the_very_process_looked_at_is_signalled():
    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        now = next(one for one in processes() if one.pid == other.pid)
        assert now.session == other.pid
        memory_guard._send(replace(now, started=now.started - 1), signal.SIGKILL)
        time.sleep(0.2)
        assert other.poll() is None
        memory_guard._send(now, signal.SIGKILL)
        assert other.wait(timeout=5) == -signal.SIGKILL
        memory_guard._send(now, signal.SIGKILL)  # gone: nothing happens
    finally:
        if other.poll() is None:
            other.kill()


def test_small_commands_bots_and_their_tool_servers_are_left_alone(monkeypatch):
    bench = Bench(monkeypatch, [LOW] * 2, [Process(9, 1, GB // 10, "bash", 9), BOT, TOOL_SERVER])
    assert not any(bench.guard.check() for _ in range(2))
    assert bench.sent == []


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="needs /proc")
@pytest.mark.parametrize("mark", ["CLAUDECODE", "CODEX_CI"])
def test_a_real_command_reads_the_reason_in_its_own_output(monkeypatch, mark):
    grown = subprocess.Popen(
        [sys.executable, "-c", "import time; held = bytearray(b'x') * (260 << 20); print('up', flush=True); time.sleep(60)"],
        env={**os.environ, mark: "1"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert grown.stdout.readline() == "up\n"
        # Only this one: the machine running the test may hold other bots' commands.
        guard = MemoryGuard(look=lambda: Room(0, 8 * GB),
                            running=lambda: (one for one in processes() if one.pid == grown.pid))
        assert guard.check()
        _, errors = grown.communicate(timeout=10)
        assert grown.returncode == -signal.SIGTERM
        assert "BawtHub stopped this command" in errors
    finally:
        grown.kill()


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="needs /proc")
@pytest.mark.parametrize("into", [">", ">>", "|"])
def test_the_whole_reason_survives_what_the_shell_says_next(tmp_path, into):
    log, pid = tmp_path / "log", tmp_path / "pid"
    log.write_text("earlier\n")
    target = f"| cat > {log}" if into == "|" else f"{into} {log} 2>&1"
    shell = subprocess.Popen(
        ["/bin/sh", "-c", f"{{ echo building; sh -c 'echo $$ > {pid}.new; mv {pid}.new {pid}; exec sleep 30'; "
                          f"echo Terminated; echo build failed; }} 2>&1 {target}"])
    try:
        until = time.monotonic() + 10
        while not pid.exists() and time.monotonic() < until:
            time.sleep(0.02)
        command = replace(next(one for one in processes() if one.pid == int(pid.read_text())), size=GB)
        guard = MemoryGuard(lambda _one: True, look=lambda: Room(0, 8 * GB), running=lambda: iter([command]))
        assert guard.check()
        shell.wait(timeout=10)
    finally:
        shell.kill()
    said = log.read_text()
    lines = [line.strip() for line in said.splitlines() if line.strip()]
    notice = next(line for line in lines if "BawtHub stopped this command" in line)
    assert notice.startswith("BawtHub stopped this command (") and notice.endswith("enough memory for it.")
    assert {"building", "Terminated", "build failed"} <= set(lines)
    assert ("earlier" in lines) is (into == ">>")
    assert (" " * 100 in said) is (into == ">")  # blank room only where it is needed


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="needs /proc")
def test_an_unmarked_process_is_not_a_command():
    clean = {name: value for name, value in os.environ.items() if name not in ("CLAUDECODE", "CODEX_CI")}
    other = subprocess.Popen(["sleep", "30"], env=clean)
    try:
        time.sleep(0.2)
        assert not started_by_a_bot(Process(other.pid, os.getuid(), GB, "sleep"))
    finally:
        other.kill()
        other.wait()


def test_the_workspace_spares_the_bots_own_programs():
    boss = Supervisor(host="", port=0, secret="s", internet=None, users=None)
    boss._running["main"] = (FIRST_ID, 50)
    assert boss.is_command(Process(51, FIRST_ID, GB, "node", session=51))
    assert not boss.is_command(Process(50, FIRST_ID, GB, "node", session=50))
    assert not boss.is_command(Process(52, FIRST_ID, GB, "node", session=50)), "a tool server"
    assert not boss.is_command(Process(53, 0, GB, "python", session=53))
