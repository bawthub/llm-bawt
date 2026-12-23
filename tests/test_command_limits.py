"""TASK-3901: a bot's command can't take the whole shared container's memory."""
import os
import subprocess
import sys

import pytest

from agent_bridge.command_limits import LIMITS_FILE, limit_command_memory

LIMIT_KB = "8388608"


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("BASH_ENV", raising=False)
    limit_command_memory()
    return dict(os.environ)


def _bash(env, script, flag="-c"):
    # Start from no limit even when this test itself runs in a limited shell.
    import resource

    def unlimited():
        hard = resource.getrlimit(resource.RLIMIT_DATA)[1]
        resource.setrlimit(resource.RLIMIT_DATA, (hard, hard))

    return subprocess.run(["bash", flag, script], env=env, capture_output=True, text=True,
                          timeout=30, preexec_fn=unlimited)


@pytest.mark.parametrize("flag", ["-c", "-lc"])
def test_commands_and_their_children_are_limited(env, flag):
    run = _bash(env, "ulimit -Sd; sh -c 'ulimit -Sd'; bash -c 'ulimit -Sd'", flag)
    assert run.stdout.split() == [LIMIT_KB] * 3


def test_a_command_may_raise_its_own_limit(env):
    run = _bash(env, "ulimit -Sd 12000000; bash -c 'ulimit -Sd'")
    assert run.stdout.strip() == "12000000"


def test_a_runaway_process_fails_alone(env):
    # Reserving is enough to be refused; no memory is touched.
    grab = f"{sys.executable} -c 'import mmap; mmap.mmap(-1, 9 << 30, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)'"
    run = _bash(env, f"{grab}; echo shell-alive")
    assert "Cannot allocate memory" in run.stderr
    assert run.stdout.strip() == "shell-alive"


def test_an_operators_own_shell_setup_is_kept(monkeypatch):
    monkeypatch.setenv("BASH_ENV", "/etc/custom.sh")
    limit_command_memory()
    assert os.environ["BASH_ENV"] == "/etc/custom.sh"
    assert LIMITS_FILE.is_file()
