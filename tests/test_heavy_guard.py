"""One capped place for heavy runs: the bridge guard and the host slot."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import heavy_guard
from scripts.heavy_slot import heavy_slot


def test_bridge_markers():
    assert heavy_guard.in_bridge({"BAWT_AGENT_BRIDGE": "1"})
    assert heavy_guard.in_bridge({"BRIDGE_BROKER_TOKEN_FILE": "/token"})
    assert not heavy_guard.in_bridge({})


def test_python_file_focus_and_expanded_whole_suite(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    for name in ("test_a.py", "test_b.py"):
        (tests / name).touch()
    assert heavy_guard.focused_pytest(["-k", "test_b.py", "tests/test_a.py::test_x"], tmp_path)
    assert not heavy_guard.focused_pytest(["-k", "tests/test_a.py"], tmp_path)
    assert not heavy_guard.focused_pytest(["tests"], tmp_path)
    assert not heavy_guard.focused_pytest(["tests/*.py"], tmp_path)
    assert not heavy_guard.focused_pytest(["tests/test_a.py", "tests/test_b.py"], tmp_path)


@pytest.mark.parametrize("command", [
    ["make", "-n", "test"], ["make", "-n", "typecheck"],
])
def test_make_entrypoints_admit_before_dependency_install(command):
    output = subprocess.check_output(command, text=True)
    assert "scripts.heavy_guard" in output


def test_real_bridge_runner_refusal_happens_before_uv():
    env = {**os.environ, "BAWT_AGENT_BRIDGE": "1"}
    result = subprocess.run(
        [sys.executable, "-m", "scripts.heavy_guard", "runner", "--", "must-not-exist",
         "python", "-m", "scripts.test_suite", "unit"], env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert ".test-run" in result.stderr and "end your turn" in result.stderr
    assert "FileNotFoundError" not in result.stderr


def _tickets(lock: Path) -> list[Path]:
    return sorted(lock.with_name(lock.name + ".tickets").glob("gate-*"))


def test_the_slot_excludes_a_second_run_and_frees_itself(tmp_path):
    lock = tmp_path / "slot.lock"
    with heavy_slot(lock, wait_seconds=0):
        with pytest.raises(RuntimeError, match="another llm-bawt test suite"):
            with heavy_slot(lock, wait_seconds=0):
                pytest.fail("two runs at once")
        assert len(_tickets(lock)) == 1  # the refused run took its ticket back
    assert _tickets(lock) == []
    with heavy_slot(lock, wait_seconds=0):
        pass


def test_a_live_earlier_ticket_goes_first_and_a_dead_one_does_not_count(tmp_path):
    lock = tmp_path / "slot.lock"
    tickets = tmp_path / "slot.lock.tickets"
    tickets.mkdir()
    earlier = tickets / "gate-00000000000000000000-earlier"
    with earlier.open("x+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="another llm-bawt test suite"):
            with heavy_slot(lock, wait_seconds=0):
                pytest.fail("passed a waiter that came first")
    with heavy_slot(lock, wait_seconds=0):  # its owner is gone
        assert not earlier.exists()
