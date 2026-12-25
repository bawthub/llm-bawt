"""TASK-4029: a hung test names itself, and the watchdog can't crash Python."""

from __future__ import annotations

from pathlib import Path
import signal
import subprocess
import sys

import pytest

from tests.hang_watchdog import FAIL_INI, INI, watch

ROOT = Path(__file__).resolve().parents[1]

# Python calls in a tight loop: frames are created and freed all the time, which
# is what made faulthandler's own timer thread read freed memory.
BUSY = """
import time
from tests.hang_watchdog import watch

def leaf():
    return None

def busy_loop(end):
    while time.monotonic() < end:
        leaf()

for _ in range(200):
    with watch("a busy test", 0.001, 2):
        busy_loop(time.monotonic() + 0.004)
print("survived")
"""


def _python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=30)


@pytest.mark.real_process(reason="a crash would take the test runner with it")
def test_a_busy_test_is_named_and_python_survives():
    done = _python(BUSY)
    assert done.returncode == 0, signal.strsignal(-done.returncode) if done.returncode < 0 else done.stderr[-500:]
    assert "survived" in done.stdout
    assert "Still running after 0.001s: a busy test" in done.stderr and "in busy_loop" in done.stderr


@pytest.mark.real_process(reason="the watchdog ends its process")
def test_exit_ends_a_process_that_hangs():
    done = _python("import threading\nfrom tests.hang_watchdog import watch\n"
                   "with watch('stuck', 0.05, 2, exit=True):\n    threading.Event().wait()\n")
    assert done.returncode == 1 and "Still running after 0.05s: stuck" in done.stderr


@pytest.mark.real_process(reason="the hung test ends a pytest worker")
def test_a_hung_test_fails_the_run_by_name_and_the_rest_still_run(tmp_path):
    (tmp_path / "test_x.py").write_text(
        "import threading\ndef test_stuck():\n    threading.Event().wait()\ndef test_fine():\n    pass\n")
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-n", "1", "-p", "no:cacheprovider", "-p", "tests.hang_watchdog",
         "-c", "/dev/null", "--rootdir", str(tmp_path), "-o", f"{INI}=0.2", "-o", f"{FAIL_INI}=0.5",
         str(tmp_path / "test_x.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "crashed while running" in done.stdout and "test_stuck" in done.stdout
    assert "1 failed, 1 passed" in done.stdout


def test_a_test_that_finishes_in_time_prints_nothing(tmp_path):
    with (tmp_path / "out").open("w+") as out:
        with watch("quick", 30, out.fileno()):
            pass
        out.seek(0)
        assert out.read() == ""


def test_the_suite_uses_this_watchdog_and_not_pytests(pytestconfig):
    assert 0 < float(pytestconfig.getini(INI)) < float(pytestconfig.getini(FAIL_INI))
    assert not float(pytestconfig.getini("faulthandler_timeout") or 0)
