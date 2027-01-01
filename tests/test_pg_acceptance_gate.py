"""Gate contracts: an absent DB or zero executed private tests cannot turn green."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests import conftest


def _controller_config() -> Mock:
    """A non-worker config: pytest-xdist marks workers with ``config.workerinput``."""
    config = Mock()
    del config.workerinput
    return config


def _report(name: str, outcome: str) -> pytest.TestReport:
    return pytest.TestReport(nodeid=f"tests/test_sample.py::{name}", location=("tests/test_sample.py", 0, name),
                             keywords={}, outcome=outcome, longrepr=None, when="call")


PASSED, SKIPPED = _report("test_ran", "passed"), _report("test_did_not_run", "skipped")


@pytest.mark.parametrize("passed,skipped,expected", [
    ([], [], pytest.ExitCode.TESTS_FAILED),
    ([PASSED], [SKIPPED], pytest.ExitCode.TESTS_FAILED),
    ([PASSED], [], None),
], ids=["nothing-ran", "one-skipped", "all-passed"])
def test_acceptance_exit_status_requires_passes_without_skips(monkeypatch, capsys, passed, skipped, expected):
    monkeypatch.setattr(conftest.pg_connection_guard, "uninstall", Mock())
    config = _controller_config()
    config.getoption.return_value = True
    config.pluginmanager.get_plugin.return_value.stats = {"passed": passed, "skipped": skipped}
    session = SimpleNamespace(config=config, exitstatus=None)
    conftest.pytest_sessionfinish(session, 0)
    assert session.exitstatus == expected
    # A gate that fails on a skip says which test it was.
    assert ("tests/test_sample.py::test_did_not_run" in capsys.readouterr().out) == bool(skipped)


def test_xdist_worker_leaves_whole_run_gates_to_the_controller(monkeypatch):
    # A worker sees only its slice (and no terminal stats); judging there would fail
    # every parallel run. The controller receives all reports and judges once.
    uninstall = Mock()
    monkeypatch.setattr(conftest.pg_connection_guard, "uninstall", uninstall)
    config = Mock(workerinput={"workerid": "gw0"})
    config.getoption.return_value = True
    config.pluginmanager.get_plugin.return_value.stats = {}
    session = SimpleNamespace(config=config, exitstatus=None)
    conftest.pytest_sessionfinish(session, 0)
    assert session.exitstatus is None
    uninstall.assert_called_once()
