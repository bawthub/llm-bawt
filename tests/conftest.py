"""Test-suite-wide fixtures and the deselection visibility guard (TASK-780).

The default marker filter in ``pyproject.toml`` (`-m 'not service and not
llm_call and not integration'`) silently drops whole test files — the biggest
being ``test_inter_bot_delivery.py`` (~25 tests, module-scoped
``pytestmark = pytest.mark.integration``). Under a bare ``pytest`` / ``make
test`` those files vanish from the report with no visible signal, so an agent
verifying an inter-bot / dispatcher / capability change could see green and
have executed none of the relevant tests. TASK-780.

The ``pytest_deselected`` hook below records every item pytest drops (marker
filter, ``-k``, ``--lf``, whatever) and the ``pytest_terminal_summary`` hook
prints a bright end-of-run warning naming any FILE that was fully deselected
(zero surviving items) plus the exact invocation to run them.

The default stays hermetic — this hook does not change what runs, only what
gets reported. A dev/CI run without a live DB still passes; the warning just
tells whoever reads the output "there are ~25 more tests you didn't run,
here's how."
"""

from __future__ import annotations

import pytest

from collections import defaultdict
from pathlib import Path
from scripts.heavy_guard import guard_pytest
from tests import git_env_guard
from tests import pg_connection_guard
from tests.suite_manifest import PG_ACCEPTANCE_SUITES, unregistered_pg_files

# Root conftest is imported before nested conftests and test modules; a
# pytest_configure hook would be too late for their import-time side effects.
# Plugins loaded before this root conftest remain outside this boundary.
pg_connection_guard.install()
git_env_guard.install()

pytest_plugins = ("tests.hang_watchdog", "tests.private_postgres", "tests.session_lifecycle_pg_fixtures")


def pytest_addoption(parser):
    parser.addoption("--require-pg-acceptance", action="store_true", default=False,
                     help="fail if any private-cluster acceptance suite is absent or skipped")
    parser.addoption("--require-no-skips", action="store_true", default=False,
                     help="fail when any selected test skips or xfails")


def _require_pg_acceptance(config):
    return config.getoption("--require-pg-acceptance")


def pytest_configure(config):
    # Every run checks this, so a focused run catches it before the change lands.
    if unregistered := unregistered_pg_files(Path(__file__).parent):
        raise pytest.UsageError("add these PostgreSQL test files to PG_ACCEPTANCE_SUITES in "
                                f"tests/suite_manifest.py: {', '.join(unregistered)}")
    guard_pytest(config.args, Path(config.invocation_params.dir), Path(__file__).resolve().parents[1])
    if config.getoption("--require-pg-acceptance"):
        pg_connection_guard.require_private_only()
    # Per-file counters of deselected vs surviving items. Populated across the
    # collection lifecycle (pytest_deselected + pytest_collection_finish) and
    # read in pytest_terminal_summary.
    config._task780_deselected_by_file = defaultdict(int)
    config._task780_surviving_by_file = defaultdict(int)


def pytest_collection_modifyitems(config, items):
    # TASK-2699: an ops test container has no host policy or host CLIs.
    from tests.host_only import deselect_host_only

    deselect_host_only(config, items)


def pytest_deselected(items):
    # pytest calls this with every item removed by the -m/-k expression.
    if not items:
        return
    counters = getattr(items[0].config, "_task780_deselected_by_file", None)
    if counters is None:
        return
    for item in items:
        counters[str(item.path)] += 1


def pytest_collection_finish(session):
    # ``session.items`` here is the POST-deselection surviving list — the
    # tests that will actually run. Anything in _task780_deselected_by_file
    # whose file has 0 survivors is fully dropped by the filter.
    # (pytest_collection_modifyitems runs BEFORE deselection under `-m`,
    # so its items list would count the deselected tests as "selected"
    # and make the diff useless. Use this hook instead.)
    for item in session.items:
        session.config._task780_surviving_by_file[str(item.path)] += 1
    if _require_pg_acceptance(session.config):
        selected = [item.nodeid for item in session.items]
        missing = [suite for suite in PG_ACCEPTANCE_SUITES
                   if not any(suite in nodeid for nodeid in selected)]
        if missing:
            pytest.exit(f"PostgreSQL acceptance gate missing selected suites: {missing}", returncode=1)


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    stats = reporter.stats if reporter is not None else {}
    # Under pytest-xdist the controller receives every worker's reports, so the
    # whole-run gates (passes, skips) are judged there exactly once;
    # a worker only sees its own slice.
    is_xdist_worker = hasattr(config, "workerinput")
    if exitstatus == 0 and not is_xdist_worker:
        if _require_pg_acceptance(config) and not stats.get("passed"):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
            print("PostgreSQL acceptance gate requires executed passes")
        if (_require_pg_acceptance(config) or config.getoption("--require-no-skips")) and (
            stats.get("skipped") or stats.get("xfailed")
        ):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
            print("Test gate requires zero skips/xfails")
    pg_connection_guard.uninstall()


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    # The detailed missing-file warning describes the *default* filter only.
    # Explicit suite selections print their own counts; listing thousands of
    # intentionally deselected tests there obscures failures.
    if config.getoption("markexpr") != "not service and not llm_call and not integration":
        return
    deselected = getattr(config, "_task780_deselected_by_file", {}) or {}
    surviving = getattr(config, "_task780_surviving_by_file", {}) or {}
    fully_dropped = sorted(
        path for path, count in deselected.items()
        if count > 0 and surviving.get(path, 0) == 0
    )
    if not fully_dropped:
        return
    tr = terminalreporter
    tr.write_sep("=", "MARKER-DESELECTED FILES (TASK-780)", yellow=True, bold=True)
    tr.write_line(
        "The default filter (-m 'not service and not llm_call and not integration')",
        yellow=True,
    )
    tr.write_line(
        "silently dropped these whole files. Green above does NOT mean they passed:",
        yellow=True,
    )
    for path in fully_dropped:
        count = deselected.get(path, 0)
        tr.write_line(f"  - {path}  ({count} test{'s' if count != 1 else ''})", yellow=True)
    tr.write_line("", yellow=True)
    tr.write_line("To run them:", yellow=True, bold=True)
    tr.write_line("  make test-integration   # optional", yellow=True)
    tr.write_line(
        "  make test-pg-acceptance # required private PostgreSQL SQL tests",
        yellow=True,
    )


@pytest.fixture(autouse=True)
def no_leftover_log_ids():
    """A turn's code run straight on the test thread leaves its log ids bound there."""
    from agent_bridge import logfmt

    token = logfmt._ctx.set({})
    yield
    logfmt._ctx.reset(token)


@pytest.fixture(autouse=True)
def force_fs_media_backend(monkeypatch):
    """Never let the unit suite talk to Garage (TASK-847).

    Bridge containers and echo export ``LLM_BAWT_STORAGE_BACKEND=s3`` plus real
    credentials, and ``MediaStore(root=tmp_path)`` honours them — so a plain
    ``pytest`` run would spray synthetic blobs into the production bucket.
    Pin the unit tests to the filesystem backend; S3 behaviour is covered by
    ``tests/test_object_store.py`` with explicit ``S3Config`` objects.
    """
    monkeypatch.setenv("LLM_BAWT_STORAGE_BACKEND", "fs")
    monkeypatch.setenv("LLM_BAWT_S3_FALLBACK_FS", "false")


@pytest.fixture(autouse=True)
def setup_gated_tools_listed(monkeypatch):
    """Tool listings never read stored API keys (TASK-3682).

    Setup gating has its own tests in test_media_provider_keys.py, which put
    the real checks back.
    """
    from llm_bawt.mcp_server import catalog
    monkeypatch.setattr(catalog, "SETUP_GATED_TOOLS", {})


@pytest.fixture(autouse=True)
def sessions_not_private(monkeypatch):
    """Session privacy lookups never open the configured database (TASK-3002).

    Every session-scoped writer resolves its sink through
    ``persistence_for_session``; unit tests see ordinary (durable) sessions.
    ``tests/test_session_persistence.py`` covers private sessions explicitly.
    """
    from llm_bawt.sessions import persistence

    monkeypatch.setattr(persistence, "_lookup_private", lambda _sid: False)
    persistence._private_cache.clear()


@pytest.fixture(autouse=True)
def computer_open_without_a_database(monkeypatch):
    """A turn run with no database is not locked off the computer (TASK-4073).

    The real rule locks when it can't read the setting. ``tests/test_computer_lock.py``
    covers it, and any test that supplies an engine still gets it.
    """
    from llm_bawt.agent_backends import agent_bridge

    real = agent_bridge.turn_lock
    monkeypatch.setattr(agent_bridge, "turn_lock",
                        lambda engine, backend: None if engine is None else real(engine, backend))


@pytest.fixture(autouse=True)
def no_credential_event_delivery(monkeypatch):
    """Never write provider credential events or push alerts from tests (TASK-2974).

    Credential refresh and login tests reach ``credential_events.record``; its
    background delivery would open the configured database and notifier.
    ``tests/test_credential_events.py`` patches delivery back in explicitly.
    """
    from llm_bawt.service.usage import claude_oauth, codex_oauth, credential_events

    monkeypatch.setattr(credential_events, "_dispatch", lambda *_a, **_k: None)
    monkeypatch.setattr(credential_events, "_alerted", set())
    monkeypatch.setattr(credential_events, "_written", {})
    # Each test starts with logins that never failed and hold nothing unsaved.
    monkeypatch.setattr(claude_oauth, "_logins", {})
    monkeypatch.setattr(codex_oauth, "login", codex_oauth.CodexLogin(codex_oauth.login.provider))


@pytest.fixture(autouse=True)
def isolated_master_key_file(monkeypatch, request):
    """Never read or mint the real ``~/.config/llm-bawt/secret.key`` (TASK-2399).

    With the key moved off that path, an unguarded test reaching
    ``crypto._load_or_create_key`` minted a fresh key file on the host. Each
    test gets its own lazily created temp path; tests that patch ``_key_file``
    or set ``LLM_BAWT_SECRET_KEY`` themselves still win.
    """
    from llm_bawt.service.providers import crypto

    real_key_file = crypto._key_file
    real_home = Path.home()

    def test_key_file():
        if Path.home() != real_home:  # the test already pointed HOME at a temp dir
            return real_key_file()
        return request.getfixturevalue("tmp_path") / "llm-bawt" / "secret.key"

    monkeypatch.setattr(crypto, "_key_file", test_key_file)


@pytest.fixture
def persisted_master_key(isolated_master_key_file):
    """A valid synthetic root already on disk at the test's isolated key path.

    Since TASK-2381 every app MCP call derives its service key. Without a
    persisted root, the first derivation runs the missing-root guard's
    encrypted-record queries inside a test's measured SQL and resolves the
    lazy ``tmp_path`` from whatever thread made the call. Tests that measure
    SQL around app requests opt in; missing-root guard tests do not.
    """
    from cryptography.fernet import Fernet

    from llm_bawt.service.providers import crypto

    path = crypto._key_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(Fernet.generate_key())
    return path


@pytest.fixture(autouse=True)
def no_derived_bawthub_service_token(monkeypatch):
    """Never derive the BawtHub service token from a real master key (TASK-1472).

    With no override set, llm-bawt derives the token from the master Fernet
    key, which on echo is the live ``~/.config/llm-bawt/secret.key``. Tests that
    need derivation patch it back in with a fixture key; everyone else sees the
    pre-derivation behaviour (no token, no bearer) and nothing is exported.
    """
    from llm_bawt.bawthub_auth import service_token

    def refuse() -> str:
        raise RuntimeError("tests never derive from a real master key")

    monkeypatch.setattr(service_token, "derive_service_token", refuse)
    monkeypatch.setattr(service_token._SOURCE, "_derived", None)
    monkeypatch.delenv(service_token.EXPORT_FILE_ENV, raising=False)
