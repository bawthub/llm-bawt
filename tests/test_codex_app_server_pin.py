"""TASK-2837: the app-server pin must follow the codex the image installs.

TASK-2803 bumped the agent-bridge constraints to codex 0.174.0 while
``APP_SERVER_VERSION`` stayed 0.163.0, and every ``app_server`` send (and
every history seed) failed in production. Bump them together, with the
generated schema fixtures for the new version.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

from agent_bridge.chatgpt_models import CHATGPT_MODELS_CLIENT_VERSION
from codex_bridge.app_server import APP_SERVER_VERSION
from codex_bridge.transport import codex_executable

ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = ROOT / "docker" / "agent-bridge-constraints.txt"
FIXTURES = ROOT / "tests" / "fixtures" / "codex_app_server"


def _pinned(package: str) -> str:
    match = re.search(
        rf"^{re.escape(package)}==(\S+)\s*$", CONSTRAINTS.read_text(), re.MULTILINE
    )
    assert match, f"{package} is not pinned in {CONSTRAINTS.name}"
    return match.group(1)


def test_app_server_pin_matches_the_installed_codex():
    for package in ("openai-codex", "openai-codex-cli-bin"):
        assert _pinned(package) == APP_SERVER_VERSION, (
            f"{CONSTRAINTS.name} installs {package} {_pinned(package)} but "
            f"codex_bridge.app_server.APP_SERVER_VERSION is {APP_SERVER_VERSION}"
        )


def test_an_install_that_still_sets_codex_bin_runs_the_packaged_codex(monkeypatch):
    """TASK-3990: a custom binary worked on ``codex exec``; carried through the
    update, it must not fail every turn on the version check."""
    monkeypatch.setenv("CODEX_BIN", "/opt/custom/codex")
    monkeypatch.setitem(sys.modules, "codex_cli_bin",
                        SimpleNamespace(bundled_codex_path=lambda: Path("/packaged/codex")))
    assert codex_executable() == "/packaged/codex"


def test_model_discovery_fallback_matches_the_installed_codex():
    """TASK-3850: a stale fallback hides newer models from discovery."""
    assert CHATGPT_MODELS_CLIENT_VERSION == _pinned("openai-codex-cli-bin")


def test_only_the_pinned_version_has_schema_fixtures():
    assert [path.name for path in FIXTURES.iterdir()] == [APP_SERVER_VERSION], (
        "delete the previous version's folder when you bump the pin"
    )
    for name in ("ClientNotification", "ClientRequest", "ServerNotification", "ServerRequest"):
        assert (FIXTURES / APP_SERVER_VERSION / f"{name}.json").is_file(), (
            f"generate with: codex app-server generate-json-schema --out "
            f"tests/fixtures/codex_app_server/{APP_SERVER_VERSION}"
        )
