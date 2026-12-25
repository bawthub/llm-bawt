"""A new install starts closed, an existing one keeps its ports, and health says which (audit F004)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from llm_bawt.api_auth import mcp, wiring
from llm_bawt.api_auth.mode import MODE_ENV, ModeResolver
from llm_bawt.service.health_checks import DEGRADED, OK, check_login_checks

ROOT = Path(__file__).resolve().parents[1]


def _template() -> dict[str, str]:
    lines = (ROOT / ".env.docker").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if re.match(r"[A-Z]", line))


def _ports(env: dict[str, str]) -> list[str]:
    raw = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["app"]["ports"]
    return [re.sub(r"\$\{(\w+):-([^}]*)\}", lambda m: env.get(m[1]) or m[2], port) for port in raw]


def test_the_env_template_is_loopback_with_login_checks_on():
    env = _template()
    assert _ports(env) == ["127.0.0.1:8001:8001", "127.0.0.1:8642:8642"]
    for mode_env in (MODE_ENV, mcp.MODE_ENV):
        assert ModeResolver(lambda: {}, environ=env, mode_env=mode_env).mode() == "enforce"


def test_an_env_file_without_the_new_lines_keeps_its_ports():
    assert _ports({}) == ["8001:8001", "8642:8642"]
    assert _ports({"MCP_PORT": "9001"}) == ["9001:8001", "8642:8642"]


def _broken():
    raise RuntimeError("database down")


@pytest.mark.parametrize("settings,status,says", [
    (lambda: {"k": "enforce"}, OK, None),
    (lambda: {"k": "off"}, OK, "warning: login checks are off on port {port}"),
    (lambda: {"k": "log"}, OK, "warning: port {port} lets requests in"),
    (_broken, DEGRADED, "port {port} refuses every request"),
])
def test_health_says_when_login_checks_are_not_enforced(monkeypatch, settings, status, says):
    for module in (wiring, mcp):
        monkeypatch.setattr(module, "RESOLVER", ModeResolver(settings, environ={}, setting_key="k"))
    rows = check_login_checks()
    assert [row["name"] for row in rows] == ["api.login_checks", "mcp.login_checks"]
    for row, port in zip(rows, (8642, 8001)):
        assert row["status"] == status
        assert (row["reason"] is None) if says is None else says.format(port=port) in row["reason"]
