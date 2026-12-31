"""TASK-4785: the access question names the computer and login it is about."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from llm_bawt.service.user_requests import computer_host as host


@pytest.fixture
def here(monkeypatch):
    def setup(kernel, name="OFFICE-PC", facts=None, account="alex"):
        def away_network():
            if isinstance(name, Exception):
                raise name
            return {"computer": name}

        monkeypatch.setattr(host, "_name", None)
        monkeypatch.setattr(host.os, "uname", lambda: SimpleNamespace(release=kernel))
        monkeypatch.setattr(host, "get_service", lambda: SimpleNamespace(config=None))
        monkeypatch.setattr(host, "get_ops_service", lambda _config: SimpleNamespace(away_network=away_network))
        monkeypatch.setattr(host, "install_facts", lambda _config: facts or {})
        monkeypatch.setattr(host, "_account", lambda facts: account or facts.get("account"))
        return asyncio.run(host.read())
    return setup


@pytest.mark.parametrize("kernel, name, facts, expected", [
    ("6.6.87.2-microsoft-standard-WSL2", "OFFICE-PC", {}, ("windows", "OFFICE-PC")),
    ("6.6.87.2-microsoft-standard-WSL2", "docker-desktop", {}, ("windows", None)),
    ("6.10.14-linuxkit", "docker-desktop", {}, ("mac", None)),
    ("6.17.8-orbstack", "orbstack", {"system": "macOS 26.1"}, ("mac", None)),
    ("7.0.0-48-generic", "home-server", {}, ("linux", "home-server")),
])
def test_it_names_the_system_and_never_dockers_own(here, kernel, name, facts, expected):
    found = here(kernel, name, facts)
    assert (found["system"], found["computer"], found["account"]) == (*expected, "alex")


def test_what_cannot_be_read_is_left_out(here):
    assert here("7.0.0-48-generic", RuntimeError("down"), account=None) == {
        "system": "linux", "computer": None, "account": None}


def test_a_slow_docker_does_not_hold_the_question(here, monkeypatch):
    here("7.0.0-48-generic")
    monkeypatch.setattr(host, "NAME_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(host, "_read_name", lambda: time.sleep(0.2) or "late")
    assert asyncio.run(host._computer("linux")) is None
