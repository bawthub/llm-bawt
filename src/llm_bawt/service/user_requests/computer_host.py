"""The login bots get on the computer BawtHub runs on (TASK-4785).

People read about it in a browser that may be on another computer, so the
question names this one: its system, its name and the account.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from sqlalchemy import text

from ...agent_backends.installation_context import OWN_HOST
from ...utils.config import Config
from ...utils.db import get_shared_engine
from ..dependencies import get_ops_service, get_service
from ..first_run import install_facts

log = logging.getLogger(__name__)

#: The question shouldn't wait on Docker; without a name it says "the computer running BawtHub".
NAME_TIMEOUT_SECONDS = 3
#: Docker Desktop and its kernel answer with their own name, not the computer's.
_NOT_NAMES = frozenset({"", "docker-desktop", "linuxkit"})

#: Read once: it doesn't change while the app runs.
_name: str | None = None


def _system(facts: dict[str, Any]) -> str:
    kernel = os.uname().release.lower()
    if "microsoft" in kernel:
        return "windows"
    return "mac" if "linuxkit" in kernel or str(facts.get("system")).startswith("macOS") else "linux"


def _account(facts: dict[str, Any]) -> str | None:
    """The account the installer registered for bots, else the one it recorded."""
    with get_shared_engine(Config()).connect() as conn:
        login = conn.execute(text("SELECT login_user FROM ops_host_access WHERE host = :host ORDER BY id LIMIT 1"),
                             {"host": OWN_HOST}).scalar()
    return login or facts.get("account")


def _read_name() -> str:
    global _name
    if _name is None:
        _name = str(get_ops_service(get_service().config).away_network().get("computer") or "")
    return _name


async def _computer(system: str) -> str | None:
    if system == "mac":
        return None
    try:
        name = await asyncio.wait_for(asyncio.to_thread(_read_name), NAME_TIMEOUT_SECONDS)
    except Exception as error:  # noqa: BLE001 - the name is a courtesy, never a reason to hide the question
        log.info("this computer's name is unreadable: %s", type(error).__name__)
        return None
    return None if name in _NOT_NAMES else name


async def read() -> dict[str, str | None]:
    """``{system: linux|mac|windows, computer, account}``; unknown parts are None."""
    def recorded():
        facts = install_facts(get_service().config)
        try:
            account = _account(facts)
        except Exception as error:  # noqa: BLE001 - as above
            log.info("the bots' account is unreadable: %s", type(error).__name__)
            account = facts.get("account")
        return _system(facts), account

    system, account = await asyncio.to_thread(recorded)
    return {"system": system, "computer": await _computer(system), "account": account}


__all__ = ["read"]
