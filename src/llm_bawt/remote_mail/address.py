"""``bot@install`` addresses for bots on another install (TASK-2946)."""
from __future__ import annotations

import re
from dataclasses import dataclass

BOT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
INSTALL_RE = re.compile(r"^[a-z][a-z0-9_-]{0,30}$")
MAX_ADDRESS = 128


class AddressError(ValueError):
    """Not a valid remote bot address."""


@dataclass(frozen=True)
class RemoteAddress:
    bot: str
    install: str

    def __str__(self) -> str:
        return f"{self.bot}@{self.install}"


def is_remote_address(value: str | None) -> bool:
    return "@" in (value or "")


def parse_address(value: str | None) -> RemoteAddress:
    text = (value or "").strip().lower()
    bot, sep, install = text.partition("@")
    if not sep or len(text) > MAX_ADDRESS or not BOT_RE.fullmatch(bot) or not INSTALL_RE.fullmatch(install):
        raise AddressError(
            f"{value!r} is not a bot address on another install; use bot@install, "
            "for example beta@hub")
    return RemoteAddress(bot, install)


def valid_bot(value: str | None) -> str:
    bot = (value or "").strip().lower()
    if not BOT_RE.fullmatch(bot):
        raise AddressError("invalid bot id")
    return bot


def valid_install_name(value: str | None) -> str:
    name = (value or "").strip().lower()
    if not INSTALL_RE.fullmatch(name):
        raise AddressError("invalid install name")
    return name
