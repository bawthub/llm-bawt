"""The workspace's network fence: routing rules every user but root has to follow.

The rules live in the container's own network, so they need nothing from the host and
work the same on Linux, WSL and Docker Desktop. They match addresses, not names, so
DNS can't get around them. A bot runs without capabilities and can't change them.

Loopback stays open: the kernel answers it before any rule here is read.
"""
from __future__ import annotations

import ipaddress
import os
import subprocess
from collections.abc import Callable, Iterable, Sequence

#: Our routing table, and the priority of the rule that sends users to it.
TABLE = "4939"
PRIORITY = "100"
#: The door's own rule, read before that one.
DOOR_PRIORITY = "99"
#: Everyone but root.
USERS = "1-4294967294"

#: Every IPv4 range that isn't the public internet.
NOT_PUBLIC = (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "169.254.0.0/16", "172.16.0.0/12",
    "192.0.0.0/24", "192.168.0.0/16", "198.18.0.0/15", "224.0.0.0/4", "240.0.0.0/4",
)

Run = Callable[[Sequence[str]], None]


class FenceError(RuntimeError):
    """The fence isn't in place, so no bot may start."""


def _ip(argv: Sequence[str]) -> None:
    done = subprocess.run(["ip", *argv], capture_output=True, text=True, timeout=10, check=False)
    if done.returncode:
        raise FenceError(f"ip {' '.join(argv)}: {done.stderr.strip() or done.returncode}")


def _host(address: str) -> str:
    return f"{ipaddress.IPv4Address(address)}/32"


class Fence:
    """The rules, and the addresses refused on top of the private ranges."""

    def __init__(self, run: Run = _ip, *, ipv6: bool | None = None) -> None:
        self._run = run
        # A kernel without IPv6 has nothing to close there, and refuses the rules.
        self._ipv6 = os.path.exists("/proc/net/if_inet6") if ipv6 is None else ipv6
        self._refused: set[str] = set()
        self._internet = False

    @property
    def internet(self) -> bool:
        return self._internet

    def raise_up(self, *, door: str, port: int) -> None:
        """Close everything but the ``door``: one TCP ``port`` at BawtHub's address.

        The public internet stays closed too until :meth:`refuse_own` has been told
        this network's own public address.
        """
        self._run(["route", "replace", "prohibit", "default", "table", TABLE])
        for network in NOT_PUBLIC:
            self._run(["route", "replace", "prohibit", network, "table", TABLE])
        if self._ipv6:
            self._run(["-6", "route", "replace", "prohibit", "default", "table", TABLE])
        # Last: a user must never be sent to a half-filled table.
        for family in ("-4", "-6") if self._ipv6 else ("-4",):
            self._run([family, "rule", "add", "priority", PRIORITY, "uidrange", USERS, "lookup", TABLE])
        self._run(["-4", "rule", "add", "priority", DOOR_PRIORITY, "uidrange", USERS,
                   "to", _host(door), "ipproto", "tcp", "dport", str(port), "lookup", "main"])
        self._internet = False

    def refuse_own(self, addresses: Iterable[str]) -> None:
        """Refuse exactly these public addresses, then open the rest of the internet.

        With none known the internet closes again: an unknown address can't be refused.
        """
        wanted = {_host(address) for address in addresses}
        if not wanted:
            self._run(["route", "replace", "prohibit", "default", "table", TABLE])
            self._internet = False
            return
        for address in sorted(wanted - self._refused):
            self._run(["route", "replace", "prohibit", address, "table", TABLE])
            self._refused.add(address)
        for address in sorted(self._refused - wanted):
            self._run(["route", "del", "prohibit", address, "table", TABLE])
            self._refused.discard(address)
        if not self._internet:
            self._run(["route", "del", "prohibit", "default", "table", TABLE])
            self._internet = True


__all__ = ["DOOR_PRIORITY", "Fence", "FenceError", "NOT_PUBLIC", "PRIORITY", "TABLE", "USERS"]
