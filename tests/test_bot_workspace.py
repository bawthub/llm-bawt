"""The workspace's fence and users (TASK-4939)."""
from __future__ import annotations

import ipaddress

import pytest

from agent_bridge.bot_workspace.fence import NOT_PUBLIC, TABLE, Fence, FenceError
from agent_bridge.bot_workspace.users import WorkspaceUsers, pair_of


class Kernel:
    """Applies the ``ip`` calls to a table, and answers whether a user gets out."""

    def __init__(self) -> None:
        self.routes: set[str] = set()
        self.ruled = False
        self.door: tuple[str, str] | None = None
        self.open_before_rule: bool | None = None

    def __call__(self, argv) -> None:
        argv = list(argv)
        if "rule" in argv:
            if "dport" in argv:
                assert argv[argv.index("ipproto") + 1] == "tcp"
                self.door = (argv[argv.index("to") + 1], argv[argv.index("dport") + 1])
            elif argv[0] == "-4":
                self.open_before_rule = self.reaches("1.1.1.1")
                self.ruled = True
            return
        if argv[0] == "-6":
            return
        assert argv[-2:] == ["table", TABLE]
        assert argv[2] == "prohibit"  # nothing private is ever opened here
        target = argv[3]
        target = "0.0.0.0/0" if target == "default" else target
        if argv[1] == "del":
            self.routes.remove(target)
        else:
            self.routes.add(target)

    def reaches(self, address: str, port: int = 443) -> bool:
        if self.door == (f"{address}/32", str(port)):
            return True
        return not any(ipaddress.ip_address(address) in ipaddress.ip_network(net) for net in self.routes)


@pytest.fixture
def up():
    kernel = Kernel()
    fence = Fence(kernel)
    fence.raise_up(door="172.30.0.2", port=8700)
    return kernel, fence


def test_only_the_door_is_open_until_the_public_address_is_known(up):
    kernel, fence = up
    assert kernel.ruled and kernel.open_before_rule is False
    assert kernel.reaches("172.30.0.2", 8700) and not kernel.reaches("172.30.0.2", 8642)
    assert not kernel.reaches("172.30.0.3") and not kernel.reaches("1.1.1.1")
    assert not fence.internet


def test_the_internet_opens_without_the_home_or_its_public_address(up):
    kernel, fence = up
    fence.refuse_own(["203.0.113.7"])
    assert kernel.reaches("1.1.1.1") and fence.internet
    for address in ("10.0.0.1", "192.168.1.1", "172.18.0.1", "169.254.169.254", "100.64.0.1", "203.0.113.7"):
        assert not kernel.reaches(address), address


def test_a_changed_address_swaps_and_an_unknown_one_closes_the_internet(up):
    kernel, fence = up
    fence.refuse_own(["203.0.113.7"])
    fence.refuse_own(["203.0.113.8"])
    assert not kernel.reaches("203.0.113.8") and kernel.reaches("203.0.113.7")
    fence.refuse_own([])
    assert not kernel.reaches("1.1.1.1") and not fence.internet
    fence.refuse_own(["203.0.113.8"])
    assert kernel.reaches("1.1.1.1") and not kernel.reaches("203.0.113.8")


def test_a_rule_that_fails_is_an_error_not_an_open_fence():
    def broken(argv):
        raise FenceError("no permission")

    with pytest.raises(FenceError):
        Fence(broken).raise_up(door="172.30.0.2", port=8700)


def test_every_private_range_python_knows_is_refused():
    refused = [ipaddress.ip_network(net) for net in NOT_PUBLIC]
    for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10"):
        assert any(ipaddress.ip_network(net).subnet_of(big) for big in refused)


def test_each_chat_has_its_own_user_and_a_pair_shares_its_group(tmp_path):
    users = WorkspaceUsers(tmp_path / "users.json")
    main, side = users.get("ada:sam"), users.get("ada:sam:side")
    other_person, other_bot = users.get("ada:kim"), users.get("bix:sam")
    assert main.gid == side.gid
    assert len({main.uid, side.uid, other_person.uid, other_bot.uid}) == 4
    assert len({main.gid, other_person.gid, other_bot.gid}) == 3
    assert not {u.uid for u in (main, side, other_person, other_bot)} & {main.gid, other_person.gid, other_bot.gid}


def test_numbers_survive_a_restart_and_a_damaged_file_stops_it(tmp_path):
    path = tmp_path / "users.json"
    first = WorkspaceUsers(path).get("ada:sam")
    again = WorkspaceUsers(path)
    assert again.get("ada:sam") == first and again.get("bix:sam").uid > first.uid
    assert path.stat().st_mode & 0o077 == 0
    path.write_text("{")
    with pytest.raises(ValueError):
        WorkspaceUsers(path)


@pytest.mark.parametrize("key", ["", "ada", "ada:", ":sam", "main"])
def test_a_key_without_a_bot_and_person_gets_no_user(key):
    with pytest.raises(ValueError):
        pair_of(key)
