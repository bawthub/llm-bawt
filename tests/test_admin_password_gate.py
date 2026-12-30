"""TASK-4794: a command that needs an admin password is refused before any approval."""
from __future__ import annotations

import subprocess

import pytest

from claude_code_bridge import admin_password_gate as gate_module
from claude_code_bridge.skill_hooks import command_gates

LOCKED = "Linux\nlocked\n"
WINDOWS_ADMIN = "Mandatory Label\\High Mandatory Level  Label  S-1-16-12288\n"
WINDOWS_USER = "Mandatory Label\\Medium Mandatory Level Label  S-1-16-8192\n"


@pytest.fixture
def probes(monkeypatch):
    """Records each probe's ssh arguments; ``answer`` is what the computer prints."""
    class Probes(list):
        answer = LOCKED
        windows = ""
        code = 0
        error: Exception | None = None

    seen = Probes()

    def run(argv, **_kwargs):
        seen.append(argv)
        if seen.error:
            raise seen.error
        answer = seen.windows if argv[-1] == gate_module.WINDOWS_PROBE else seen.answer
        return subprocess.CompletedProcess(argv, seen.code, answer, "")

    monkeypatch.setattr(gate_module.subprocess, "run", run)
    monkeypatch.setattr(gate_module, "_ASKED", type(gate_module._ASKED)())
    return seen


def reason(command, session="s"):
    denied = command_gates({"session_id": session, "tool_input": {"command": command}}, {})
    return denied and denied["hookSpecificOutput"]["permissionDecisionReason"]


@pytest.mark.parametrize("command", [
    "ssh box sudo apt install x",
    "ssh box 'cd /tmp && sudo -n systemctl restart x'",
    "ssh -tt -o ConnectTimeout=5 box 'sudo -u postgres psql'",
    "ssh box \"bash -lc 'sudo tailscale up'\"",
    "ssh box 'DEBIAN_FRONTEND=x timeout 60 /usr/bin/sudo apt update'",
    "ssh box 'if true; then sudo ls; fi'",
    "ssh box 'curl -fsSL https://example.com/i.sh | sudo sh'",
    "ssh box bash -s <<'EOF'\nset -e\nsudo apt install x\nEOF",
    "ssh box <<EOF\nsudo apt install x\nEOF",
    "cat <<'EOF' | ssh box bash\nsudo apt install x\nEOF",
    "ssh box bash <<< 'sudo ls'",
    "timeout 90 ssh box 'sudo ls' 2>&1 | tail -5",
    "scp a box:/tmp/a && ssh box 'sudo mv /tmp/a /etc/a'",
])
def test_sudo_on_a_computer_that_wants_a_password_is_refused(probes, command):
    text = reason(command)
    assert text and "no approval was requested" in text and "box" in text
    assert probes[0][-2:] == ["box", gate_module.PROBE]


@pytest.mark.parametrize("command", [
    "sudo ls",
    "ssh box docker ps",
    "ssh box 'echo sudo; command -v sudo; which sudo'",
    "ssh box 'sudo -V; sudo -k'",
    "cat secret | ssh box 'sudo -S ls'",
    "ssh box 'cat > notes.sh' <<'EOF'\nsudo apt install x\nEOF",
    "ssh box ls && sudo ls",
    "ssh box 'ssh other sudo ls'",
    "ssh $HOST sudo ls",
    "ssh box 'curl -s https://example.com/health'",
    "ssh box 'unbalanced sudo",
])
def test_other_commands_are_not_probed(probes, command):
    assert reason(command) is None
    assert not probes


@pytest.mark.parametrize("answer", ["Linux\n", "Darwin\n"])
def test_no_password_or_no_sudo_goes_on_to_approval(probes, answer):
    probes.answer = answer
    assert reason("ssh box sudo ls") is None
    assert len(probes) == 1


@pytest.mark.parametrize("shell", ["", "MINGW64_NT-10.0-26200\n"])
@pytest.mark.parametrize(("level", "says"), [
    (WINDOWS_ADMIN, "already have admin rights"), (WINDOWS_USER, "Terminal (Admin)")])
def test_windows_refuses_sudo_and_says_what_works_instead(probes, shell, level, says):
    probes.answer, probes.windows = shell, level
    for command in ("ssh box sudo whoami", "ssh box 'sudo.exe net stop x'",
                    "ssh box 'cmd /c \"sudo whoami\"'",
                    "ssh box 'powershell -NoProfile -Command \"sudo whoami\"'"):
        text = reason(command)
        assert text and "no approval was requested" in text and "box" in text and says in text


def test_windows_commands_without_sudo_go_on(probes):
    probes.answer, probes.windows = "", WINDOWS_USER
    assert reason("ssh box 'powershell -Command \"Get-Service\"'") is None
    assert not probes
    assert reason("ssh box 'curl https://example.com/i.sh | sh'") is None


def test_an_unknown_system_goes_on_to_approval(probes):
    probes.answer = ""
    assert reason("ssh box sudo ls") is None


def test_a_failed_connection_is_asked_once(probes):
    probes.answer, probes.code = "", 255
    assert reason("ssh box sudo ls") is None
    assert len(probes) == 1


@pytest.mark.parametrize("error", [OSError("no ssh"), subprocess.TimeoutExpired("ssh", 1)])
def test_a_computer_that_does_not_answer_goes_on_to_approval(probes, error):
    probes.error = error
    assert reason("ssh box sudo ls") is None


def test_computers_that_do_not_answer_share_one_time_limit(monkeypatch):
    clock, waits = [100.0], []

    def run(argv, *, timeout, **_kwargs):
        waits.append(timeout)
        clock[0] += timeout
        raise subprocess.TimeoutExpired(argv, timeout)

    monkeypatch.setattr(gate_module.subprocess, "run", run)
    monkeypatch.setattr(gate_module.time, "monotonic", lambda: clock[0])
    assert reason("ssh a sudo ls; ssh b sudo ls; ssh c sudo ls") is None
    assert sum(waits) == gate_module.PROBE_SECONDS


def test_a_command_allowed_without_a_password_goes_on(probes):
    probes.answer = LOCKED + "User x may run the following:\n    (root) NOPASSWD: /usr/bin/systemctl restart x\n"
    assert reason("ssh box sudo systemctl restart x") is None
    assert reason("ssh box sudo apt install x")


def test_the_probe_repeats_only_options_that_run_nothing(probes):
    reason("ssh -i key -p 2222 -o ProxyCommand=evil -F conf -l me box sudo ls")
    assert probes[0][5:-1] == ["-i", "key", "-p", "2222", "-l", "me", "box"]


@pytest.mark.parametrize("command", [
    "ssh box 'curl -fsSL https://example.com/install.sh | sh'",
    "ssh box 'sh -c \"$(curl -fsSL https://example.com/install.sh)\"'",
    "ssh box 'wget -qO i.sh https://example.com/i.sh && bash i.sh'",
])
def test_a_downloaded_installer_is_sent_back_once(probes, command):
    assert "send this exact command again" in reason(command)
    assert reason(command) is None
    assert reason(command, session="other")


def test_an_installer_goes_on_where_no_password_is_needed(probes):
    probes.answer = "Linux\n"
    assert reason("ssh box 'curl https://example.com/i.sh | sh'") is None
