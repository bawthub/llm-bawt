"""Refuse a remote command that can't work because of sudo there (TASK-4794, TASK-4869).

A bot reaches a computer over ``ssh`` with nobody at the keyboard, so ``sudo``
fails when that computer wants a password, and approving the command supplies
none. This asks the computer first, before any approval is requested. The bot
then gives the person the one command to run themselves.

Windows never lets a remote login use sudo, so there it is always refused. An
administrator's login needs none: it has admin rights already.

Only a clear answer refuses. Anything else (no sudo, no connection, sudo rules
this can't match) leaves the command as is.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping
import re
import subprocess
import time

_DEPTH = 4
_DESTINATION = re.compile(r"(?:ssh://)?[\w][\w.@:%\[\]-]*")
#: ssh options that take a value, and those of them the probe repeats. Others
#: could run a program or write a file, and nobody has approved anything yet.
_SSH_VALUES = "BbcDEeFIiJLlmOopQRSWw"
_SSH_KEPT = "iJlp"
#: sudo options that take a value.
_SUDO_VALUES = "CDghpRrTtUu"
_SUDO_LONG_VALUES = frozenset({
    "--close-from", "--chdir", "--group", "--host", "--prompt", "--chroot", "--role",
    "--type", "--command-timeout", "--other-user", "--user"})
#: The command brings its own password (-S, -A), or sudo asks for none (-V, -k, -K).
_SUDO_NO_PROMPT = re.compile(r"[SAVkK]")
_SUDO_LONG_NO_PROMPT = frozenset({
    "--stdin", "--askpass", "--version", "--help", "--reset-timestamp", "--remove-timestamp"})
_DOWNLOADERS = frozenset({"curl", "wget"})
_DOWNLOAD = re.compile(r"(?:^|[\s;&|(/])(?:curl|wget)\s")
_PATH_WORD = re.compile(r"[\w.+-]+")

#: The system's name, then "locked" when sudo is there and wants a password: it
#: exits 1 then. The rules that follow are printed without one only if some
#: command is allowed without one.
PROBE = ("sh -c 'uname -s; command -v sudo >/dev/null 2>&1 || exit 0; "
         "sudo -n true 2>/dev/null; [ $? -eq 1 ] || exit 0; "
         "echo locked; sudo -n -l 2>/dev/null; exit 0'")
#: For a computer without a shell of its own, or with Git's on Windows. Works in
#: cmd and PowerShell; the login's integrity level is a fixed id in every language.
WINDOWS_PROBE = "whoami /groups"
_WINDOWS_UNAME = ("MINGW", "MSYS", "CYGWIN")
_WINDOWS_LEVEL = re.compile(r"\bS-1-16-(\d+)\b")
_WINDOWS_ADMIN_LEVEL = 12288
_WINDOWS_SHELL = re.compile(r"(?:cmd|powershell|pwsh)(?:\.exe)?", re.I)
_WINDOWS_SCRIPT = re.compile(r"/[ck]|-c|-command", re.I)
#: For every question about one command together. A Windows computer that just started
#: can take over 12 to answer its first. The CLI drops this hook at 60, and with it the
#: approval check that runs next.
PROBE_SECONDS = 30

#: Installer commands already sent back once, per session.
_ASKED: OrderedDict[tuple[str, str], None] = OrderedDict()
_ASKED_MAX = 500


def _programs(command: str, depth: int = 0) -> Iterator[list[str]]:
    """The simple commands ``command`` runs, wrappers removed, ``sudo`` kept."""
    from .skill_hooks import _ASSIGNMENT, _COMMAND_PREFIXES, _RESERVED_PREFIXES, _SHELLS
    from .skill_hooks import _quoted_substitutions, _segments

    if depth > _DEPTH:
        return
    for body in _quoted_substitutions(command):
        yield from _programs(body, depth + 1)
    for words in _segments(command):
        while words and (_ASSIGNMENT.match(words[0]) or words[0] in _RESERVED_PREFIXES):
            words = words[1:]
        if words and _name(words[0]) in (_COMMAND_PREFIXES | {"timeout"}) - {"sudo"}:
            if _name(words[0]) == "command" and words[1:2] and words[1] in {"-v", "-V"}:
                continue
            # Wrapper options may take values: go on from the first word that matters.
            starts = (i for i, word in enumerate(words) if i and _name(word) in _SHELLS
                      | _DOWNLOADERS | {"sudo", "ssh"})
            words = words[next(starts, len(words)):]
        if not words:
            continue
        yield words
        if _name(words[0]) in _SHELLS:
            script = _inline_script(words)
            if script is not None:
                yield from _programs(script, depth + 1)
        elif _WINDOWS_SHELL.fullmatch(_name(words[0])):
            # cmd /c and powershell -Command run the rest of the line.
            at = next((i for i, word in enumerate(words) if _WINDOWS_SCRIPT.fullmatch(word)), None)
            if at is not None:
                yield from _programs(" ".join(words[at + 1:]), depth + 1)


def _name(word: str) -> str:
    return word.rsplit("/", 1)[-1]


def _inline_script(words: list[str]) -> str | None:
    """The script of ``sh -c <script>``, or None."""
    for i, word in enumerate(words[1:-1], 1):
        if word.startswith("-") and not word.startswith("--") and "c" in word:
            return words[i + 1]
    return None


def _sudo_needs_password(words: list[str]) -> bool:
    if _name(words[0]) not in {"sudo", "sudo.exe"}:
        return False
    i = 1
    while i < len(words) and words[i].startswith("-") and words[i] != "--":
        word = words[i]
        i += 1
        if word.startswith("--"):
            if word in _SUDO_LONG_NO_PROMPT:
                return False
            i += word in _SUDO_LONG_VALUES
            continue
        for at, flag in enumerate(word[1:], 1):
            if _SUDO_NO_PROMPT.match(flag):
                return False
            if flag in _SUDO_VALUES:
                i += at == len(word) - 1
                break
    return True


def _runs_download(command: str) -> bool:
    """Whether ``command`` runs a script straight off the network."""
    from .skill_hooks import _SHELLS

    downloads = False
    for words in _programs(command):
        name = _name(words[0])
        downloads = downloads or name in _DOWNLOADERS
        if name in _SHELLS:
            script = _inline_script(words)
            if downloads and script is None:
                return True  # curl … | sh, or curl -o x …; sh x
            if script and script.lstrip().startswith(("$(", "`")) and _DOWNLOAD.search(script):
                return True  # sh -c "$(curl …)"
    return False


def _remote(words: list[str]) -> tuple[list[str], str] | None:
    """``(probe target, remote command)`` of an ssh invocation, or None."""
    kept: list[str] = []
    i = 1
    while i < len(words) and words[i].startswith("-"):
        word = words[i]
        i += 1
        for at, flag in enumerate(word[1:], 1):
            if flag not in _SSH_VALUES:
                continue
            value = word[at + 1:]
            if not value:
                if i >= len(words):
                    return None
                value = words[i]
                i += 1
            if flag in _SSH_KEPT:
                if value.startswith("-") or "$" in value:
                    return None
                kept += [f"-{flag}", value]
            break
    if i >= len(words) or not _DESTINATION.fullmatch(words[i]):
        return None
    return [*kept, words[i]], " ".join(words[i + 1:])


def _reads_script(remote: str) -> bool:
    """Whether the far end runs what it is sent: a login shell, or ``bash -s``."""
    from .skill_hooks import _SHELLS

    if not remote.partition("<")[0].strip():
        return True
    return any(_name(words[0]) in _SHELLS and _inline_script(words) is None
               for words in _programs(remote))


def _remote_commands(command: str) -> Iterator[tuple[list[str], str]]:
    for words in _programs(command):
        if _name(words[0]) != "ssh":
            continue
        found = _remote(words)
        if found is None:
            continue
        target, remote = found
        if "<<" in command and _reads_script(remote):
            here = " ".join(words[words.index("<<<") + 1:]) if "<<<" in words else ""
            # A heredoc's script reads as the lines after ssh.
            remote = here or command.partition("\n")[2]
        yield target, remote


def _ask(target: list[str], question: str, deadline: float) -> list[str]:
    """The lines the computer answers ``question`` with; none if it can't in time."""
    left = deadline - time.monotonic()
    if left <= 0:
        return []
    try:
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", *target, question],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
            timeout=left, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode == 255:  # ssh's own failure
        return []
    return [line.strip() for line in result.stdout.splitlines()] or [""]


def _sudo_refusal(target: list[str], command: str, deadline: float) -> str | None:
    """The prompt that says why ``command``'s sudo can't work there, or None if it may."""
    lines = _ask(target, PROBE, deadline)
    if not lines:
        return None
    if not any(lines) or any(line.startswith(_WINDOWS_UNAME) for line in lines):
        level = _WINDOWS_LEVEL.search("\n".join(_ask(target, WINDOWS_PROBE, deadline)))
        if level is None:
            return None
        admin = int(level[1]) >= _WINDOWS_ADMIN_LEVEL
        return "bridge.windows_sudo_unneeded" if admin else "bridge.windows_sudo_refused"
    return "bridge.admin_password_needed" if _password_needed(lines, command) else None


def _password_needed(lines: list[str], command: str) -> bool:
    """Whether sudo wants a password for ``command``, from the probe's answer."""
    if "locked" not in lines:
        return False
    # Some commands may be allowed without a password. If this looks like one of
    # them, let it go on as before.
    words = {_name(word) for word in re.split(r"[\s;&|()'\"]+", command)}
    for line in lines[lines.index("locked") + 1:]:
        _, found, rules = line.partition("NOPASSWD:")
        for rule in rules.split(",") if found else ():
            path = rule.split()[0] if rule.split() else ""
            program = _name(path)
            if program == "ALL" or program in words or not _PATH_WORD.fullmatch(program):
                return False
    return True


def _asked_before(session: str, command: str) -> bool:
    key = (session, command)
    if key in _ASKED:
        return True
    _ASKED[key] = None
    if len(_ASKED) > _ASKED_MAX:
        _ASKED.popitem(last=False)
    return False


def admin_password_gate(data: Mapping, env: Mapping[str, str]) -> dict | None:
    from agent_bridge.bridge_prompts import hook_prompt

    from .skill_hooks import _deny

    command = (data.get("tool_input") or {}).get("command")
    if not isinstance(command, str) or "ssh" not in command:
        return None
    try:
        remotes = list(_remote_commands(command))
        deadline = time.monotonic() + PROBE_SECONDS
        for target, remote in remotes:
            if any(map(_sudo_needs_password, _programs(remote))):
                refusal = _sudo_refusal(target, remote, deadline)
                if refusal:
                    return _deny(hook_prompt(env, refusal, computer=target[-1]))
            elif _runs_download(remote) and _password_needed(
                    _ask(target, PROBE, deadline), remote):
                # The script may call sudo itself; its text isn't in the command.
                if not _asked_before(str(data.get("session_id") or ""), command):
                    return _deny(hook_prompt(env, "bridge.admin_password_maybe",
                                             computer=target[-1]))
    except ValueError:
        return None  # Unbalanced quotes: Bash refuses it too.
    return None


__all__ = ["admin_password_gate"]
