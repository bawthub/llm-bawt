"""Drive the bundled Claude Code CLI's sign-in under a PTY.

:class:`~.claude.ClaudeAdapter` uses this to sign in with a Claude subscription
through the official CLI (``claude auth login --claudeai``), which performs the
standard authorize-code + PKCE OAuth and writes the ``claudeAiOauth`` bundle to
``<config_dir>/.credentials.json``. Each login gets a throwaway config dir, so
it never touches an interactive login; the adapter stores the bundle encrypted.

Why a PTY: the CLI is an Ink/TTY app — it renders **nothing** to a plain pipe.
The flow is two-step and stateful: the authorize URL carries a per-session PKCE
challenge, so the SAME process must stay alive between :func:`start` (capture
the URL) and :func:`exchange` (inject the pasted code). Live sessions sit in a
module-level registry, and a timer closes any that is abandoned.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import pty
import re
import select
import shutil
import signal
import struct
import tempfile
import termios
import threading
import time
import uuid
from pathlib import Path

from agent_bridge.harness_telemetry import claude_telemetry_env

from .base import CliLoginStart, ConnectionRecord

logger = logging.getLogger(__name__)

# How long a login may sit idle before its process is closed.
_SESSION_TTL_S = 600.0
# Bounds for the two blocking phases (seconds).
_URL_WAIT_S = 30.0
_COMPLETE_WAIT_S = 45.0

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*(?:\x07|\x1b\\)|\x1b[=>()][A-Za-z0-9]?")
# TASK-2769: the CLI moved its authorize link from claude.com to claude.ai.
_URL_RE = re.compile(r"https://claude\.(?:ai|com)/\S*oauth/authorize\S*")
_SUCCESS_RE = re.compile(r"created successfully|login successful|logged in as", re.I)
# CLI-reported exchange failure (e.g. "Login failed: Request failed with status
# code 400" on a bad/expired/mismatched code). Surface it fast — don't sit out
# the full completion timeout.
_FAIL_RE = re.compile(r"login failed[^\r\n]*", re.I)


class ClaudeLoginError(RuntimeError):
    """Raised when the login CLI can't be located or driven."""


def _claude_binary() -> str:
    """Absolute path to the CLI bundled inside the installed Agent SDK."""
    try:
        import claude_agent_sdk  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        raise ClaudeLoginError(f"claude_agent_sdk not importable: {e}") from e
    path = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
    if not path.exists():
        raise ClaudeLoginError(f"bundled claude CLI not found at {path}")
    return str(path)


def _clean(raw: bytes) -> str:
    return _ANSI_RE.sub("", raw.decode(errors="replace"))


def _read_bundle(creds_path: Path) -> dict | None:
    try:
        data = json.loads(creds_path.read_text())
    except Exception:  # noqa: BLE001
        return None
    bundle = data.get("claudeAiOauth")
    if isinstance(bundle, dict) and bundle.get("accessToken"):
        return bundle
    return None


class LoginSession:
    """A live sign-in process awaiting the pasted code."""

    def __init__(self, session_id: str, provider_id: str, pid: int, fd: int, config_dir: Path):
        self.session_id = session_id
        # TASK-3033: the account that started the login; only it may finish it.
        self.provider_id = provider_id
        self.pid = pid
        self.fd = fd
        self.config_dir = config_dir
        self.buf = bytearray()
        # Completed OAuth exchanges can retry persistence without reusing the code.
        self.record: ConnectionRecord | None = None
        self.timer: threading.Timer | None = None

    def pump(self, timeout: float = 0.3) -> None:
        try:
            r, _, _ = select.select([self.fd], [], [], timeout)
        except OSError:
            return
        if not r:
            return
        try:
            data = os.read(self.fd, 65536)
        except OSError:
            return
        if data:
            self.buf += data

    def text(self) -> str:
        return _clean(bytes(self.buf))

    def close(self) -> None:
        """End the process and delete its throwaway config dir."""
        try:
            os.kill(self.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            os.waitpid(self.pid, 0)
        except OSError:
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass
        shutil.rmtree(self.config_dir, ignore_errors=True)


_SESSIONS: dict[str, LoginSession] = {}
_LOCK = threading.Lock()


def _keep(session: LoginSession) -> None:
    """Register the session, closing it once it has been idle for the TTL."""
    timer = threading.Timer(_SESSION_TTL_S, drop, args=(session,))
    timer.daemon = True
    with _LOCK:
        if session.timer is not None:
            session.timer.cancel()
        session.timer = timer
        _SESSIONS[session.session_id] = session
    timer.start()


def get(session_id: str, provider_id: str) -> LoginSession | None:
    """The live login, if this account started it."""
    with _LOCK:
        session = _SESSIONS.get(session_id)
    # Finishing a login through another account's route would overwrite that account.
    return session if session is not None and session.provider_id == provider_id else None


def drop(session: LoginSession) -> None:
    """Forget a login and close it; does nothing if it is already gone."""
    with _LOCK:
        live = _SESSIONS.pop(session.session_id, None)
        if session.timer is not None:
            session.timer.cancel()
    if live is not None:
        live.close()


def start(provider_id: str) -> CliLoginStart:
    """Launch the sign-in CLI and return the URL the user must open."""
    binary = _claude_binary()
    config_dir = Path(tempfile.mkdtemp(prefix="claude-login-"))

    pid, fd = pty.fork()
    if pid == 0:  # child
        try:
            os.environ["CLAUDE_CONFIG_DIR"] = str(config_dir)
            os.environ.setdefault("HOME", str(config_dir.parent))
            # Force the interactive login flow — ignore any inherited creds.
            for var in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
                os.environ.pop(var, None)
            # TASK-2683: the sign-in CLI is a harness run too.
            os.environ.update(claude_telemetry_env())
            os.execv(binary, [binary, "auth", "login", "--claudeai"])
        except Exception:  # noqa: BLE001
            os._exit(127)

    # parent — widen the pty so the authorize URL doesn't line-wrap.
    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 60, 1000, 0, 0))
    except OSError:
        pass

    session = LoginSession(uuid.uuid4().hex, provider_id, pid, fd, config_dir)
    deadline = time.monotonic() + _URL_WAIT_S
    while time.monotonic() < deadline:
        session.pump(0.3)
        m = _URL_RE.search(session.text())
        if m:
            _keep(session)
            return CliLoginStart(
                session_id=session.session_id,
                verification_uri=m.group(0).rstrip(").,\"'"),
                instructions="Open the URL, log in and approve, then paste the code shown back here.",
            )
    session.close()
    raise ClaudeLoginError("timed out waiting for the Claude authorize URL")


def exchange(session: LoginSession, code: str) -> dict | None:
    """Submit the pasted code; returns the bundle the CLI wrote.

    ``None`` means the CLI reported success without writing one. Raises
    :class:`ClaudeLoginError` when the login failed. The session stays open.
    """
    _keep(session)  # restart the idle timer so it can't fire mid-exchange
    creds_path = session.config_dir / ".credentials.json"
    try:
        os.write(session.fd, (code.strip() + "\r").encode())
    except OSError as e:
        raise ClaudeLoginError(f"failed to submit code: {e}") from e

    deadline = time.monotonic() + _COMPLETE_WAIT_S
    bundle: dict | None = None
    ok = False
    while not ok and time.monotonic() < deadline:
        session.pump(0.3)
        txt = session.text()
        if _SUCCESS_RE.search(txt):
            ok = True
        elif fail := _FAIL_RE.search(txt):
            raise ClaudeLoginError(fail.group(0).strip())
        else:
            bundle = _read_bundle(creds_path)
            ok = bundle is not None

    # Let the CLI flush the credentials file / final output.
    session.pump(0.5)
    bundle = bundle or _read_bundle(creds_path)
    if not ok and bundle is None:
        # Log the CLI's screen tail for diagnosis — the paste prompt may not
        # have rendered at all (e.g. CLI too old for the headless code flow).
        logger.warning(
            "cli login for %s timed out with no result; output tail: %r",
            session.provider_id,
            session.text()[-300:],
        )
        raise ClaudeLoginError(
            "login did not complete — no credentials written (bad code or timeout)"
        )
    return bundle
