"""Private-session harness homes (TASK-3002).

A private session's agent turns run with the harness's config home
(``CLAUDE_CONFIG_DIR`` / ``CODEX_HOME``) pointed at a per-session temporary
directory, so the SDK transcript, rollout and history files it writes never
land in the bot's normal home. The directory links in only what the harness
needs to start (credentials, settings, skills); everything the harness writes
stays inside it and is deleted when the session ends.

A session ends when the app says so (``END_ACTION`` command, sent when the
user leaves or deletes it), when the same bot gets a turn in another session,
when it sits idle past ``IDLE_SECONDS`` (``sweep_forever`` checks without
waiting for a turn), or when the bridge starts (``reset_all``).

The command stream entry that carried a private prompt is deleted as soon as
the bridge has read it (``forget_command``), so the plaintext doesn't sit in
the persisted stream. The app sends the private session id in the command field
``FIELD``; the bridge never decides privacy itself.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Callable, Iterable

from .bot_workspace.users import SENT

logger = logging.getLogger(__name__)

#: Command field carrying the private session id (absent on ordinary turns).
FIELD = "private_session"

#: Command the app publishes when a private session ends (no content).
END_ACTION = "private.end"

IDLE_SECONDS = 6 * 60 * 60
SWEEP_SECONDS = 60

#: Named without ``tempfile.gettempdir()``, which writes a probe file: the
#: import check before a bridge restart runs where nothing is writable.
ROOT = Path(os.getenv("LLM_BAWT_PRIVATE_HOME_ROOT")
            or os.path.join(os.getenv("TMPDIR") or "/tmp", "llm-bawt-private"))

#: What each harness home links in from the normal home: start-up state only,
#: never transcripts, rollouts or history.
CLAUDE_LINKS = (".credentials.json", "settings.json", "CLAUDE.md", "skills", "hooks", "agents",
                "commands", "plugins", "output-styles")
CODEX_LINKS = ("auth.json", "config.toml", "AGENTS.md", "skills", "plugins", "prompts")

_lock = threading.Lock()

#: Ended sessions (home dir -> ended at). A send admitted before the end must
#: not recreate the home, and a turn still running when it ended has its
#: leftovers removed by the sweep.
_ended: dict[Path, float] = {}


class PrivateSessionEnded(RuntimeError):
    """The private session ended; its turn must not run."""


def session_digest(bot: str, session_id: str) -> str:
    """The name a private session's files go by, which doesn't tell which session it is."""
    return hashlib.sha256(f"{bot or '_'}\0{session_id}".encode()).hexdigest()[:32]


def _dir_for(kind: str, bot: str, session_id: str) -> Path:
    return ROOT / kind / bot / session_digest(bot, session_id)


def live_digests() -> list[str]:
    """The private sessions that haven't ended. The bots' workspace deletes the rest (TASK-4939)."""
    return sorted({path.name for path in ROOT.glob("*/*/*")})


def _sent(kind: str, digest: str) -> Path:
    return SENT / f"private-{kind}-{digest}"


def _remove(path: Path) -> None:
    """Delete one private home, and what was attached to its turns in the workspace."""
    shutil.rmtree(path, ignore_errors=True)
    shutil.rmtree(_sent(path.parent.parent.name, path.name), ignore_errors=True)


def _sweep_idle(kind: str, now: float) -> None:
    for path, ended_at in list(_ended.items()):
        _remove(path)
        if now - ended_at > IDLE_SECONDS:
            _ended.pop(path, None)
    kind_dir = ROOT / kind
    if kind_dir.is_dir():
        for other in kind_dir.iterdir():
            for entry in (other.iterdir() if other.is_dir() else ()):
                try:
                    if now - entry.stat().st_mtime > IDLE_SECONDS:
                        _remove(entry)
                except OSError:
                    pass


def _sweep(kind: str, bot: str, keep: Path | None, now: float) -> None:
    bot_dir = ROOT / kind / bot
    if bot_dir.is_dir():
        for entry in bot_dir.iterdir():
            if entry != keep:
                # The bot has moved to another session: its other private homes end.
                _remove(entry)
    _sweep_idle(kind, now)


def _link(home: Path, source_home: Path, names: Iterable[str]) -> None:
    for name in names:
        source, target = source_home / name, home / name
        if source.exists() and not target.exists() and not target.is_symlink():
            target.symlink_to(source)


def enter(kind: str, bot: str, session_id: str | None, *, source_home: Path,
          links: Iterable[str], copies: Iterable[tuple[Path, str]] = ()) -> Path | None:
    """The private home for this turn, or None for an ordinary turn.

    Every turn for ``bot`` (private or not) ends the bot's other private homes.
    ``copies`` are (source file, name) pairs copied in, for state the harness
    rewrites in place.
    """
    bot = bot or "_"
    with _lock:
        now = time.time()
        home = _dir_for(kind, bot, session_id) if session_id else None
        if home is not None and home in _ended:
            raise PrivateSessionEnded("private session already ended")
        _sweep(kind, bot, home, now)
        if home is None:
            return None
        home.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(home, 0o700)
        _link(home, source_home, links)
        for source, name in copies:
            target = home / name
            if source.is_file() and not target.exists():
                shutil.copyfile(source, target)
        os.utime(home, (now, now))
        return home


def session_home(kind: str, bot: str, session_id: str | None) -> Path | None:
    """The private session's home for files written before its turn starts, or
    None for an ordinary turn. A home remade here after its session ended is
    removed by the sweep."""
    if not session_id:
        return None
    home = _dir_for(kind, bot or "_", session_id)
    with _lock:
        home.mkdir(parents=True, exist_ok=True, mode=0o700)
    return home


def files_root(kind: str, bot: str, session_id: str | None) -> Path | None:
    """Where a private turn's attachments are saved, or None for an ordinary
    turn. Inside the session's home, so they go when it does."""
    home = session_home(kind, bot, session_id)
    return home / "attachments" if home else None


def sent_root(kind: str, bot: str, session_id: str | None) -> Path:
    """Where the attachments of a turn in the bots' workspace are saved."""
    if not session_id:
        return SENT
    root = _sent(kind, session_digest(bot, session_id))
    with suppress(OSError):  # a file that can't be saved is reported as one
        root.mkdir(mode=0o711, exist_ok=True)  # the turn is told its folder's name; nobody can list them
    return root


def claude_transcripts(session_id: str) -> list[Path]:
    """The transcripts of a Claude SDK session that ran in a private home."""
    return list(ROOT.glob(f"claude/*/*/projects/*/{session_id}.jsonl"))


def end(kind: str, bot: str, session_id: str) -> None:
    """The app ended this private session: delete its home now."""
    if session_id:
        with _lock:
            home = _dir_for(kind, bot or "_", session_id)
            _ended[home] = time.time()
            _remove(home)


async def end_from_command(kind: str, fields: dict) -> bool:
    """Handle an ``END_ACTION`` command; False when it is some other action."""
    if fields.get("action") != END_ACTION:
        return False
    await asyncio.to_thread(end, kind, (fields.get("bot") or "").strip(), (fields.get(FIELD) or "").strip())
    return True


async def forget_command(redis, stream: str, fields: dict, msg_id: str) -> None:
    """Delete a private command's stream entry once read (no-op otherwise).

    Its pending-list entry (id only) still gets the normal ACK; a missing
    source takes the ack owner's direct-XACK path.
    """
    from .private_seal import FIELD as SEALED

    # TASK-3368: sealed attachments, and any command carrying file bytes, are
    # not retained in the stream once read either.
    if fields.get(FIELD) or fields.get(SEALED) or '"save_only"' in str(fields.get("attachments") or ""):
        try:
            await redis.xdel(stream, msg_id)
        except Exception:  # noqa: BLE001 - content is sealed; the turn still runs
            logger.warning("private command %s not deleted from %s", msg_id, stream, exc_info=True)


def _sweep_idle_now(kind: str) -> None:
    with _lock:
        _sweep_idle(kind, time.time())


async def sweep_forever(kind: str, interval: float = SWEEP_SECONDS, *, also: Callable[[], None]) -> None:
    """Idle private homes end on time, even if no further turn arrives. ``also`` runs each time too."""
    while True:
        await asyncio.sleep(interval)
        await asyncio.to_thread(_sweep_idle_now, kind)
        await asyncio.to_thread(also)


def reset_all(kind: str) -> None:
    """Bridge start: no private session survives a restart."""
    with _lock:
        shutil.rmtree(ROOT / kind, ignore_errors=True)
        for sent in SENT.glob(f"private-{kind}-*"):
            shutil.rmtree(sent, ignore_errors=True)
        for path in [p for p in _ended if (ROOT / kind) in p.parents]:
            _ended.pop(path, None)


def claude_env(bot: str, session_id: str | None) -> dict[str, str]:
    """Env overrides for a Claude SDK turn (empty for an ordinary turn)."""
    base = Path(os.getenv("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    home = enter("claude", bot, session_id, source_home=base, links=CLAUDE_LINKS,
                 copies=((Path.home() / ".claude.json", ".claude.json"),))
    return {"CLAUDE_CONFIG_DIR": str(home)} if home else {}


def codex_env(bot: str, session_id: str | None) -> dict[str, str]:
    """Env overrides for a Codex turn (empty for an ordinary turn)."""
    base = Path(os.getenv("CODEX_HOME") or Path.home() / ".codex")
    home = enter("codex", bot, session_id, source_home=base, links=CODEX_LINKS)
    return {"CODEX_HOME": str(home)} if home else {}
