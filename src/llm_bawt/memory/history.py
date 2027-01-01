from ..utils.bot_identity import require_bot_id
import os
import hashlib
import json
import time
import logging
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Callable, Any

from ..clients.base import LLMClient
from ..models.message import Message
from ..prompts.text import system_message
from ..utils.config import Config
from .context_selection import ContextLimits, ContextPayload, SeedWindow, select_context, summary_read_limit
from ..utils.error_text import StoreUnavailable, note_fallback
from ..runtime_settings import configured_default
from ..setting_definitions import HISTORY_SCOPES
from ..user_time_zone import spoken_time, user_time_zone

if TYPE_CHECKING:
    from agent_bridge.maintenance import SeedSize

    from .session_compaction import CompactionWindow
    from .postgresql import PostgreSQLShortTermManager as ShortTermMemoryManager

logger = logging.getLogger(__name__)


def owner_file_key(bot_id: str, user_id: str) -> str:
    """Fixed-length, injective file key for one (bot, user) history owner.

    TASK-1774: the JSON array encoding of the tuple is unambiguous for any
    strings, so distinct owners have distinct SHA-256 preimages. The hex
    name is always 64 chars (under NAME_MAX) and no input byte reaches the
    path. The encoding is pinned; changing it orphans every per-user file.
    """
    preimage = json.dumps([bot_id, user_id], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(preimage.encode("ascii")).hexdigest()


def scope_flags(scope: str | None) -> tuple[bool, bool]:
    """Decode a ``history_scope`` enum into two independent booleans (TASK-518).

    Returns ``(include_history, include_summaries)``. The scope is a set of bits
    expressed as a string; membership is substring-tested so the four canonical
    values map cleanly:

        "inline+summaries" -> (True,  True)   recent messages + rolling summaries
        "inline"           -> (True,  False)  recent messages only
        "summaries"        -> (False, True)   dense summary-only (no raw messages)
        "none"             -> (False, False)  carry nothing (cold turn)

    An empty/unknown scope falls back to the registry default (both on).
    """
    s = scope or "inline+summaries"
    return ("inline" in s, "summaries" in s)


def effective_history_scope(config_resolver, override: str | None = None) -> str:
    """The scope a /new summary and seed use: an explicit override, else the bot's.

    ``override`` is the scope this operation already resolved, so its summary, seed
    and receipt agree; it never writes the bot's setting. Resolver errors
    propagate so each caller keeps its established fail-closed behavior.
    """
    if override is not None:
        if override not in HISTORY_SCOPES:
            raise ValueError(f"unsupported history scope override: {override!r}")
        return override
    return str(config_resolver.resolve_scalar("history_scope").value or "inline+summaries")


# Cold-start memory priming fires at len(messages) <= 3 once the new prompt is
# appended, so a history of 4+ rows can never trigger it. Bounded reads
# return at least this many full-read rows when they exist.
COLD_START_ROWS = 4


class HistoryManager:
    messages: list[Message] = []
    client: LLMClient
    config: Config
    _db_backend: "ShortTermMemoryManager | None"
    bot_id: str

    def __init__(
        self,
        client: LLMClient,
        config: Config,
        db_backend: "ShortTermMemoryManager | None" = None,
        bot_id: str = "",
        settings_getter: Callable[[str], Any] | None = None,
        user_id: str | None = None,
    ):
        self.client = client
        self.config = config
        self.bot_id = require_bot_id(bot_id, "HistoryManager")
        # TASK-1774: a bot's message partition holds every user's history;
        # DB reads are limited to this user's sessions (see load_history).
        self.user_id = user_id
        self.messages = []
        self._db_backend = db_backend
        self._settings_getter = settings_getter
        self._file_owner = [bot_id, user_id] if user_id else None
        # Set when the on-disk file belongs to someone else; blocks writes.
        self._file_owner_mismatch = False
        # TASK-3189: the compaction window of the last chat turn, read when it ends.
        self.compaction: CompactionWindow | None = None
        # TASK-2999: what bounded the last assembly, for the seed preview.
        self.last_assembly: dict | None = None
        self._summary_source_cache: dict[str, list] = {}
        # The last read's summary limit and how to repeat it; None when it had none.
        self._more_summaries: tuple[int, Callable[..., list]] | None = None
        # The explicitly opened thread the pool came from, and its fork point.
        self._loaded_thread: tuple[str | None, dict | None] = (None, None)

        # Use per-bot history files for local mode
        if config.HISTORY_FILE:
            # Get the base path and insert bot_id
            base_path = config.HISTORY_FILE
            dir_name = os.path.dirname(base_path)
            file_name = os.path.basename(base_path)
            name, ext = os.path.splitext(file_name)
            # Userless (legacy CLI) file: history.json -> history_spark.json.
            # TASK-1774: with a user, one file per (bot, user) in a sibling
            # directory named after the base, keyed by owner_file_key. Names
            # there can never equal a legacy name, and the file records its
            # owner so a mismatch fails closed on load, save and clear.
            if user_id:
                self.history_file = os.path.join(
                    dir_name, f"{file_name}.by-owner", f"{owner_file_key(bot_id, user_id)}.json",
                )
            else:
                self.history_file = os.path.join(dir_name, f"{name}_{bot_id}{ext}")
        else:
            self.history_file = None
            
        if db_backend:
            logger.debug(f"HistoryManager using PostgreSQL short-term backend for bot: {bot_id}")
        else:
            logger.debug(f"HistoryManager using text file backend for bot: {bot_id} ({self.history_file})")

    def _setting(self, key: str) -> Any:
        """Resolve setting through optional runtime resolver."""
        if self._settings_getter is None:
            return configured_default(self.config, key)[0]
        try:
            value = self._settings_getter(key)
        except Exception as exc:
            note_fallback(f"setting {key}", exc)
            return configured_default(self.config, key)[0]
        note_fallback(f"setting {key}", None)
        return value

    def _summary_limit(self) -> int:
        """How many of the newest summaries a thread's prompt can use."""
        return summary_read_limit(int(self._setting("summary_count")), int(self._setting("history_tokens")))

    def _read_messages(
        self, *, since_minutes: int | None, session_id: str | None,
        window: tuple[int, int] | None, fork_from: dict | None, summary_limit: int | None = None,
    ) -> list:
        """The rows :meth:`load_history` asks the database for; raises on failure.

        ``summary_limit`` replaces the usual one. ``_more_summaries`` is left
        set when the read was limited, to repeat it with a larger one.
        """
        self._more_summaries = None

        def limited(limit: int) -> int:
            self._more_summaries = (limit, partial(
                self._read_messages, since_minutes=since_minutes, session_id=session_id,
                window=window, fork_from=fork_from))
            return limit

        backend = self._db_backend
        # TASK-284 (reverted design): session threads are PROVENANCE METADATA
        # ONLY — a queryable session_id for restoring a conversation, never a
        # context boundary. Context is built from the CONTINUOUS message
        # history (all unsummarized raw + rolling summaries, budget-bounded
        # downstream) — that is the DEFAULT and the primary mode.
        #
        # TASK-251: ``session_id`` is the ONE sanctioned exception — an
        # EXPLICITLY selected thread (user picked a conversation in the UI).
        # The pool becomes that thread's raw bubbles + the bot's rolling
        # summaries; the downstream assembler (build_context_payload) budgets
        # it identically. Never set implicitly — a request without session_id
        # must never take this branch.
        if session_id:
            # TASK-259: a forked thread's pool is the parent through the fork
            # point plus the fork's own turns, or the fork's own thread when
            # its parent can't be composed.
            if fork_from:
                forked = backend.load_fork_scoped(
                    session_id=session_id,
                    parent_session_id=str(fork_from.get("session_id") or ""),
                    at_message_id=str(fork_from.get("at_message_id") or ""),
                    user_id=self.user_id,
                )
                if forked is not None:
                    return forked
            return backend.load_session_scoped(
                since_minutes=since_minutes, session_id=session_id,
                user_id=self.user_id,
                summary_limit=limited(self._summary_limit() if summary_limit is None else summary_limit),
            )
        if window and window[0] > 0 and since_minutes is None:
            try:
                return backend.get_context_window(
                    token_budget=int(window[0]),
                    summary_limit=limited(max(0, int(window[1])) if summary_limit is None else summary_limit),
                    user_id=self.user_id,
                )
            except Exception as e:  # noqa: BLE001 - optimization only
                self._more_summaries = None
                logger.warning(
                    "Bounded history read failed for bot=%s user=%s; "
                    "using the full read: %s", self.bot_id, self.user_id, e,
                )
        return backend.get_messages(since_minutes=since_minutes, user_id=self.user_id)

    def load_history(
        self, since_minutes: int | None = None, session_id: str | None = None,
        *, fork_from: dict | None = None,
        window: tuple[int, int] | None = None,
    ):
        """Load the history pool.

        ``window`` (TASK-2395) is ``(token_budget, summary_limit)`` for a caller
        that only assembles a seed-style context of that budget: the continuous
        DB read then returns just the newest slice the assembler can use. It
        never applies to thread/fork scoped reads or ``since_minutes`` reads.

        Raises :class:`StoreUnavailable` when the database read fails.
        """
        self.messages = []
        self._summary_source_cache.clear()
        self._loaded_thread = (session_id, fork_from if session_id else None)

        # TASK-1774: without a user there is no safe slice of the bot's shared
        # partition. Refuse visibly rather than serve every user's history.
        if self._db_backend and not self.user_id:
            self._warn_userless_history_load()
            return

        if self._db_backend:
            # A failed read ends the turn, like a failed write does: a bot
            # answering without its conversation looks like it forgot it.
            try:
                self.messages = self._read_messages(
                    since_minutes=since_minutes, session_id=session_id,
                    window=window, fork_from=fork_from,
                )
            except Exception as e:
                raise StoreUnavailable(
                    "Couldn't load the conversation history. Try again in a moment."
                ) from e
            logger.debug("Loaded %d messages (thread=%s)", len(self.messages), session_id)
            return

        # File-based fallback
        if not self.history_file or not os.path.exists(self.history_file):
            print("No history file found. Skipping history load.")
            logger.debug("No history file found. Skipping history load.")
            return
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            message_dicts = self._owned_message_dicts(data)
            if message_dicts is None:
                return
            self.messages = [Message.from_dict(msg) for msg in message_dicts]
            logger.debug(f"Loaded {len(self.messages)} messages from history file.")
        except UnicodeDecodeError as e:
            self.client.console.print(f"[bold red]Error loading history:[/bold red] Unable to decode file. Ensure it is saved in UTF-8 format. ({e})")
        except json.JSONDecodeError as e:
            self.client.console.print(f"[bold red]Error loading history:[/bold red] Invalid JSON format in {self.history_file}. ({e})")
        except Exception as e:
            self.client.console.print(f"[bold red]Error loading history:[/bold red] {e}")
        if since_minutes is not None and self.messages:
            # Note: since_minutes param is actually in seconds (legacy naming)
            logger.debug(f"Loading history from {since_minutes} seconds ago ({len(self.messages)} messages)")
            cutoff = time.time() - since_minutes
            self.messages = [msg for msg in self.messages if msg.timestamp >= cutoff]

    def _owned_message_dicts(self, data: Any) -> list | None:
        """Messages from a history file, or None if it isn't this owner's."""
        if self._file_owner is None:
            return data if isinstance(data, list) else []
        if isinstance(data, dict) and data.get("owner") == self._file_owner:
            messages = data.get("messages")
            return messages if isinstance(messages, list) else []
        self._file_owner_mismatch = True
        self.messages = []
        logger.warning(
            "History file %s does not belong to bot=%s user=%s; refusing to "
            "load, save or clear it (TASK-1774)",
            self.history_file, self.bot_id, self.user_id,
        )
        return None

    def _file_owned_or_absent(self) -> bool:
        if self._file_owner_mismatch:
            return False
        if self._file_owner is None or not os.path.exists(self.history_file):
            return True
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = None
        return self._owned_message_dicts(data) is not None

    def _warn_userless_history_load(self) -> None:
        logger.warning(
            "History load refused for bot=%s: no user_id, so the "
            "bot's shared history cannot be scoped (TASK-1774); context has "
            "no history",
            self.bot_id,
        )

    def save_history(self):
        """Persist message history to the history file."""
        # PostgreSQL backend saves on add_message, so nothing to do here
        if self._db_backend:
            return
            
        if not self.history_file:
            return
        if not self._file_owned_or_absent():
            return
        try:
            message_dicts = [
                {**msg.to_dict(), "content_parts": msg.content_parts} if msg.content_parts
                else msg.to_dict()
                for msg in self.messages
            ]
            payload: Any = message_dicts
            if self._file_owner is not None:
                payload = {"owner": self._file_owner, "messages": message_dicts}
            os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.client.console.print(f"[bold red]Error saving history:[/bold red] {e}")

    def _summary_source(self, summary_id: str) -> list:
        """A summary's source messages, oldest first; empty when unreadable (TASK-2999).

        Read through the backend's ownership-checked ``get_messages_for_summary``
        and cached per summary until the next load. System rows are left out (seeds drop them and
        inline tool evidence isn't part of the conversation text).
        """
        cache = self._summary_source_cache
        if summary_id not in cache:
            try:
                rows = self._db_backend.get_messages_for_summary(summary_id) or []
            except Exception as e:  # noqa: BLE001 - keep the summary instead
                logger.warning("Summary %s source read failed: %s", summary_id, e)
                return []
            asked = self._first_hello_requests(rows)
            cache[summary_id] = sorted(
                (m for m in rows if m.role in ("user", "assistant") and (m.content or "").strip()
                 and m.db_id not in asked),
                key=lambda m: (m.timestamp or 0),
            )
        return cache[summary_id]

    def _first_hello_requests(self, messages: list) -> set[str]:
        """Ids of the messages that only asked the bot for its first hello (TASK-5043).

        Carried into a later turn, one reads as the person asking for the hello
        again, and a small model gives it instead of its answer.

        A message that was combined with other waiting ones is never named: it
        holds their words too. Its text shows that; the delivery's batch marks
        change when a restart retries it.
        """
        from ..delivery.batch import MEMBER_LINE

        reader = getattr(self._db_backend, "first_hello_requests", None)
        if not callable(reader):
            return set()
        try:
            return reader([m.db_id for m in messages if m.role == "user" and m.db_id
                           and not MEMBER_LINE.search(m.content or "")])
        except Exception as e:  # noqa: BLE001 - the conversation matters more
            logger.warning("First hello requests could not be read for bot=%s: %s", self.bot_id, e)
            return set()

    def _load_older_summaries(self) -> bool:
        """Add summaries older than a limited read returned; False when there are none."""
        limit, read = self._more_summaries or (0, None)
        loaded = {m.db_id for m in self.messages if m.role == "summary"}
        if read is None or limit <= 0 or len(loaded) < limit:
            return False
        try:
            rows = read(summary_limit=limit * 4)
        except Exception as e:  # noqa: BLE001 - what is loaded still makes a context
            logger.warning("Older summaries could not be read for bot=%s: %s", self.bot_id, e)
            return False
        older = [m for m in rows if m.role == "summary" and m.db_id not in loaded]
        self.messages[:0] = older
        return bool(older)

    def _dreams(self) -> list:
        """This bot's dreams with this user that belong to the loaded pool (TASK-4061).

        An opened thread carries its own dreams, and for other threads what it
        carries of their talk: the dreams of a summary it loaded.

        Read at each assembly, so a dream finished between turns is there on
        the next one. A failed read leaves them out of this turn.
        """
        reader = getattr(self._db_backend, "get_dreams", None)
        if not callable(reader) or not self.user_id:
            return []
        session_id, fork_from = self._loaded_thread
        parent = str((fork_from or {}).get("session_id") or "") or None
        try:
            dreams = reader(user_id=self.user_id,
                            session_ids=[s for s in (session_id, parent) if s] or None)
        except Exception as e:  # noqa: BLE001 - the conversation matters more
            logger.warning("Dreams could not be read for bot=%s: %s", self.bot_id, e)
            return []
        if not dreams:
            return []
        # A fixed time, not "an hour ago": that would change the cached prompt every turn.
        zone = user_time_zone(self.config, self.user_id) or "UTC"
        dreams = [replace(d, when=spoken_time(datetime.fromtimestamp(d.at, UTC), zone)) for d in dreams]
        if session_id is None:
            return dreams
        loaded = {m.db_id for m in self.messages if m.role == "summary"}
        dreams = [d if d.summary_id in loaded else replace(d, summary_id=None) for d in dreams
                  if d.summary_id in loaded or d.session_id in (session_id, parent)]
        # A fork carries its parent only through the fork point.
        forked_at = max((m.timestamp or 0 for m in self.messages if m.session_id == parent), default=0)
        return [d for d in dreams if d.session_id != parent or d.at < forked_at]

    def build_context_payload(
        self,
        *,
        include_history: bool = True,
        include_summaries: bool = True,
        delivery: str = "inline",
        max_tokens: int = 0,
        compaction: "CompactionWindow | None" = None,
        seed_size: "SeedSize | None" = None,
        seed_anchor: float | None = None,
        include_dreams: bool = True,
    ) -> ContextPayload:
        """The ONE context-assembly handler for chat turns and agent seeds (TASK-493).

        Reads the settings, the current session and the seed size; the choice
        of rows is ``context_selection.select_context``.

        Args:
            include_history: carry raw recent messages. The in-flight message of
                an inline turn is carried either way (TASK-650).
            include_summaries: carry rolling summaries. Independent of
                ``include_history``; both decode from ``history_scope``.
            delivery: "inline" (a chat turn) or "seed" (an agent cold start).
            max_tokens: physical prompt budget (Tier-2 ``resolve_context_budget``);
                0 = no budget.
            compaction: this chat turn's turn-end compaction window, if on.
            seed_size: an explicit ``/new`` size (TASK-3395), counted back from
                ``seed_anchor``. Without it an inline turn uses the size its
                session was started with.
            include_dreams: False leaves the bot's dreams out.
        """
        inline = delivery != "seed"
        session_id, seed = self._session_seed() if inline else (None, None)
        if seed_size is not None:
            seed = (seed_size, float(seed_anchor or time.time()))
        if inline:
            self.compaction = compaction
        limits = ContextLimits(
            history_tokens=int(self._setting("history_tokens")),
            max_age_hours=int(self._setting("history_max_age_hours")),
            summary_count=int(self._setting("summary_count")),
            compact_summaries=bool(self._setting("compact_context")),
        )
        asked = self._first_hello_requests(self.messages)
        if inline and asked:
            # The turn that says the hello still needs its request.
            asked.discard(next((m.db_id for m in reversed(self.messages) if m.role in ("user", "assistant")), None))
        while True:
            payload = select_context(
                [m for m in self.messages if m.db_id not in asked] if asked else self.messages,
                limits=limits,
                default_system=lambda: system_message(self.config),
                max_tokens=max_tokens,
                inline=inline,
                include_history=include_history,
                include_summaries=include_summaries,
                session_id=session_id,
                compaction=compaction,
                seed=None if seed is None else SeedWindow(
                    *seed, ceiling=self._seed_ceiling(max_tokens, compaction),
                ),
                read_source=(
                    self._summary_source
                    if callable(getattr(self._db_backend, "get_messages_for_summary", None)) else None
                ),
                dreams=self._dreams() if include_dreams else [],
                bot_id=self.bot_id,
            )
            # Opening summaries into messages can use up a limited read. Read
            # further back until summary_count remain or there are no more.
            left = (payload.assembly or {}).get("summaries_available")
            if left is None or left >= max(1, limits.summary_count) or not self._load_older_summaries():
                break
        self.last_assembly = payload.assembly
        return payload

    def _session_seed(self) -> tuple[str | None, "tuple[SeedSize, float] | None"]:
        """``(current session id, (seed size, anchor) or None)`` for a chat turn.

        The current session (TASK-3394) is the one an explicitly pinned
        in-flight row names, else the bot's active session, which /new and
        the idle gap rotate. The seed size (TASK-3395) is the one its
        continuity record holds, counted back from when that was captured.
        """
        from agent_bridge.maintenance import SeedSize

        session_id, session = self._current_session()
        metadata = (session or {}).get("session_metadata")
        continuity = metadata.get("continuity") if isinstance(metadata, dict) else None
        if isinstance(continuity, dict):
            settings = continuity.get("settings")
            size = SeedSize.from_dict(settings.get("seed_size") if isinstance(settings, dict) else None)
            anchor = continuity.get("captured_at")
            if size is not None and isinstance(anchor, (int, float)):
                return session_id, (size, float(anchor))
        return session_id, None

    def _current_session(self) -> tuple[str | None, dict | None]:
        """The current session's id and row; ``(None, None)`` when unknown."""
        last = self.messages[-1] if self.messages else None
        pinned = getattr(last, "session_id", None)
        backend = self._db_backend
        try:
            getter = getattr(backend, "get_active_session", None) if backend else None
            active = getter() if callable(getter) else None
            if pinned:
                # Usually the pinned row is the active session; read it by id otherwise.
                if isinstance(active, dict) and str(active.get("id") or "") == str(pinned):
                    return str(pinned), active
                getter = getattr(backend, "get_session", None) if backend else None
                row = getter(str(pinned)) if callable(getter) else None
                return str(pinned), row if isinstance(row, dict) else None
        except Exception as e:  # noqa: BLE001 - unknown session keeps the seed window
            logger.warning("Session read failed for bot=%s: %s", self.bot_id, e)
            return (str(pinned) if pinned else None), None
        session_id = active.get("id") if isinstance(active, dict) else None
        return (str(session_id), active) if session_id else (None, None)

    def _seed_ceiling(self, max_tokens: int, compaction: "CompactionWindow | None") -> int | None:
        """The compaction target a /new size may not seed past, if there is one."""
        if compaction is None:
            from .session_compaction import compaction_window

            try:
                compaction = compaction_window(int(max_tokens or 0), self._setting)
            except Exception:  # noqa: BLE001 - no window: the headroom bounds it
                return None
        return compaction.target if compaction else None

    def add_message(self, role, content, message_id=None, attachments=None,
                    reasoning=None, session_id=None, author=None):
        """Append a message to history and save.

        If ``message_id`` is provided, it is used as the persistent ID so
        the frontend's user-message UUID matches the server-side history
        row — enabling tool-call events keyed by trigger_message_id to
        join cleanly with chat history without a separate id-mapping step.

        ``attachments`` (TASK-225): optional tiny JSONB payload written
        to the ``{bot}_messages.attachments`` column — a list of
        ``{"asset_id": "ma_...", "kind": "image"}`` refs.  Only
        meaningful on user-role rows in practice; the file-fallback path
        ignores it (the on-disk format has no concept of attachments).
        """
        provided_id = str(message_id).strip() if message_id else None
        message = Message(role, content, db_id=provided_id or str(uuid.uuid4()))
        if session_id:
            # TASK-3394: a pinned write names its session for the assembler.
            message.session_id = session_id
        self.messages.append(message)

        # Save to PostgreSQL if available, otherwise file
        if self._db_backend:
            # EPIC TASK-217 / TASK-357: the DB backend now RAISES on a failed
            # INSERT instead of swallowing it and handing back a valid-looking
            # id. When the DB is configured, a failed persist must NOT be
            # silently masked by a file fallback — that is exactly what left a
            # turn_logs row pointing at an uncommitted (orphan) {bot}_messages
            # row. Propagate the failure so the turn-orchestration layer marks
            # the turn as errored (background_service catches this and sets the
            # turn_log status="error", then re-raises) rather than recording a
            # ghost reference. Every caller wraps add_message in its own
            # try/except, so the raise aborts the turn loudly and safely.
            # TASK-251: ``session_id`` is the explicit thread override for
            # continue-old-thread turns. Passed ONLY when set so backends
            # (and test doubles) without the parameter keep working on the
            # continuous default path; a scoped write against such a backend
            # fails loudly instead of silently landing on the wrong thread.
            _extra = {"session_id": session_id} if session_id else {}
            if author is not None:
                _extra["author"] = author
            persisted_id = self._db_backend.add_message(
                role, content, message.timestamp,
                message_id=provided_id,
                attachments=attachments,
                reasoning=reasoning,
                **_extra,
            )
            if persisted_id:
                message.db_id = str(persisted_id)
        else:
            self.save_history()


    def clear_history(self):
        """Clear the conversation history from memory and disk."""
        self.messages = []
        
        # Clear PostgreSQL if available
        if self._db_backend:
            try:
                self._db_backend.clear(user_id=self.user_id)
                self.client.console.print("[bold red]History cleared (PostgreSQL).[/bold red]")
                return
            except Exception as e:
                logger.warning(f"Failed to clear PostgreSQL history: {e}")
                # Fall through to file-based clearing
        
        if self.history_file and os.path.exists(self.history_file):
            if not self._file_owned_or_absent():
                return
            try:
                os.remove(self.history_file)
                self.client.console.print("[bold red]History cleared.[/bold red]")
            except Exception as e:
                self.client.console.print(f"[bold red]Error clearing history file:[/bold red] {e}")
        else:
            self.client.console.print("[dim]No history file found to clear or history file path not set.[/dim]")
            
    def remove_last_message_if_partial(self, role: str):
        """Remove the last message if it matches the specified role (used for cleanup on error/interrupt)."""
        if self.messages and self.messages[-1].role == role:
            self.messages.pop()
            # Remove from PostgreSQL as well if available
            if self._db_backend:
                try:
                    self._db_backend.remove_last_message_if_partial(role, user_id=self.user_id)
                except Exception as e:
                    logger.warning(f"Failed to remove from PostgreSQL: {e}")
            else:
                self.save_history()
