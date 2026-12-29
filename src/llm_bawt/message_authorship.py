"""Canonical message-author references and deterministic legacy resolution."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterable, Literal, Mapping

from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

EntityType = Literal["user", "bot", "system"]
AuthorStatus = Literal["canonical", "legacy", "unknown"]

# TASK-1807: first-party system authors. These are product identifiers, not
# deployment data: the app persists its own approval-continuation turns (MCP
# result envelopes, harness approval outcomes) under them so the rows are not
# attributed to the human user. Only the app may write them (trusted storage
# parameter in-process; signed service capability over MCP); caller-facing
# inputs keep ``normalize_author`` (user|bot only). The value is the
# presentation label.
SETUP_ORIENTATION_AUTHOR_ID = "setup-orientation"
# TASK-2733: the one role='system' row a persona switch appends to an open
# conversation. Unlike other system rows it is chat content: shown as a divider
# and sent to the model at its place in the history.
PERSONA_CHANGE_AUTHOR_ID = "persona-change"
# TASK-4241: old rows only: the app's own first message to a bot a call was moved to.
CALL_HANDOVER_AUTHOR_ID = "call-handover"
# TASK-4791: what the app says where a bot's reply would be (a failed turn, a
# reset or compaction receipt), and what OpenAI's voice says on a call. The rows
# keep role='assistant' for their place in the chat; no bot saw or wrote them.
BAWTHUB_AUTHOR_ID = "bawthub"
OPENAI_NARRATOR_AUTHOR_ID = "openai-narrator"
# TASK-4751: what the app's own Narrator said on a call, in the bot's voice or not.
NARRATOR_AUTHOR_ID = "narrator"
NOT_THE_BOT_AUTHOR_IDS = (BAWTHUB_AUTHOR_ID, OPENAI_NARRATOR_AUTHOR_ID, NARRATOR_AUTHOR_ID)
SYSTEM_AUTHORS: Mapping[str, str] = MappingProxyType({
    BAWTHUB_AUTHOR_ID: "BawtHub",
    OPENAI_NARRATOR_AUTHOR_ID: "OpenAI Narrator",
    NARRATOR_AUTHOR_ID: "Narrator",
    "approval-continuation:mcp": "Tool result",
    "approval-continuation:harness": "Approval result",
    SETUP_ORIENTATION_AUTHOR_ID: "BawtHub setup",
    PERSONA_CHANGE_AUTHOR_ID: "Persona change",
    CALL_HANDOVER_AUTHOR_ID: "Call handover",
})


def not_setup_orientation_sql(alias: str) -> str:
    """Exclude the internal cue from display queries, not from turn history.

    ``alias`` is a trusted query-local identifier, never request input. Keep
    NULL/legacy authors visible; both fields must identify the setup cue.
    """
    return (f"({alias}.author_entity_type IS DISTINCT FROM 'system' OR "
            f"{alias}.author_entity_id IS DISTINCT FROM '{SETUP_ORIENTATION_AUTHOR_ID}')")


def visible_message_sql(alias: str) -> str:
    """Rows the chat shows: user/assistant turns plus persona-change markers.

    ``alias`` is a trusted query-local identifier, never request input.
    """
    return (f"({alias}.role NOT IN ('system', 'summary') OR ({alias}.role = 'system' "
            f"AND {alias}.author_entity_type = 'system' "
            f"AND {alias}.author_entity_id = '{PERSONA_CHANGE_AUTHOR_ID}'))")


def is_visible_message(message: Mapping[str, Any]) -> bool:
    """Python twin of :func:`visible_message_sql` for already-loaded rows."""
    role = message.get("role")
    if role == "summary":
        return False
    if role != "system":
        return True
    author = message.get("author")
    if isinstance(author, Mapping):
        entity_type, entity_id = author.get("entity_type"), author.get("entity_id")
    else:
        entity_type, entity_id = message.get("author_entity_type"), message.get("author_entity_id")
    return entity_type == "system" and entity_id == PERSONA_CHANGE_AUTHOR_ID


@dataclass(frozen=True)
class AuthorReference:
    """Who produced a message, independent from its protocol role."""

    entity_type: EntityType | None
    entity_id: str | None
    status: AuthorStatus = "canonical"

    @classmethod
    def user(cls, entity_id: str) -> "AuthorReference":
        return cls("user", normalize_entity_id(entity_id))

    @classmethod
    def bot(cls, entity_id: str) -> "AuthorReference":
        return cls("bot", normalize_entity_id(entity_id))

    @classmethod
    def system(cls, entity_id: str) -> "AuthorReference":
        normalized = normalize_entity_id(entity_id)
        if normalized not in SYSTEM_AUTHORS:
            raise ValueError("unknown system author")
        return cls("system", normalized)

    @classmethod
    def unknown(cls) -> "AuthorReference":
        return cls(None, None, "unknown")

    def to_dict(self) -> dict[str, str | None]:
        return {
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "status": self.status,
        }


def normalize_entity_id(value: str) -> str:
    normalized = (value or "").strip().lower()
    if not normalized:
        raise ValueError("author entity id is required")
    return normalized


def normalize_author(
    entity_type: str | None,
    entity_id: str | None,
    *,
    status: AuthorStatus = "canonical",
) -> AuthorReference | None:
    """Validate a nullable persisted author pair."""
    if entity_type is None and entity_id is None:
        return None
    normalized_type = (entity_type or "").strip().lower()
    if normalized_type not in {"user", "bot"}:
        raise ValueError("author entity type must be 'user' or 'bot'")
    return AuthorReference(
        normalized_type,  # type: ignore[arg-type]
        normalize_entity_id(entity_id or ""),
        status,
    )


def normalize_persisted_author(
    entity_type: str | None,
    entity_id: str | None,
    *,
    status: AuthorStatus = "canonical",
) -> AuthorReference | None:
    """Validate an author pair read back from a stored row (TASK-1807).

    Unlike :func:`normalize_author`, this also accepts the allowlisted
    first-party system authors the app persists. Never use it on caller
    input: it is the read-side counterpart, not a write authority.
    """
    if (entity_type or "").strip().lower() == "system":
        reference = AuthorReference.system(entity_id or "")
        return AuthorReference(reference.entity_type, reference.entity_id, status)
    return normalize_author(entity_type, entity_id, status=status)


def require_system_author(author: object) -> AuthorReference:
    """Accept only an allowlisted system ``AuthorReference`` (TASK-1807).

    The trusted write route's gate: anything else (user/bot authors, strings,
    unknown system ids) is a ValueError, so a trusted parameter can never be
    used to forge a human or bot author.
    """
    if not isinstance(author, AuthorReference) or author.entity_type != "system":
        raise ValueError("trusted author must be a system author")
    return AuthorReference.system(author.entity_id or "")


def reply_author(completion: Mapping[str, Any]) -> AuthorReference:
    """Who wrote an ended turn's reply: the bot, unless its outcome names the app."""
    named = completion.get("assistant_author")
    if isinstance(named, Mapping):
        return AuthorReference.system(named.get("entity_id") or "")
    return AuthorReference.bot(completion["bot_id"])


def author_pair(message: Any) -> tuple[Any, Any]:
    """The stored author of a row, a ``Message`` or an API message with an ``author``."""
    get = message.get if isinstance(message, Mapping) else lambda name: getattr(message, name, None)
    if get("author_entity_type") is not None:
        return get("author_entity_type"), get("author_entity_id")
    author = get("author")
    read = author.get if isinstance(author, Mapping) else lambda name: getattr(author, name, None)
    return read("entity_type"), read("entity_id")


def is_bawthub_line(message: Any) -> bool:
    """A line the app wrote where a bot's reply would be."""
    return author_pair(message) == ("system", BAWTHUB_AUTHOR_ID)


def not_bawthub_sql(alias: str) -> str:
    """Every row but the app's own lines, for a reader of what the user and the bot said."""
    return (f"({alias}.author_entity_type IS DISTINCT FROM 'system' OR "
            f"{alias}.author_entity_id IS DISTINCT FROM '{BAWTHUB_AUTHOR_ID}')")


def not_the_bot_sql(alias: str) -> str:
    """Rows in the bot's place that the app, its Narrator or OpenAI's voice wrote.

    ``alias`` is a trusted query-local identifier, never request input. NULL when
    the row has no author, so use it as a condition, never negated.
    """
    ids = ", ".join(f"'{entity_id}'" for entity_id in NOT_THE_BOT_AUTHOR_IDS)
    return (f"{alias}.role = 'assistant' AND {alias}.author_entity_type = 'system'"
            f" AND {alias}.author_entity_id IN ({ids})")


class LegacyAuthorResolver:
    """Batch-resolve missing authors without parsing message content."""

    def __init__(self, engine: Engine):
        self.engine = engine

    def resolve(
        self,
        messages: Iterable[dict[str, Any]],
        *,
        bot_id: str,
    ) -> dict[str, AuthorReference]:
        rows = list(messages)
        result: dict[str, AuthorReference] = {}
        unresolved: list[dict[str, Any]] = []

        for row in rows:
            message_id = str(row.get("id") or "")
            explicit = normalize_persisted_author(
                row.get("author_entity_type"),
                row.get("author_entity_id"),
            )
            if explicit is not None:
                result[message_id] = explicit
            else:
                unresolved.append(row)

        if not unresolved:
            return result

        unresolved_ids = [str(row.get("id") or "") for row in unresolved if row.get("id")]
        normalized_bot = normalize_entity_id(bot_id)
        delivery_authors = self._delivery_authors(unresolved_ids, normalized_bot)
        session_users = self._session_users(
            [str(row.get("session_id")) for row in unresolved if row.get("session_id")]
        )

        for row in unresolved:
            message_id = str(row.get("id") or "")
            if message_id in delivery_authors:
                entity_type, entity_id = delivery_authors[message_id]
                result[message_id] = AuthorReference(entity_type, entity_id, "legacy")
            elif row.get("role") == "assistant":
                result[message_id] = AuthorReference("bot", normalized_bot, "legacy")
            elif row.get("role") == "user" and row.get("session_id") in session_users:
                result[message_id] = AuthorReference(
                    "user", session_users[str(row["session_id"])], "legacy"
                )
            else:
                result[message_id] = AuthorReference.unknown()
        return result

    def _delivery_authors(self, message_ids: list[str], target_bot_id: str) -> dict[str, tuple[str, str]]:
        """Delivery-recorded authors, by the same rule as the backfill:
        the delivery's ``author_entity_*`` for this target bot."""
        if not message_ids:
            return {}
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(
                    text(
                        "SELECT user_message_id, author_entity_type, author_entity_id "
                        "FROM inter_bot_deliveries "
                        "WHERE user_message_id = ANY(:ids) AND target_bot_id = :target "
                        "AND author_entity_type IN ('user', 'bot') AND author_entity_id <> ''"
                    ),
                    {"ids": message_ids, "target": target_bot_id},
                ).fetchall()
            return {
                str(row.user_message_id): (row.author_entity_type, normalize_entity_id(row.author_entity_id))
                for row in rows
            }
        except Exception:
            logger.warning("delivery author lookup failed; falling back to role/session",
                           exc_info=True)
            return {}

    def _session_users(self, session_ids: list[str]) -> dict[str, str]:
        unique_ids = sorted(set(session_ids))
        if not unique_ids:
            return {}
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT id, user_id FROM sessions "
                    "WHERE id = ANY(:ids) AND user_id IS NOT NULL"
                ),
                {"ids": unique_ids},
            ).fetchall()
        return {
            str(row.id): normalize_entity_id(row.user_id)
            for row in rows
            if row.user_id
        }
