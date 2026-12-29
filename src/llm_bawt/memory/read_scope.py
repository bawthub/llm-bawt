"""The one place that says which stored messages a caller may read (TASK-3992).

Every history, search, recall and route query takes its filter from here. The
scopes differ on purpose; ``tests/test_read_scope_pg.py`` runs the same rows
through each of them, so a change to one shows up against the others.

=================  ==========================================================
Scope              Rows it admits
=================  ==========================================================
owner              every row in the sessions of one (bot, user)
unowned            every row of the partition, for user-less internal reads
public recall      live sessions of one user, author matching role or one of the
                   app's own in the bot's place, in the searchable bots the
                   policy lists
own trigger        the caller's own live sessions, for tool-call evidence
find               as public recall, plus replies stored without an author
operator           every row of the searchable bots (Spotlight): the signed-in
                   person's sessions, or any user's for an internal caller
=================  ==========================================================

No scope admits a private session. A deleted session stays readable to its
owner's own history, to unowned reads and to the operator, and is hidden from
recall and find. Aliases (``m`` message, ``s`` session, ``p`` policy map) are
trusted query-local names, never request input.
"""
from __future__ import annotations

from ..message_authorship import not_the_bot_sql


def not_private_session(alias: str = "s") -> str:
    """For a query that already joins ``sessions``. A missing row (LEFT JOIN) passes."""
    return f"NOT COALESCE({alias}.is_private, FALSE)"


def not_private_sql(session_column: str = "session_id") -> str:
    """The unowned scope: message predicate leaving out private sessions (TASK-3968).

    They save nothing now; earlier versions stored some of their text, which
    must never show up as ordinary history.
    """
    return ("NOT EXISTS (SELECT 1 FROM sessions private_session"
            f" WHERE private_session.id = {session_column} AND private_session.is_private)")


def owner_sql(session_column: str, *, bot: str, user: str, include_private: bool = False) -> str:
    """The owner scope (TASK-1774). ``bot`` and ``user`` are bind names.

    Messages carry no user id: a message is owned only if its session exists
    with exactly this bot and user. Rows without such a session are never
    attributed by guesswork, and an author never stands in for an owner.
    """
    private = "" if include_private else f" AND {not_private_session('owner')}"
    return (f"{session_column} IN (SELECT owner.id FROM sessions owner"
            f" WHERE owner.bot_id = :{bot} AND owner.user_id = :{user}{private})")


def history_owner_clause(params: dict, *, bot_id: str, user_id: str,
                         include_private: bool = False) -> str:
    """:func:`owner_sql` for an unaliased partition read; adds its binds to ``params``.

    Context reads for a request must carry this, or one user's history is
    served to another. Only a delete passes ``include_private``.
    """
    params["owner_bot"] = bot_id
    params["owner_user"] = user_id
    return owner_sql("session_id", bot="owner_bot", user="owner_user", include_private=include_private)


def owned_message_scope() -> str:
    """:func:`owner_sql` for alias ``m``; the caller binds ``:bot_id`` and ``:user_id``."""
    return owner_sql("m.session_id", bot="bot_id", user="user_id")


LIVE_SESSION = f"s.status IN ('active', 'archived') AND {not_private_session()}"


def _by_human(user: str) -> str:
    return (f"m.role = 'user' AND m.author_entity_type = 'user'"
            f" AND m.author_entity_id = {user}")


def _by_own_bot(bot: str) -> str:
    return (f"m.role = 'assistant' AND m.author_entity_type = 'bot'"
            f" AND m.author_entity_id = {bot}")


def _by_delivery(authors: str) -> str:
    """A bot's message delivered to this one. ``authors`` binds the bots the
    CURRENT policy lists, so an excluded bot's deliveries stay unreachable."""
    return (f"m.role = 'user' AND m.author_entity_type = 'bot'"
            f" AND m.author_entity_id = ANY(CAST(:{authors} AS text[]))")


_NO_AUTHOR = ("(COALESCE(m.author_entity_type, '') = ''"
              " AND COALESCE(m.author_entity_id, '') = '')")


# Recall searches a positive public partition map, not an exclusion filter.
# Unknown authors, sessions without a user, summaries and deleted sessions do
# not establish provenance. The caller's own history uses the same rule. The
# :parts list repeats the join so PostgreSQL never searches another bot's
# partition, and the role check comes first so long system notes, never
# returnable, are dropped before their text or word list is read (TASK-4028).
PUBLIC_HISTORY_AUTHORITY = f"""
    m.bot_id = ANY(CAST(:parts AS text[])) AND m.role IN ('user', 'assistant')
    AND m.bot_id = p.partition AND s.bot_id = p.source_bot AND s.user_id = :user
    AND {LIVE_SESSION}
    AND (({_by_human(':user')})
      OR ({_by_own_bot('p.source_bot')})
      OR ({not_the_bot_sql('m')})
      OR ({_by_delivery('delivery_authors')}))
"""

# The turn that made a tool call, in the caller's own partition. The author may
# be the bot itself on a user row: that is how its own wake-ups are stored.
# Another bot's delivery is not caller-owned evidence.
MESSAGE_AUTHORITY = f"""
    m.bot_id = :partition AND s.bot_id = :bot AND s.user_id = :user
    AND {LIVE_SESSION}
    AND m.role IN ('user', 'assistant')
    AND ((m.author_entity_type = 'user' AND m.author_entity_id = :user)
      OR (m.author_entity_type = 'bot' AND m.author_entity_id = :bot))
"""


class EffectiveAuthorRule:
    """Who a row is authoritatively by: ``'bot'``, ``'user'``, ``'delivery'``,
    ``'app'`` (BawtHub or OpenAI Narrator, in the bot's place) or NULL (unknown).
    Deliberately separate from legacy display hydration.

    Each form compares against ``p.bot_id``, the canonical slug the positive
    policy maps to ``m.bot_id = p.partition``, and binds the searchable bots
    as ``:authority_authors``.
    """

    @staticmethod
    def _case(own_bot: str, human: str) -> str:
        return f"""
        CASE
          WHEN {own_bot} THEN 'bot'
          WHEN {human} THEN 'user'
          WHEN {_by_delivery('authority_authors')} THEN 'delivery'
          WHEN {not_the_bot_sql('m')} THEN 'app'
        END
    """

    @classmethod
    def _reply(cls) -> str:
        return (f"(({_by_own_bot('p.bot_id')})"
                f" OR (m.role = 'assistant' AND {_NO_AUTHOR}))")

    @classmethod
    def operator_case(cls) -> str:
        """No trusted-user pin: the human author must be the session's user,
        from a LEFT session join, so a missing or foreign session is NULL."""
        return cls._case(cls._reply(), _by_human("s.user_id"))

    @classmethod
    def aggregate_case(cls) -> str:
        """Other bots' partitions, for the trusted ``:authority_user``."""
        return cls._case(cls._reply(),
                         _by_human("s.user_id") + " AND m.author_entity_id = :authority_user")

    @classmethod
    def caller_case(cls) -> str:
        """A protected caller's own partition: no blank-author exception."""
        return cls._case(_by_own_bot("p.bot_id"), _by_human(":authority_user"))


# One row per (partition, message) in scope. ``c.speaker IS NULL`` means out of scope.
FIND_FROM = f"""
    FROM messages m
    JOIN unnest(CAST(:f_bots AS text[]), CAST(:f_parts AS text[]), CAST(:f_auth AS text[]))
         AS p(bot_id, partition, authority) ON m.bot_id = p.partition
    JOIN sessions s ON s.id = m.session_id AND s.bot_id = p.bot_id
         AND s.user_id = :authority_user AND {LIVE_SESSION}
    CROSS JOIN LATERAL (
        SELECT CASE WHEN p.authority = 'global'
                    THEN ({EffectiveAuthorRule.aggregate_case()})
                    ELSE ({EffectiveAuthorRule.caller_case()}) END AS speaker
    ) c
"""

# Adds no user or status condition; ``c.author_class`` labels every row. Use it
# with :data:`OPERATOR_WHERE`.
OPERATOR_FROM = f"""
    FROM messages m
    JOIN unnest(CAST(:op_bots AS text[]), CAST(:op_partitions AS text[]))
         AS p(bot_id, partition) ON m.bot_id = p.partition
    LEFT JOIN sessions s ON s.id = m.session_id AND s.bot_id = p.bot_id
    CROSS JOIN LATERAL (
        SELECT {EffectiveAuthorRule.operator_case()} AS author_class
    ) c
"""
# By session id alone: the join above misses a session stored under another bot.
OPERATOR_WHERE = not_private_sql("m.session_id")
