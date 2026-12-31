"""Read-only bounded SQL sources, independent of mutating memory search APIs."""
from __future__ import annotations

from abc import abstractmethod
from datetime import datetime, timezone
import logging
import re
import time

from llm_bawt.retrieval.query import (
    MAX_QUERY_CHARS, any_of, literal_param, literal_regex, literal_sql, parse, topic_terms,
)

from llm_bawt.retrieval.ranked import dream_search, match_any

from sqlalchemy import text

from llm_bawt.bot_tags import SNAPSHOT_SQL, TagPolicyUnavailable, TagSnapshot
from llm_bawt.memory.read_scope import MESSAGE_AUTHORITY, PUBLIC_HISTORY_AUTHORITY
from llm_bawt.memory.speaker_attribution import named_sql

from .budgets import DATABASE_WORKER, compact_json
from .db_errors import db_sqlstate, is_transient_db_error
from .contracts import (
    COVERAGE_BUCKETS, FOLLOW_ON_WINDOW_SECONDS, MAX_FOLLOW_ONS_PER_HIT, MAX_RECORD_CHARS, MAX_SOURCE_RECORDS,
    RECENCY_HALF_WEIGHT_DAYS, Evidence, RecallError, RecallScope, SourceProvider, WindowedEvidence,
)

from .excerpts import sql_window, terms_for
from .temporal import DATE_TOKEN, time_window

logger = logging.getLogger(__name__)

# Direct message hits stay inside the question's time window (TASK-1558); an
# unwindowed search binds the full epoch range. Follow-ons are exempt: they are
# bounded by their hit's FOLLOW_ON_WINDOW_SECONDS instead. Inside a window,
# recency is measured from the window's end, not from now.
_IN_WINDOW = "AND m.timestamp >= :since AND m.timestamp < :until"
UNBOUNDED_WINDOW = {"since": 0.0, "until": 1e12, "rank_at": 1e12}
# The lexical tiers cap candidates before scoring. Across all history that cap
# keeps the newest matches (bounded cost); inside a time window the period is
# small enough to keep the messages that share the most query lexemes instead,
# so the period's late chatter cannot crowd out its actual answer.
_WINDOW_LEXICAL_ORDER = """cardinality(ARRAY(
                SELECT unnest(tsvector_to_array(to_tsvector('english',
                       array_to_string(CAST(:terms AS text[]), ' '))))
                INTERSECT SELECT unnest(tsvector_to_array(m.content_tsv)))) DESC,"""

ABOUT_DREAMS = re.compile(r"\b(?:day)?dream|\bnightmare", re.IGNORECASE)
DREAM_HITS = 2

# Direct-hit slots a full match and a partial literal match are each sure of.
TIER_HITS = MAX_SOURCE_RECORDS // 2
# Word matches run only when the literal tiers cannot fill the hits themselves.
_POOL_SHORT = """GREATEST((SELECT count(*) FROM focused),
                           (SELECT count(*) FROM exact_rows)) < :limit"""


# The large searches get one long attempt. Two attempts of half the time lost a
# cold search that needed just over half, and threw away what it had read (TASK-4935).
SLOW_SEARCH_MS = 8000


def delivery_authors(scope: RecallScope) -> list[str]:
    return sorted(scope.allowed_bot_ids - scope.excluded_bot_ids - {scope.bot_id})


def review_ref(text: str) -> str | None:
    """Only label a review when its id is present in authorized source bytes."""
    # Bare rN may name a storage product, revision, or unrelated artifact.
    # Report a review only when its marker appears with review-specific context.
    pattern = (r"\breview\s+(r[1-9]\d{0,3})\b|\b(r[1-9]\d{0,3})\s+"
               r"(?:B[1-9]\d*|APPROVE(?:_WITH_CHANGES)?|REQUEST_CHANGES)\b")
    references = {next(group for group in match.groups() if group).lower()
                  for match in re.finditer(pattern, text, re.IGNORECASE)}
    return next(iter(references)) if len(references) == 1 else None


def utc_iso(value) -> str | None:
    """Server-owned evidence time. Naive datetimes are stored UTC (utcnow)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = datetime.fromtimestamp(value, timezone.utc)
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    # Fixed-width microseconds: the service sorts these strings oldest-first, so
    # same-second turns (a correction 0.8 s after the hit) must still order.
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def partition_id(bot_id: str) -> str:
    from llm_bawt.memory.postgresql import _sanitize_table_name
    return _sanitize_table_name(bot_id)


_MESSAGE_WINDOW = sql_window("m.content")


class RecallDatabase:
    def __init__(self, engine):
        self.engine = engine

    def read(self, statement: str, params: dict, timeout_ms: int = 2000,
             retry_transient: bool = True) -> list[dict]:
        """Read once, retrying exactly once on a transient database error.

        A search that already had ``SLOW_SEARCH_MS`` isn't repeated for running out of it.
        """
        try:
            return self._read_once(statement, params, timeout_ms)
        except RecallError:
            raise
        except Exception as error:
            timed_out = db_sqlstate(error) == "57014" and timeout_ms >= SLOW_SEARCH_MS
            if not retry_transient or timed_out or not is_transient_db_error(error):
                raise
            logger.warning("recall db read retrying class=%s sqlstate=%s",
                           type(error).__name__, db_sqlstate(error))
        return self._read_once(statement, params, timeout_ms)

    def _read_once(self, statement: str, params: dict, timeout_ms: int) -> list[dict]:
        if self.engine is None:
            raise RecallError("source_unavailable")
        # PostgreSQL enforces read-only mode; no provisioning, access counters,
        # recall marking, embeddings, or session creation.
        with self.engine.connect() as connection:
            with connection.begin():
                connection.execute(text("SET TRANSACTION READ ONLY"))
                connection.execute(text(f"SET LOCAL statement_timeout = '{int(timeout_ms)}ms'"))
                connection.execute(text("SET LOCAL lock_timeout = '500ms'"))
                # At the 4 MB default a large match list turns approximate, and
                # PostgreSQL works out the words of every row in it again.
                connection.execute(text("SET LOCAL work_mem = '32MB'"))
                # Matches are scattered over a table much larger than the cache.
                # Fetching their pages ahead, not one by one, more than halved
                # a cold tool_args search (TASK-4935).
                connection.execute(text("SET LOCAL effective_io_concurrency = 64"))
                return [dict(row) for row in connection.execute(text(statement), params).mappings()]

    async def scope(self, context) -> RecallScope:
        from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_TTL_SECONDS
        return await self.owner_scope(context.bot_id, context.user_id, context.session_id,
                                      context.issued_at + TASK_TURN_CONTEXT_TTL_SECONDS)

    async def owner_scope(self, bot_id: str, user_id: str, session_id: str,
                          expires_at: float | None = None) -> RecallScope:
        """Scope under the CURRENT tag policy; unauthorized if the bot isn't searchable."""
        try:
            rows = await DATABASE_WORKER.run(self.read, SNAPSHOT_SQL, {})
            if not rows:
                raise RecallError("policy_unavailable")
            try:
                tags = TagSnapshot.from_rows(rows)
            except TagPolicyUnavailable:
                raise RecallError("policy_unavailable") from None
            # Cross-bot recall spans searchable bots only: private implies
            # no_global_search, and the legacy column false is private.
            allowed = tags.searchable_bots
            if bot_id not in allowed:
                # A private (or no_global_search) bot recalls searchable bots
                # plus its own history, matching BotAccess.aggregate_scope; it
                # never joins anyone else's allowed set (TASK-2654).
                # A denied bot shares its storage name, so it may not even read
                # what looks like its own partition (TASK-4040).
                if bot_id not in tags.known_bots or bot_id in tags.denied:
                    raise RecallError("unauthorized")
                allowed = allowed | {bot_id}
            excluded = tags.known_bots - allowed
            return RecallScope(bot_id, user_id, session_id, excluded, allowed, expires_at)
        except RecallError:
            raise
        except Exception as error:
            raise RecallError("policy_unavailable") from error


class PostgresSource(SourceProvider):
    timeout_ms = 2000

    def __init__(self, database: RecallDatabase):
        self.database = database

    @property
    @abstractmethod
    def statement(self) -> str:
        pass

    def evidence_text(self, row: dict) -> str:
        return row["excerpt"]

    def statement_for(self, query: str) -> str:
        return self.statement

    async def search(self, query: str, scope: RecallScope, task_ids: tuple[str, ...]) -> list[Evidence]:
        return await self._search(query, scope, {})

    async def _search(self, query: str, scope: RecallScope, bound: dict,
                      statement: str | None = None) -> list[Evidence]:
        tsquery = any_of(topic_terms(query))
        if not tsquery:
            return []
        params = {"query": tsquery, "bot": scope.bot_id, "partition": partition_id(scope.bot_id),
                  "user": scope.user_id, "limit": MAX_SOURCE_RECORDS, "chars": MAX_RECORD_CHARS,
                  "phrase": query.lower(), "terms": terms_for(query), **self.extra_params(scope, query),
                  **bound}
        try:
            rows = await DATABASE_WORKER.run(self.database.read, statement or self.statement_for(query), params,
                                             self.timeout_ms)
        except RecallError:
            raise
        except Exception as error:
            # Do not return [] (a false no-match) or forward a SQL error/payload.
            raise RecallError("source_unavailable") from error
        return [Evidence(self.source, str(row["id"]), scope.bot_id, scope.user_id,
                         self.evidence_text(row), row.get("start_char", 0),
                         row.get("truncated", False), row.get("window_kind", "matched"),
                         utc_iso(row.get("at")), row.get("speaker"),
                         str(row["follows"]) if row.get("follows") else None, row.get("weak", False),
                         row.get("source_bot"), row.get("session_id"),
                         review_ref(self.evidence_text(row))) for row in rows]

    def extra_params(self, scope: RecallScope, query: str) -> dict:
        return {}


class MessageSource(PostgresSource):
    source = "messages"
    max_records = MAX_SOURCE_RECORDS * (1 + MAX_FOLLOW_ONS_PER_HIT)
    # Every searchable bot's whole history in one statement: an exact literal
    # with common trigrams rechecks thousands of long messages (TASK-2738).
    timeout_ms = SLOW_SEARCH_MS
    clock = staticmethod(time.time)

    async def search(self, query: str, scope: RecallScope, task_ids: tuple[str, ...]) -> list[Evidence]:
        """A dated question searches its period first (TASK-1558).

        The time phrase leaves the lexical terms, since the window now carries
        it. If nothing in the period matches, the whole history is searched
        with the original question and coverage says the window was not applied.
        One-word hits don't count as a match, but stay when nothing beats them.
        """
        window = time_window(query, self.clock())
        if window is None:
            return await self._with_dreams(await self._search(query, scope, {}), query, scope)
        rows: list[Evidence] = []
        if topic_terms(window.residual):
            rows = await self._search(window.residual, scope, {
                "since": window.since, "until": window.until, "rank_at": window.until},
                self.statement_for(window.residual, windowed=True))
            rows = await self._with_dreams(rows, window.residual, scope, window.since, window.until)
            if any(not row.weak for row in rows):
                return WindowedEvidence(rows, {**window.label(), "applied": True})
        everywhere = await self._with_dreams(await self._search(query, scope, {}), query, scope)
        if rows and all(row.weak for row in everywhere):
            return WindowedEvidence(rows, {**window.label(), "applied": True})
        return WindowedEvidence(everywhere, {**window.label(), "applied": False})

    async def _with_dreams(self, rows: list[Evidence], query: str, scope: RecallScope,
                           since: float | None = None, until: float | None = None) -> list[Evidence]:
        """A question about dreams also gets the best matching ones, last.

        Any other question is about what happened, so it never sees one
        (TASK-4061). A dream's speaker is ``dream`` and its text starts by
        saying it did not happen. It takes the weakest hits' places.
        """
        if not ABOUT_DREAMS.search(query):
            return rows
        bound = self.extra_params(scope, query)
        found = dream_search(tuple(zip(bound["bots"], bound["parts"])), match_any(query),
                             user_id=scope.user_id, since=since, until=until, limit=DREAM_HITS)
        if found is None:
            return rows
        try:
            dreams = await DATABASE_WORKER.run(self.database.read, *found, self.timeout_ms)
        except RecallError:
            raise
        except Exception as error:
            raise RecallError("source_unavailable") from error
        hits = [row.id for row in rows if row.follows is None][:MAX_SOURCE_RECORDS - len(dreams)]
        return [*(row for row in rows if (row.follows or row.id) in hits), *(Evidence(
            self.source, str(row["id"]), scope.bot_id, scope.user_id, row["content"][:MAX_RECORD_CHARS],
            truncated=len(row["content"]) > MAX_RECORD_CHARS, at=utc_iso(row["timestamp"]), speaker="dream",
            source_bot=row["source"], session_id=row["session_id"]) for row in dreams)]

    # Every candidate tier is capped before coverage/rank or full content is
    # projected. Literal exact tiers use the existing trigram-backed semantics of
    # messages_find; lexical tiers use the stored indexed content_tsv. The broad
    # OR runs beside the strong conjunction, ranked by relevance rather than
    # newest-first: a recent recap that repeats every question word must not
    # hide the older original that uses different words (TASK-2654). No
    # excluded partition participates even in candidate limiting.
    #
    # Better tiers rank first but never empty the pool (TASK-3741): a message
    # repeating the whole question holds every literal, while the answer often
    # lacks one. Tier 2 is a full match (a numbered review, or every literal
    # plus the topic), tier 1 some of the literals, tier 0 words only. Tiers 2
    # and 1 each keep TIER_HITS slots before either takes the rest; words
    # fill only what the literals leave.
    statement = f"""
        WITH focused AS MATERIALIZED (
            SELECT m.id, m.bot_id AS partition, p.source_bot, m.session_id, m.timestamp,
                   2 AS tier, 0 AS literals
            FROM messages m
            JOIN unnest(CAST(:bots AS text[]), CAST(:parts AS text[]))
                 AS p(source_bot, partition) ON m.bot_id = p.partition
            JOIN sessions s ON s.id = m.session_id
            WHERE {PUBLIC_HISTORY_AUTHORITY} {_IN_WINDOW} AND :focus_enabled
              AND m.content_tsv @@ plainto_tsquery('english', :focus)
              AND __FOCUS_EXACT__
            ORDER BY CASE WHEN m.author_entity_type = 'bot'
                                AND m.author_entity_id = ANY(CAST(:named_bots AS text[]))
                          THEN 1 ELSE 0 END DESC,
                     ts_rank(m.content_tsv, to_tsquery('english', :query)) DESC,
                     m.timestamp DESC, m.id LIMIT :candidate_limit
        ), exact_rows AS MATERIALIZED (
            -- One substring pass serves both exact tiers (TASK-2738): a full
            -- match is also an any-literal match, and rescanning each bot's
            -- history per tier ran past the timeout.
            SELECT m.id, m.bot_id AS partition, p.source_bot, m.session_id, m.timestamp,
                   __EXACT_COUNT__ AS literals,
                   (NOT :topic_enabled OR m.content_tsv @@ plainto_tsquery('english', :topic)) AS topic_match,
                   (m.author_entity_type = 'bot'
                    AND m.author_entity_id = ANY(CAST(:named_bots AS text[]))) AS named_author,
                   ts_rank(m.content_tsv, to_tsquery('english', :query)) AS rank
            FROM messages m
            JOIN unnest(CAST(:bots AS text[]), CAST(:parts AS text[]))
                 AS p(source_bot, partition) ON m.bot_id = p.partition
            JOIN sessions s ON s.id = m.session_id
            WHERE {PUBLIC_HISTORY_AUTHORITY} {_IN_WINDOW} AND __EXACT_ANY__
        ), exact_full AS MATERIALIZED (
            SELECT id, partition, source_bot, session_id, timestamp, 2 AS tier, literals
            FROM exact_rows WHERE literals = :exact_count AND topic_match
            ORDER BY rank DESC, timestamp DESC, id LIMIT :candidate_limit
        ), exact_part AS MATERIALIZED (
            -- Its own pool: full matches cannot spend these slots.
            SELECT id, partition, source_bot, session_id, timestamp, 1 AS tier, literals
            FROM exact_rows WHERE NOT (literals = :exact_count AND topic_match)
            ORDER BY literals DESC, named_author DESC, rank DESC, timestamp DESC, id LIMIT :candidate_limit
        ), strong AS MATERIALIZED (
            SELECT m.id, m.bot_id AS partition, p.source_bot, m.session_id, m.timestamp,
                   0 AS tier, 0 AS literals
            FROM messages m
            JOIN unnest(CAST(:bots AS text[]), CAST(:parts AS text[]))
                 AS p(source_bot, partition) ON m.bot_id = p.partition
            JOIN sessions s ON s.id = m.session_id
            WHERE {PUBLIC_HISTORY_AUTHORITY} {_IN_WINDOW}
              AND :allow_lexical
              AND m.content_tsv @@ plainto_tsquery('english', :strong)
              AND {_POOL_SHORT}
            ORDER BY __LEXICAL_ORDER__ m.timestamp DESC, m.id LIMIT :candidate_limit
        ), loose AS MATERIALIZED (
            SELECT m.id, m.bot_id AS partition, p.source_bot, m.session_id, m.timestamp,
                   0 AS tier, 0 AS literals
            FROM messages m
            JOIN unnest(CAST(:bots AS text[]), CAST(:parts AS text[]))
                 AS p(source_bot, partition) ON m.bot_id = p.partition
            JOIN sessions s ON s.id = m.session_id
            WHERE {PUBLIC_HISTORY_AUTHORITY} {_IN_WINDOW}
              AND :allow_lexical
              AND m.content_tsv @@ to_tsquery('english', :query)
              -- Its own pool: strong matches cannot spend the broad slots.
              AND NOT (m.content_tsv @@ plainto_tsquery('english', :strong))
              AND {_POOL_SHORT}
            ORDER BY __LEXICAL_ORDER__ ts_rank(m.content_tsv, to_tsquery('english', :query)) DESC,
                     m.timestamp DESC, m.id LIMIT :candidate_limit
        ), candidates AS MATERIALIZED (
            SELECT DISTINCT ON (partition, id) * FROM (
                SELECT * FROM focused UNION ALL SELECT * FROM exact_full
                UNION ALL SELECT * FROM exact_part UNION ALL SELECT * FROM strong
                UNION ALL SELECT * FROM loose) tiers
            ORDER BY partition, id, tier DESC
        ), query_lexemes AS (
            SELECT ARRAY(SELECT DISTINCT unnest(tsvector_to_array(
                       to_tsvector('english', array_to_string(CAST(:terms AS text[]), ' '))))) AS lexemes
        ), scored AS MATERIALIZED (
            SELECT c.id, c.partition, c.source_bot, c.session_id, c.timestamp, c.tier, c.literals,
                   (m.author_entity_type = 'bot'
                    AND m.author_entity_id = ANY(CAST(:named_bots AS text[]))) AS named_author,
                   cardinality(ARRAY(SELECT unnest(q.lexemes)
                                     INTERSECT SELECT unnest(tsvector_to_array(m.content_tsv)))) AS matched,
                   cardinality(q.lexemes) AS possible,
                   ts_rank(m.content_tsv, to_tsquery('english', :query))
                   / (1 + GREATEST(0, LEAST(extract(epoch FROM now()), :rank_at) - c.timestamp)
                          / 86400.0 / {RECENCY_HALF_WEIGHT_DAYS}) AS score
            FROM candidates c JOIN messages m ON m.id = c.id AND m.bot_id = c.partition
            CROSS JOIN query_lexemes q
        ), ranked AS (
            SELECT id, partition, source_bot, session_id, timestamp, tier,
                   tier = 0 AND matched < LEAST(2, possible) AS weak,
                   row_number() OVER (PARTITION BY tier ORDER BY literals DESC,
                       CEIL(matched * {COVERAGE_BUCKETS}::numeric / GREATEST(possible, 1)) DESC,
                       named_author DESC, score DESC, timestamp DESC, id) AS tier_pos
            FROM scored
            -- One shared word of a long question is only a lead: marked weak,
            -- ranked last (TASK-4463). A question naming an exact token gets
            -- none: generic words can't stand in for a missing identity.
            WHERE tier > 0 OR matched >= LEAST(2, possible) OR (:exact_count = 0 AND matched > 0)
        ), hits AS MATERIALIZED (
            SELECT id, partition, source_bot, session_id, timestamp, weak,
                   row_number() OVER (ORDER BY tier = 0, weak, tier_pos > {TIER_HITS} AND tier > 0,
                                               tier DESC, tier_pos) AS pos
            FROM ranked ORDER BY pos LIMIT :limit
        ), follow_ons AS (
            SELECT f.id, h.partition, h.source_bot, h.pos, h.weak, h.id AS hit_id, f.ord
            FROM hits h CROSS JOIN LATERAL (
                SELECT m.id, row_number() OVER (ORDER BY m.timestamp, m.id) AS ord
                FROM messages m
                JOIN sessions s ON s.id = m.session_id
                JOIN unnest(CAST(:bots AS text[]), CAST(:parts AS text[]))
                     AS p(source_bot, partition) ON m.bot_id = p.partition
                WHERE {PUBLIC_HISTORY_AUTHORITY}
                  AND m.bot_id = h.partition AND m.session_id = h.session_id
                  AND m.timestamp > h.timestamp
                  AND m.timestamp <= h.timestamp + {FOLLOW_ON_WINDOW_SECONDS}
                ORDER BY m.timestamp, m.id LIMIT {MAX_FOLLOW_ONS_PER_HIT}
            ) f
        ), picked AS (
            -- A weak hit that also continues a better one stays with that one.
            SELECT DISTINCT ON (partition, id) id, partition, source_bot, pos, weak, hit_id, ord
            FROM (SELECT id, partition, source_bot, pos, weak, id AS hit_id, 0 AS ord FROM hits
                  UNION ALL SELECT id, partition, source_bot, pos, weak, hit_id, ord FROM follow_ons) choices
            ORDER BY partition, id, weak, ord = 0 DESC, pos
        )
        SELECT m.id, p.source_bot, m.session_id, {_MESSAGE_WINDOW[0]}, m.timestamp AS at,
               CASE WHEN p.ord > 0 THEN p.hit_id END AS follows, p.weak,
               COALESCE({named_sql('m')},
                   CASE WHEN m.author_entity_type = 'bot' AND m.author_entity_id <> p.source_bot
                        THEN 'bot:' || m.author_entity_id ELSE m.role END) AS speaker
        FROM picked p JOIN messages m ON m.id = p.id AND m.bot_id = p.partition
        {_MESSAGE_WINDOW[1]}
        WHERE p.ord = 0 OR EXISTS (SELECT 1 FROM picked h WHERE h.ord = 0
                                   AND h.id = p.hit_id AND h.partition = p.partition)
        ORDER BY p.pos, p.ord
        LIMIT {MAX_SOURCE_RECORDS * (1 + MAX_FOLLOW_ONS_PER_HIT)}
    """

    @staticmethod
    def exact_literals(query: str) -> tuple[str, ...]:
        # messages_find treats abbreviations and clock times as literals for
        # browsing; recall must not promote them above topical evidence. Nor a
        # year or date: it says when, and as a literal it limits the search to
        # messages that happen to write it (TASK-4512).
        return tuple(token for token in parse(query[:MAX_QUERY_CHARS]).exact
                     if not DATE_TOKEN.fullmatch(token) and not re.fullmatch(
                         r"(?:[A-Za-z]\.)+[A-Za-z]?|\d{1,2}:\d{2}(?::\d{2})?|B[1-9]\d*-B[1-9]\d*",
                         token, re.IGNORECASE))

    @staticmethod
    def review_terms(query: str) -> tuple[str, ...]:
        """Index the review number and list endpoints, not the textual range.

        A literal B1-B5 selects unrelated summaries quoting that range, while
        actual reviews often say B1 through B5 individually. Unlabeled reviews
        remain searchable via the ordinary lexical fallback.
        """
        if not re.search(r"\b(?:review|blockers?)\b", query, re.IGNORECASE):
            return ()
        marker = re.search(r"(?<![A-Za-z0-9_])r[1-9]\d{0,3}(?![A-Za-z0-9_])", query, re.IGNORECASE)
        if marker is None:
            return ()
        bounds = re.search(r"\bB([1-9]\d*)\s*[-–]\s*B([1-9]\d*)\b", query, re.IGNORECASE)
        if bounds:
            endpoints = (f"b{bounds[1]}", f"b{bounds[2]}")
        else:
            # "five blockers" asks for the numbered list even when B1-B5 was
            # not spelled out. A miss falls back to ordinary lexical retrieval.
            count = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+blockers?\b",
                              query, re.IGNORECASE)
            numbers = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
            endpoints = ("b1", f"b{numbers.index(count[1].lower()) + 1}") if count else ()
        return (marker.group().lower(), *endpoints)

    def statement_for(self, query: str, *, windowed: bool = False) -> str:
        exact = self.exact_literals(query)
        clauses = [literal_sql(f"exact_{i}", token) for i, token in enumerate(exact)]
        # A focused review cannot suppress exact search for a different task.
        # Require every explicit identity in the query before its candidate cap.
        return (self.statement.replace("__FOCUS_EXACT__", "(" + " AND ".join(clauses) + ")" if clauses else "TRUE")
                .replace("__EXACT_COUNT__", "(" + " + ".join(f"({c})::int" for c in clauses) + ")"
                         if clauses else "0")
                # One regex alternation reads each message once; one ILIKE per
                # literal re-read every long message per literal (TASK-2738).
                # CASE checks the role before the text is read, and keeps the
                # trigram index out: it matched nearly every message for these
                # patterns and re-read long system notes in full, which recall
                # can never return (TASK-4028).
                .replace("__EXACT_ANY__", "CASE WHEN m.role IN ('user', 'assistant')"
                                          " THEN m.content ~* :exact_any END" if clauses else "FALSE")
                .replace("__LEXICAL_ORDER__", _WINDOW_LEXICAL_ORDER if windowed else ""))

    def extra_params(self, scope: RecallScope, query: str) -> dict:
        parsed = parse(query[:MAX_QUERY_CHARS])
        exact = self.exact_literals(query)
        allowed = sorted(scope.allowed_bot_ids - scope.excluded_bot_ids)
        review = self.review_terms(query)
        # The policy snapshot is the only source of bot identities. Mentioning a
        # searchable author helps distinguish their actual review from newer
        # recaps; it never grants a partition or delivery read.
        named = [bot for bot in allowed if re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(bot)}(?![A-Za-z0-9_])", query, re.IGNORECASE)]
        terms = list(dict.fromkeys([*terms_for(query), *review]))
        search = any_of(terms)
        # A numbered review uses an indexed conjunction first; if no labeled
        # answer exists, the existing bounded exact/lexical tiers still run.
        strong = list(dict.fromkeys([*review, *terms_for(query)]))[:5]
        # Recent mentions of a task ID can crowd out its earlier decision.
        # The question's last three substantive words form an indexed topical
        # tier; an absent topic falls back to the ranked exact-ID tier.
        topical = topic_terms(query)
        topic = topical[-3:] if len(exact) == 1 and len(topical) >= 5 else []
        return {"bots": allowed, "parts": [partition_id(bot) for bot in allowed],
                "delivery_authors": delivery_authors(scope), "named_bots": named,
                "focus_enabled": len(review) > 1, "focus": " ".join(review),
                "topic_enabled": bool(topic), "topic": " ".join(topic),
                "strong": " ".join(strong), "query": search, "terms": terms,
                "allow_lexical": not exact or bool(parsed.parts),
                "exact_count": len(exact), "candidate_limit": 96, **UNBOUNDED_WINDOW,
                "exact_any": "|".join(literal_regex(token) for token in exact),
                **{f"exact_{i}": literal_param(token) for i, token in enumerate(exact)}}


class ToolEvidenceSource(PostgresSource):
    source = "tool_evidence"
    # Search only names, never arbitrary arguments/results (which may contain
    # another bot's data). Return canonical receipt metadata, not execution truth.
    statement = f"""
        SELECT t.id, left(t.tool_name, 128) AS tool_name,
               left(t.approval_status, 32) AS approval_status, t.created_at::text AS created_at,
               t.created_at AS at,
               left(t.result_sha256, 64) AS result_sha256,
               t.result_total_bytes, t.result_total_chars
        FROM tool_call_records t
        JOIN turn_logs turns ON turns.id = t.turn_id
          AND turns.bot_id = t.bot_id AND turns.user_id = t.user_id
        JOIN messages m ON m.id = turns.trigger_message_id AND m.bot_id = :partition
        JOIN sessions s ON s.id = m.session_id
        WHERE t.bot_id = :bot AND t.user_id = :user AND {MESSAGE_AUTHORITY}
          AND to_tsvector('english', t.tool_name) @@ to_tsquery('english', :query)
        ORDER BY t.created_at DESC, t.id
        LIMIT :limit
    """

    def evidence_text(self, row: dict) -> str:
        return compact_json({key: value for key, value in row.items() if key not in {"id", "at"}})
