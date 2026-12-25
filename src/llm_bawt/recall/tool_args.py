"""``tool_args``: the commands bots ran and the files their tools touched (TASK-3877).

A recorded call is found by its arguments, never its result: the text of a
shell command or browser script, or the path of a Read, Write or Edit. Every
argument goes through the best-effort scrubber the ``tool_calls`` tool uses
before it is windowed, sent to the utility model or quoted; only the database's
first ranking sees the recorded text. The
scrubber is hygiene, not a guarantee, so authority stays what it is for
messages: a call is readable only when its bot is searchable and the message
that started its turn is readable.

Everything returned says *attempted*: a recorded call is not proof that it ran
to the end or did what it was meant to.
"""
from __future__ import annotations

import json
import math
import re
from itertools import combinations, islice

from llm_bawt.memory.read_scope import PUBLIC_HISTORY_AUTHORITY
from llm_bawt.retrieval.query import LEXEME, topic_terms
from llm_bawt.retrieval.tool_call_scrub import scrub_text
from llm_bawt.sessions.tool_call_store import (
    FILE_PATH_SQL, FILE_PATH_TOOLS_SQL, SEARCH_INDEX, SEARCH_TOOLS_SQL, SEARCH_VECTOR_SQL,
)

from .budgets import DATABASE_WORKER
from .contracts import MAX_SOURCE_RECORDS, Evidence, EvidenceBatch, RecallError, RecallScope, SourceProvider
from .excerpts import WINDOW_LEAD_CHARS, word_start
from .postgres import (
    UNBOUNDED_WINDOW, RecallDatabase, delivery_authors, partition_id, utc_iso,
)

# Longer arguments (whole files written through a heredoc) are skipped: cut
# JSON can't be parsed, and unparsed text is never returned.
ARGUMENT_CHARS = 65_536
# Short enough that six commands fit beside the messages and tasks.
WINDOW_CHARS = 700
# Where each command tool keeps what it ran.
COMMAND_FIELDS = ("command", "cmd", "code", "function")
FILE_OPS = {"Read": "read", "Write": "write", "Edit": "edit"}

# Words about the question, not about the command: they never select a call.
NOISE_TERMS = frozenset({
    "command", "commands", "exact", "exactly", "file", "files", "path", "paths",
    "edit", "edits", "edited", "editing", "read", "reads", "reading", "write", "writes",
    "wrote", "written", "ran", "run", "running", "use", "used", "using",
    "bot", "bots", "task", "tasks", "which", "what", "where", "when", "who", "how",
})
# Selection works from how common each word is, taken from the index's own
# planner statistics. A word they don't list is rare (under about 0.3% of calls).
RARE_FREQUENCY = 0.001
# A pair of common words selects a call when it should match no more than this.
# Common words alone search only the least common of them, up to this share.
PAIR_ROWS = 300
COMMON_SHARE = 0.05
# Matching calls scored in the database, the best of them checked against
# message authority, and the best readable ones read in full.
MATCHED_CALLS = 1500
# The newest calls are searched first, and the rest only when those hold fewer
# than MATCHED_CALLS matches: reading every match of a common word from disk
# took seconds. For common words "the newest" follows from how common they are;
# for rare ones that isn't known, so it is this share of all calls.
RARE_SHARE = 0.25
CHECKED_CALLS = 400
READ_CALLS = 60
SEARCH_TIMEOUT_MS = 4000
# A question that names a bot is usually about what that bot ran.
NAMED_BOT_WEIGHT = 3.0

TERMS_SQL = f"""
    WITH common AS (
        SELECT unnest(CAST(CAST(most_common_elems AS text) AS text[])) AS lexeme,
               unnest(most_common_elem_freqs) AS frequency
        FROM pg_stats WHERE tablename = '{SEARCH_INDEX}'
    ), asked AS (
        SELECT DISTINCT unnest(tsvector_to_array(to_tsvector('english', term))) AS lexeme
        FROM unnest(CAST(:terms AS text[])) AS term
    )
    SELECT asked.lexeme, CAST(COALESCE(max(common.frequency), 0) AS float8) AS frequency,
           (SELECT CAST(max(reltuples) AS float8) FROM pg_class WHERE relname = '{SEARCH_INDEX}') AS calls,
           (SELECT min(id) FROM tool_call_records) AS first_id,
           (SELECT max(id) FROM tool_call_records) AS last_id
    FROM asked LEFT JOIN common USING (lexeme)
    GROUP BY asked.lexeme
    ORDER BY frequency, asked.lexeme
"""

_CALLS = f"""
    FROM tool_call_records t
    WHERE t.{SEARCH_TOOLS_SQL}
      AND t.bot_id = ANY(CAST(:bots AS text[])) AND t.user_id = :user
      AND t.created_at < to_timestamp(:until)
"""
# One call as ``attempted_call`` reads it: a file tool's path and never its
# content, else the arguments.
CALL_COLUMNS = f"""CAST(t.id AS text) AS id, t.tool_name,
           CASE WHEN NOT t.{FILE_PATH_TOOLS_SQL} THEN left(t.arguments_json, :argument_chars) END AS arguments,
           CASE WHEN t.{FILE_PATH_TOOLS_SQL} THEN {FILE_PATH_SQL} END AS path"""


def _matches(name: str) -> str:
    """The ``{name}_new`` and ``{name}_old`` match lists of the query ``:{name}``.

    Ids are handed out in time order, so every new match is newer than every old one.
    Each list is materialized before its LIMIT: otherwise the planner walks calls
    newest-first, computing every one's words, instead of using the index.
    """
    matching = f"SELECT t.id {_CALLS} AND {SEARCH_VECTOR_SQL} @@ CAST(:{name} AS tsquery)"
    return f"""{name}_new AS MATERIALIZED (
        {matching} AND t.id > :{name}_after
    ), {name}_old AS MATERIALIZED (
        {matching} AND t.id <= :{name}_after
          AND (SELECT count(*) FROM {name}_new) < :matched_limit
    )"""


SEARCH_SQL = f"""
    WITH {_matches("rare")}, {_matches("common")}, matched AS MATERIALIZED (
        (SELECT id FROM (SELECT id FROM rare_new UNION ALL SELECT id FROM rare_old) AS rare
         ORDER BY id DESC LIMIT :matched_limit)
        UNION
        (SELECT id FROM (SELECT id FROM common_new UNION ALL SELECT id FROM common_old) AS common
         ORDER BY id DESC LIMIT :matched_limit)
    ), vectors AS MATERIALIZED (
        SELECT t.id, t.bot_id, t.created_at, {SEARCH_VECTOR_SQL} AS vector
        FROM matched JOIN tool_call_records t USING (id)
    ), ranked AS MATERIALIZED (
        SELECT v.id, (SELECT sum(weight) FROM unnest(
                   CAST(:lexemes AS text[]), CAST(:weights AS float8[])) AS w(lexeme, weight)
                WHERE v.vector @@ CAST(w.lexeme AS tsquery))
               + CASE WHEN v.bot_id = ANY(CAST(:named AS text[])) THEN :named_weight ELSE 0 END AS score
        FROM vectors v
        ORDER BY score DESC, v.created_at DESC LIMIT :checked_limit
    )
    SELECT {CALL_COLUMNS}, t.created_at AS at, p.source_bot, m.session_id
    FROM ranked r JOIN tool_call_records t ON t.id = r.id
    JOIN unnest(CAST(:bots AS text[]), CAST(:parts AS text[]))
         AS p(source_bot, partition) ON t.bot_id = p.source_bot
    JOIN turn_logs turns ON turns.id = t.turn_id
      AND turns.bot_id = t.bot_id AND turns.user_id = t.user_id
    JOIN messages m ON m.id = turns.trigger_message_id AND m.bot_id = p.partition
    JOIN sessions s ON s.id = m.session_id
    WHERE {PUBLIC_HISTORY_AUTHORITY}
    ORDER BY r.score DESC, t.created_at DESC, t.id DESC LIMIT :read_limit
"""


def attempted_call(row: dict) -> tuple[str, str] | None:
    """``(label, scrubbed body)`` of one recorded call, or None when it has neither."""
    tool = row.get("tool_name")
    if tool in FILE_OPS:
        path = row.get("path")
        return (f"attempted {FILE_OPS[tool]} ", scrub_text(path)) if isinstance(path, str) else None
    try:
        arguments = json.loads(row.get("arguments") or "")
    except (ValueError, RecursionError):
        return None
    if not isinstance(arguments, dict):
        return None
    ran = next((value for field in COMMAND_FIELDS
                if isinstance(value := arguments.get(field), str) and value.strip()), None)
    if ran is None:
        return None
    # The caller's own note on what the command was for, when it gave one.
    purpose = arguments.get("description")
    body = f"# {purpose}\n{ran}" if isinstance(purpose, str) and purpose.strip() else ran
    # The whole text is scrubbed before any cut, so a cut can't hide the
    # name that marks a value as secret.
    return "attempted command:\n", scrub_text(body)


def word_pattern(lexeme: str) -> re.Pattern:
    """The words an index lexeme stands for, in the original text: the same
    word start (a capital inside a camelCase name is one), so "37" isn't found
    inside a hash, and "copi" finds "copy"."""
    if lexeme.isdigit():
        return re.compile(rf"(?<![^\W_]){lexeme}(?![^\W_])")
    stem = f"{lexeme[:-1]}[iy]" if lexeme.endswith("i") else lexeme
    return re.compile(rf"(?:(?<![^\W_])|(?<=[a-z0-9])(?=[A-Z]))(?i:{stem})")


def best_window(body: str, weights: dict[str, float]) -> tuple[int, float]:
    """Start and score of the ``WINDOW_CHARS`` stretch holding the most telling words."""
    found = {lexeme: [match.start() for match in islice(word_pattern(lexeme).finditer(body), 32)]
             for lexeme in weights}
    starts = {0} | {word_start(body, max(0, at - WINDOW_LEAD_CHARS)) for hits in found.values() for at in hits}

    def score(start: int) -> float:
        return sum(weights[lexeme] for lexeme, hits in found.items()
                   if any(start <= at < start + WINDOW_CHARS for at in hits))
    best = max(sorted(starts), key=score)
    return best, score(best)


class ToolArgSource(SourceProvider):
    """Opt-in search of attempted commands and file operations."""

    source = "tool_args"
    # Bounded by WINDOW_CHARS, so the recall admits these before longer records.
    compact = True

    def __init__(self, database: RecallDatabase):
        self.database = database

    @staticmethod
    def selection(terms: list[dict]) -> dict:
        """The two candidate queries and the ranking weights for the asked words."""
        calls = terms[0]["calls"] or 0
        rare = [row["lexeme"] for row in terms if not row["frequency"]]
        common = [row for row in terms if row["frequency"]]
        pairs = [f"({a['lexeme']} & {b['lexeme']})" for a, b in combinations(common, 2)
                 if a["frequency"] * b["frequency"] * calls <= PAIR_ROWS]
        share, few = 0.0, []
        for row in common:
            if few and share + row["frequency"] > COMMON_SHARE:
                break
            share += row["frequency"]
            few.append(row["lexeme"])
        last = terms[0]["last_id"] or 0
        ids = last - (terms[0]["first_id"] or 0)
        # The part of all calls expected to hold enough matches of the common words.
        room = min(1.0, MATCHED_CALLS / (share * calls)) if share and calls > 0 else 1.0
        return {"rare": " | ".join([*rare, *pairs]),
                "common": " | ".join(few),
                "rare_after": last - int(ids * RARE_SHARE),
                "common_after": last - int(ids * room),
                "lexemes": [row["lexeme"] for row in terms],
                "weights": [-math.log(max(row["frequency"], RARE_FREQUENCY)) for row in terms]}

    async def _read(self, statement: str, params: dict) -> list[dict]:
        try:
            return await DATABASE_WORKER.run(self.database.read, statement, params, SEARCH_TIMEOUT_MS)
        except RecallError:
            raise
        except Exception as error:
            raise RecallError("source_unavailable") from error

    async def search(self, query: str, scope: RecallScope, task_ids: tuple[str, ...]) -> list[Evidence]:
        asked = [term for term in topic_terms(query) if term not in NOISE_TERMS]
        terms = await self._read(TERMS_SQL, {"terms": asked}) if asked else []
        # Lexemes go into a tsquery by name, so only plain words may.
        terms = [row for row in terms if LEXEME.fullmatch(row["lexeme"])]
        if not terms:
            return []
        selection = self.selection(terms)
        allowed = sorted(scope.allowed_bot_ids - scope.excluded_bot_ids)
        named = sorted(set(re.findall(r"[a-z0-9_-]+", query.lower())) & set(allowed))
        rows = await self._read(SEARCH_SQL, {
            **selection, "user": scope.user_id, "bots": allowed,
            "parts": [partition_id(bot) for bot in allowed], "delivery_authors": delivery_authors(scope),
            "named": named, "named_weight": NAMED_BOT_WEIGHT, "until": UNBOUNDED_WINDOW["until"],
            "matched_limit": MATCHED_CALLS, "checked_limit": CHECKED_CALLS, "read_limit": READ_CALLS,
            "argument_chars": ARGUMENT_CHARS})
        weights = dict(zip(selection["lexemes"], selection["weights"]))
        ranked = []
        shown = set()
        for row in rows:
            call = attempted_call(row)
            if call is None:
                continue
            label, body = call
            # Scored again on exactly the text that may leave: a word that
            # matched only a masked value, or is spread over a long script,
            # doesn't carry the call.
            start, score = best_window(body, weights)
            window = body[start:start + WINDOW_CHARS]
            if not score or (label, window) in shown:
                continue
            shown.add((label, window))
            score += NAMED_BOT_WEIGHT * (row.get("source_bot") in named)
            ranked.append((score, Evidence(
                self.source, row["id"], scope.bot_id, scope.user_id, label + window, start_char=start,
                truncated=len(body) > len(window), at=utc_iso(row.get("at")),
                source_bot=row.get("source_bot"), session_id=row.get("session_id"),
                display_prefix_chars=len(label))))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return EvidenceBatch(item for _, item in ranked[:MAX_SOURCE_RECORDS])
