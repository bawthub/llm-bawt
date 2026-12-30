"""Recall message retrieval on real SQL in a private PostgreSQL cluster (TASK-1210).

Shapes come from two live misses:
* a stale "Messages + summaries" answer outranked the operator's term-free
  correction and the terse confirmation that followed it (R2 follow-ons, R1);
* Caid's deliveries in the caller's own history carried the answer but were
  excluded by authorship (A1), and identifier terms were dropped.

Run: pytest -m integration tests/test_isolated_recall_pg.py
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import time
import uuid

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.memory.postgresql import ensure_bot_partitions
from llm_bawt.recall.contracts import (
    MAX_FOLLOW_ONS_PER_HIT, MAX_SOURCE_RECORDS, RECENCY_HALF_WEIGHT_DAYS, RecallScope,
)
from llm_bawt.retrieval.query import any_of, topic_terms
from llm_bawt.recall.postgres import MessageSource, RecallDatabase
from llm_bawt.utils import db
from tests.pg_isolation import require_test_db_config
from tests.test_ranked_search_pg import assert_no_stored_vector, result_columns
from tests.test_isolated_recall_sources import AL_REPLY, NICK_ASK

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

USER = "operator"
DAY = 86400.0
STALE = "Done. The idle context reset job continuity setting now uses **Messages + summaries**."
CORRECTION = "No summaries. I said message history"
CONFIRMATION = ("Fixed it, sorry about that. It is now **Messages only**, the reset carries "
                "`continuity: inline` and nothing else changes for this one.")
# Keep the neutral name below the five longest query terms used by the strong tier.
QUESTION = "What continuity setting did Sam ask for on the idle context reset job, and what did I set it to?"


@pytest.fixture(scope="module")
def engine(private_app_pg):
    engine = create_engine(db.build_postgres_url(require_test_db_config()))
    try:
        yield engine
    finally:
        engine.dispose()


class Rig:
    def __init__(self, engine):
        self.engine = engine
        self.bot = f"recall{uuid.uuid4().hex[:12]}"
        self.session = str(uuid.uuid4())
        self.now = time.time()
        with engine.begin() as conn:
            ensure_bot_partitions(conn, self.bot)
        self.add_session(self.session)

    def add_session(self, session_id, *, bot=None, user=USER, status="active"):
        with self.engine.begin() as conn:
            conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, status) VALUES (:id, :bot, :user, :status)"),
                         {"id": session_id, "bot": bot or self.bot, "user": user, "status": status})
        return session_id

    def add(self, content, *, at, role="assistant", author=None, author_type=None,
            session=None, partition=None, message_id=None):
        if author is None:
            author, author_type = (USER, "user") if role == "user" else (self.bot, "bot")
        message_id = message_id or str(uuid.uuid4())
        partition = partition or self.bot
        with self.engine.begin() as conn:
            ensure_bot_partitions(conn, partition)
            conn.execute(text("""
                INSERT INTO messages (bot_id, id, role, content, timestamp, session_id,
                                      author_entity_type, author_entity_id)
                VALUES (:partition, :id, :role, :content, :at, :session, :type, :author)
            """), {"partition": partition, "id": message_id, "role": role, "content": content,
                   "at": at, "session": session or self.session, "type": author_type, "author": author})
        return message_id

    def recall(self, query, *, allowed=frozenset({"peer"}), excluded=frozenset({"protected"})):
        scope = RecallScope(self.bot, USER, self.session, excluded, allowed | {self.bot} | excluded)
        return asyncio.run(MessageSource(RecallDatabase(self.engine)).search(query, scope, ()))


@pytest.fixture
def rig(engine):
    return Rig(engine)


def thread_with_dense_competitors(rig):
    """Five dense older hits outrank the stale answer; the confirmation ranks below six."""
    other = rig.add_session(str(uuid.uuid4()), status="archived")
    dense = "Idle context reset job: continuity setting for the idle context reset job, Sam asked."
    for hours in range(5):
        rig.add(dense, at=rig.now - DAY - hours * 3600, session=other)
    base = rig.now - 600
    rig.add("Update the setting to enforce consistent msg history continuity", at=base - 30, role="user")
    stale = rig.add(STALE, at=base)
    # A protected bot's delivery inside the caller's own session, between the
    # stale answer and the correction: never admitted, never consumes a slot.
    protected = rig.add("idle context reset job continuity setting summaries", at=base + 5,
                        role="user", author="protected", author_type="bot")
    correction = rig.add(CORRECTION, at=base + 15, role="user")
    confirmation = rig.add(CONFIRMATION, at=base + 28)
    return stale, protected, correction, confirmation


def test_term_free_correction_and_confirmation_follow_the_stale_hit(rig):
    stale, protected, correction, confirmation = thread_with_dense_competitors(rig)
    rows = rig.recall(QUESTION)
    by_id = {row.id: row for row in rows}

    hits = [row for row in rows if row.follows is None]
    assert len(hits) == MAX_SOURCE_RECORDS
    assert by_id[stale].follows is None
    # Neither later message is a direct hit; expansion is what reaches them.
    assert by_id[correction].follows == stale
    assert by_id[confirmation].follows == stale
    assert protected not in by_id
    # Follow-ons sit right after their hit, in conversation order.
    ids = [row.id for row in rows]
    assert ids[ids.index(stale) + 1: ids.index(stale) + 3] == [correction, confirmation]
    assert by_id[correction].speaker == "user" and by_id[confirmation].speaker == "assistant"
    assert by_id[stale].at < by_id[correction].at < by_id[confirmation].at
    assert by_id[stale].at.endswith("Z") and len(by_id[stale].at) == len("2026-10-21T10:33:37.000000Z")
    assert len(rows) <= MAX_SOURCE_RECORDS * (1 + MAX_FOLLOW_ONS_PER_HIT)


def test_recall_never_returns_the_stored_vector(rig):
    """content_tsv drives the match and rank only; no recall row carries it (TASK-1323)."""
    stale, *_rest = thread_with_dense_competitors(rig)
    with result_columns(rig.engine) as columns:
        rows = rig.recall(QUESTION)
    assert stale in {row.id for row in rows}
    assert_no_stored_vector(columns)


def test_follow_ons_never_cross_sessions_bots_users_or_window(rig):
    base = rig.now - 3600
    hit = rig.add("deploy checklist for the frontend release", at=base)
    rig.add("other session reply", at=base + 1, session=rig.add_session(str(uuid.uuid4()), status="archived"))
    rig.add("other user's session reply", at=base + 2,
            session=rig.add_session(str(uuid.uuid4()), user="someone-else"))
    rig.add("another bot's partition, same session id", at=base + 3, partition=f"other{uuid.uuid4().hex[:8]}")
    rig.add("allowed peer, unrelated session", at=base + 4, role="user", author="peer", author_type="bot",
            session=rig.add_session(str(uuid.uuid4()), status="archived"))
    rig.add("unknown bot delivery in my session", at=base + 5, role="user", author="stranger", author_type="bot")
    rig.add("too late to be the same exchange", at=base + 3600)
    rows = rig.recall("frontend deploy checklist")
    assert [row.id for row in rows] == [hit]


def test_hit_that_is_also_a_follow_on_is_quoted_once_as_a_hit(rig):
    first = rig.add("continuity is messages plus summaries", at=rig.now - 100)
    second = rig.add("continuity is messages only", at=rig.now - 90)
    rows = rig.recall("continuity")
    assert sorted(row.id for row in rows) == sorted([first, second])
    assert all(row.follows is None for row in rows)


def test_recency_lifts_the_terse_newer_statement_over_an_older_dense_one(rig):
    """52f101ef shape at equal coverage: a terse statement now vs a denser one weeks ago."""
    assert RECENCY_HALF_WEIGHT_DAYS == 14.0
    old = rig.add("Continuity setting: continuity uses messages and summaries for continuity.",
                  at=rig.now - 30 * DAY)
    new = rig.add("Continuity setting is now messages only.", at=rig.now - 60)
    with rig.engine.connect() as conn:
        raw = dict(conn.execute(text("""
            SELECT id, ts_rank(to_tsvector('english', content), to_tsquery('english', :q))
            FROM messages WHERE bot_id = :bot
        """), {"q": any_of(topic_terms("continuity setting")), "bot": rig.bot}).all())
    assert raw[old] > raw[new]  # without recency the stale dense row wins
    assert [row.id for row in rig.recall("continuity setting")] == [new, old]


LOGIN_QUESTION = ("What happened when Sam ran gizmoctl auth login openai-codex in March, "
                     "and what was the error?")


def test_coverage_outranks_recency_for_an_old_exact_answer(rig):
    """Live miss: a 225-day-old exact answer lost to today's 1-2 generic-word matches."""
    march = rig.add("Ran `gizmoctl auth login openai-codex` and it failed with: error: unknown "
                    "command 'auth'. The login subcommand moved.", at=rig.now - 225 * DAY)
    recent = [rig.add(text_, at=rig.now - 60 * (i + 1)) for i, text_ in enumerate([
        "Sam, that error is gone now.",
        "What happened with the deploy? Sam asked about it.",
        "The error in the log was a timeout.",
        "Sam ran the migration in March.",
        "Nothing happened after the restart.",
        "Error budget is fine.",
        "Sam said the error happened twice.",
    ])]
    rows = rig.recall(LOGIN_QUESTION)
    assert rows[0].id == march
    assert set(row.id for row in rows) - {march} <= set(recent)
    # Recency still decides between answers in the same coverage bucket (both
    # 7/10 lexemes, the newer one terser): newest first.
    newer = rig.add("Ran gizmoctl auth login openai-codex: error, unknown command.",
                    at=rig.now - 3 * DAY)
    assert [row.id for row in rig.recall(LOGIN_QUESTION)][:2] == [newer, march]


def test_named_date_reaches_the_answer_that_recency_buries(rig):
    """TASK-1558 replay miss: the clone path from a named day lost to newer asks."""
    when = rig.now - 60 * DAY
    stamp = datetime.fromtimestamp(when, UTC)
    answer = rig.add("Vex cloned the community repo to local path /tmp/atc.", at=when)
    newer = {rig.add(f"Where is the Vex AltTab community clone local path? ({i})",
                     at=rig.now - 60 * (i + 1)) for i in range(8)}
    question = "Vex AltTab community clone local path"
    assert answer not in [row.id for row in rig.recall(question)]
    rows = rig.recall(f"{question} {stamp:%B} {stamp.day} {stamp.year}")
    assert rows[0].id == answer
    assert not newer & {row.id for row in rows}
    assert rows.time_window["applied"] is True


def test_since_a_dated_month_keeps_the_later_correction(rig):
    """Review B1: "since <Month YYYY>" runs to now, so an in-month hit can't hide a later fix."""
    when = rig.now - 200 * DAY
    stamp = datetime.fromtimestamp(when, UTC)
    original = rig.add("Deployment target changed to the blue cluster.", at=when)
    correction = rig.add("Correction: the deployment target changed back to the green cluster.",
                         at=rig.now - 30 * DAY)
    rows = rig.recall(f"what deployment target changed since {stamp:%B} {stamp.year}")
    assert {original, correction} <= {row.id for row in rows}
    assert rows.time_window["applied"] is True


@pytest.mark.parametrize("shape", ["from {a} to {b}", "after {a} and before {b}"])
def test_a_closed_date_range_keeps_newer_matches_out(rig, shape):
    """Review B2: an explicit end date bounds the range, so recent matches can't crowd the answer."""
    when = rig.now - 60 * DAY

    def spoken(at: float) -> str:
        stamp = datetime.fromtimestamp(at, UTC)
        return f"{stamp:%B} {stamp.day} {stamp.year}"

    answer = rig.add("Deployment change: rollout target moved to the blue cluster.", at=when)
    newer = {rig.add(f"Deployment change: rollout target moved to the blue cluster ({i}).",
                     at=rig.now - 60 * (i + 1)) for i in range(8)}
    bounds = shape.format(a=spoken(when - 3 * DAY), b=spoken(when + 3 * DAY))
    rows = rig.recall(f"deployment change rollout target {bounds}")
    assert rows[0].id == answer
    assert not newer & {row.id for row in rows}
    assert rows.time_window["applied"] is True


def test_literal_receipt_beats_new_generic_history_and_keeps_provenance(rig):
    receipt = rig.add("TASK-1144 app recreate 8ee7d89 succeeded; live health checks passed.",
                      at=rig.now - 80 * DAY)
    for i in range(120):
        rig.add("The app is healthy after a routine check.", at=rig.now - i * 10)
    rows = rig.recall("What was the exact tip and live health result for TASK-1144 app recreate 8ee7d89?")
    assert rows and rows[0].id == receipt
    assert rows[0].source_bot == rig.bot and rows[0].session_id == rig.session
    assert "health checks passed" in rows[0].text


def test_public_cross_bot_recall_is_positive_scoped_with_canonical_authors(rig):
    public = f"public{uuid.uuid4().hex[:10]}"
    excluded = f"excluded{uuid.uuid4().hex[:10]}"
    public_session = rig.add_session(str(uuid.uuid4()), bot=public)
    excluded_session = rig.add_session(str(uuid.uuid4()), bot=excluded)
    different_user = rig.add_session(str(uuid.uuid4()), bot=public, user="other-user")
    body = "TASK-1144 app recreate 8ee7d89; live health checks passed."
    good = rig.add(body, at=rig.now - 40, partition=public, session=public_session,
                   author=public, author_type="bot")
    denied = rig.add(body, at=rig.now - 30, partition=excluded, session=excluded_session,
                     author=excluded, author_type="bot")
    other = rig.add(body, at=rig.now - 20, partition=public, session=different_user,
                    author=public, author_type="bot")
    imported = rig.add(body, at=rig.now - 10, partition=public, session=public_session,
                       author="unknown", author_type="bot")
    rows = rig.recall("TASK-1144 app recreate 8ee7d89", allowed=frozenset({public}),
                      excluded=frozenset({excluded}))
    assert [row.id for row in rows] == [good]
    assert rows[0].source_bot == public and rows[0].session_id == public_session
    assert {denied, other, imported}.isdisjoint(row.id for row in rows)
    # A policy change is reflected on the next request, including follow-ups.
    assert not rig.recall("TASK-1144 app recreate 8ee7d89", allowed=frozenset(),
                          excluded=frozenset({public, excluded}))


def test_nonliteral_identifier_does_not_degrade_to_generic_old_fragment(rig):
    rig.add("TASK-975 was an old unrelated app health check.", at=rig.now - 10)
    assert not rig.recall("Who owns HomeBotBand WIP?")


def test_missing_literal_does_not_waive_lexical_floor_for_loose_tier(rig):
    rig.add("The app was healthy yesterday after a routine check.", at=rig.now - 10)
    assert not rig.recall("What happened to HomeBotBand yesterday?")


@pytest.mark.parametrize("weak_literal", ["e.g.", "i.e.", "3:30"])
def test_prose_abbreviation_and_clock_do_not_override_lexical_evidence(rig, weak_literal):
    unrelated = rig.add(f"Use a smaller model, {weak_literal} haiku, for unrelated chores.",
                        at=rig.now - 5)
    relevant = rig.add("Deploy order: app first, then workers; that was our decision.",
                       at=rig.now - DAY)
    rows = rig.recall(f"What did we decide about the deploy order, {weak_literal} app first?")
    assert rows and rows[0].id == relevant
    assert unrelated not in {row.id for row in rows if not row.weak}


def test_broad_single_word_hit_is_not_presented_as_a_relevant_answer(rig):
    """It is marked weak; the service never quotes a weak hit on its own."""
    lead = rig.add("The budget was adjusted in an unrelated initiative.", at=rig.now - 10)
    rows = rig.recall("What were the migration findings and owners of the handshake budget?")
    assert [(row.id, row.weak) for row in rows] == [(lead, True)]


ALLERGY_QUESTION = "sister visit baking dessert food preferences allergies dietary restrictions"


def test_a_one_word_hit_and_its_correction_are_kept_as_leads(rig):
    lead = rig.add("My sister can't have walnuts.", at=rig.now - 5 * DAY, role="user")
    correction = rig.add("Pecans, I mean.", at=rig.now - 5 * DAY + 30, role="user")
    rows = rig.recall(ALLERGY_QUESTION)
    assert [(row.id, row.follows, row.weak) for row in rows] == [(lead, None, True), (correction, lead, True)]


def test_one_word_hits_rank_last_and_never_take_a_better_hits_slot(rig):
    for n in range(20):
        rig.add("My sister called.", at=rig.now - n)
    good = [rig.add(f"Dessert idea {n}: lemon tart, her food preferences allow it.", at=rig.now - (n + 2) * DAY)
            for n in range(MAX_SOURCE_RECORDS - 1)]
    hits = [row for row in rig.recall(ALLERGY_QUESTION) if row.follows is None]
    assert {row.id for row in hits[:-1]} == set(good) and not any(row.weak for row in hits[:-1])
    assert len(hits) == MAX_SOURCE_RECORDS and hits[-1].weak


def test_a_one_word_hit_that_continues_a_better_hit_stays_with_it(rig):
    """Its own follow-on goes with it: no row may continue a hit that isn't returned."""
    good = rig.add("Dessert for the visit: baking a tart.", at=rig.now - DAY, role="user")
    both = rig.add("My sister said yes.", at=rig.now - DAY + 10, role="user")
    rig.add("Good.", at=rig.now - DAY + 20)
    rig.add("Noted.", at=rig.now - DAY + 30)
    rows = rig.recall(ALLERGY_QUESTION)
    assert (rows[0].id, rows[1].id, rows[1].follows, rows[1].weak) == (good, both, good, False)
    hits = {row.id for row in rows if row.follows is None}
    assert all(row.follows in hits for row in rows if row.follows)


def test_a_one_word_hit_in_the_period_does_not_hide_a_better_one_outside_it(rig):
    stamp = datetime.fromtimestamp(rig.now - 40 * DAY, UTC)
    lead = rig.add("The rollout was loud.", at=stamp.timestamp())
    question = f"rollout target region choice {stamp:%B} {stamp.day}"
    rows = rig.recall(question)
    assert [row.id for row in rows] == [lead] and rows.time_window["applied"] is True
    better = rig.add("The rollout target region is the north one.", at=rig.now - 5 * DAY)
    rows = rig.recall(question)
    assert rows[0].id == better and rows.time_window["applied"] is False


@pytest.mark.parametrize("query", [
    "What were the five blockers B1-B5 in peer's r9 review?",
    "What were the five blockers in peer's r9 review?",
])
def test_review_blockers_reach_old_authorized_delivery_past_newer_summaries(rig, query):
    """A review number and numbered blocker list should find the actual review."""
    older = rig.now - 3 * DAY
    answer = rig.add("Message from bot 'peer': TASK-42 DESIGN r9: REQUEST_CHANGES. "
                     "Five blockers: B1 old deltas replay, B2 compaction loses metadata, "
                     "B3 archived caches stay warm, B4 scrubbed pins need recovery, "
                     "B5 session updates invert lock order.", at=older, role="user",
                     author="peer", author_type="bot")
    unrelated = rig.add("MDv2 review B1-B5: unrelated rendering findings.", at=rig.now - 30)
    for n in range(110):
        rig.add("The peer r9 review had five blockers; investigating TASK-42. "
                "This is a recap without their text.", at=rig.now - n * 2 - 31)
    rows = rig.recall(query)
    assert rows and rows[0].id == answer
    # Recaps may fill the slots behind the review (TASK-3741). The unrelated
    # list is never a match itself, only context after the newest recap.
    assert unrelated not in {row.id for row in rows if row.follows is None}
    assert rows[0].source_bot == rig.bot and rows[0].speaker == "bot:peer"
    assert "B5 session updates invert lock order" in rows[0].text


def test_review_focus_keeps_explicit_task_identity_before_candidate_cap(rig):
    """Another task's same-number reviews cannot suppress the named task."""
    answer = rig.add("Message from bot 'peer': TASK-42 r9 review. "
                     "B1 replay, B2 compaction, B3 cache, B4 pins, B5 lock order.",
                     at=rig.now - 3 * DAY, role="user", author="peer", author_type="bot")
    for n in range(110):
        rig.add("Message from bot 'peer': TASK-99 r9 review. "
                "B1 retry, B2 auth, B3 state, B4 tokens, B5 expiry.",
                at=rig.now - n * 2, role="user", author="peer", author_type="bot")
    rows = rig.recall("What were the five blockers B1-B5 in peer's TASK-42 r9 review?")
    assert rows and rows[0].id == answer
    assert all("TASK-99" not in row.text for row in rows)


def test_task_scope_answer_survives_exact_id_candidate_cap(rig):
    """A relevant old task choice must not lose to recent generic task mentions."""
    answer = rig.add("Message from bot 'peer': TASK-42 r10 is ready. "
                     "Working memory scope is B plus notice; the next turn prompts a re-read.",
                     at=rig.now - 3 * DAY, role="user", author="peer", author_type="bot")
    for n in range(120):
        rig.add("TASK-42 working memory work remains under review.", at=rig.now - n * 3)
    query = "What scope did the operator choose for TASK-42 working memory: B, B plus notice, or C?"
    rows = rig.recall(query)
    assert answer in {row.id for row in rows[:6]}
    assert "scope is B plus notice" in next(row.text for row in rows if row.id == answer)


def test_exact_literals_match_literally_in_one_pass(rig):
    """Regex metacharacters in a literal match themselves, never any character."""
    answer = rig.add("Shipped v0.1.141 with the install.sh asset.", at=rig.now - 5 * DAY)
    decoy = rig.add("Shipped v0x1y141 with the installXsh asset.", at=rig.now - 60)
    either = rig.add("Only install.sh changed in that one.", at=rig.now - 2 * DAY)
    rows = rig.recall("Which release shipped v0.1.141 and install.sh?")
    assert [row.id for row in rows][:1] == [answer]
    assert decoy not in {row.id for row in rows}
    rows = rig.recall("Was v0.1.999 or install.sh mentioned?")
    assert {row.id for row in rows} == {answer, either}


def test_a_year_does_not_limit_the_search_to_messages_that_write_it(rig):
    """TASK-4512: with nothing in the named period, the topic still finds its answer."""
    answer = rig.add("We put the calendar sync on hold until the provider fixes sign-in.", at=rig.now - 3 * DAY)
    rig.add("Copyright 2021, all rights reserved.", at=rig.now - 60)
    for when in ("November 16 2021", "2021-11-16", "2021"):
        rows = rig.recall(f"Why was the calendar sync put on hold in {when}?")
        assert rows and rows[0].id == answer, when


def test_exact_topic_miss_falls_back_to_authorized_identifier(rig):
    answer = rig.add("TASK-42 was completed and verified.", at=rig.now - 3 * DAY)
    rows = rig.recall("What did TASK-42 decide about scope and notice?")
    assert [row.id for row in rows] == [answer]


def test_review_reference_is_omitted_if_one_excerpt_mentions_two_reviews():
    from llm_bawt.recall.postgres import review_ref
    assert review_ref("r8 B5 was revised by r9 B5") is None
    assert review_ref("r9 B5 was complete") == "r9"
    assert review_ref("Review r9 confirmed the result") == "r9"
    assert review_ref("Cloudflare R2 bucket") is None
    assert review_ref("R2 storage") is None


def test_fresh_recap_does_not_hide_the_named_bots_older_original(rig):
    """TASK-2654 live miss: today's recap repeated the five longest question
    words, so the strong tier matched only it and the broad tier never ran.
    The original, written by the named bot weeks earlier, never says its own
    name or "audit"/"recommendation"."""
    public = f"auditor{uuid.uuid4().hex[:8]}"
    session = rig.add_session(str(uuid.uuid4()), bot=public)
    originals = [rig.add(body, at=rig.now - 70 * DAY + i * 60, partition=public, session=session,
                         author=public, author_type="bot") for i, body in enumerate([
        "The gateway is not a carrier-compatible fiber terminal; keep the provider ONT.",
        "Use one of the gateway's SFP+ ports as WAN with a multigig module for the fiber plan.",
    ])]
    recap = rig.add(f"{public} audited the network: the fiber plan recommendation was an SFP+ "
                    "module on the gateway; full audit recommendation summary.", at=rig.now - 60)
    question = f"Fiber plan and gateway SFP+ module recommendation from {public}'s network audit"
    rows = rig.recall(question, allowed=frozenset({public}))
    hits = [row.id for row in rows if row.follows is None]
    assert recap in hits
    assert set(originals) <= set(hits)


def test_many_strong_recaps_do_not_spend_the_broad_pool(rig):
    """Review B2: 100 high-rank recaps with every strong term must not fill the
    broad tier's candidate cap and hide a differently worded original."""
    public = f"auditor{uuid.uuid4().hex[:8]}"
    session = rig.add_session(str(uuid.uuid4()), bot=public)
    original = rig.add("Use the gateway's SFP+ port as WAN with a multigig module on the fiber plan.",
                       at=rig.now - 70 * DAY, partition=public, session=session,
                       author=public, author_type="bot")
    # Every strong term (the five longest), none of the original's other words.
    for i in range(100):
        rig.add(f"{public} network recommendation: gateway module ({i}).", at=rig.now - 3600 - i)
    question = f"Fiber plan and gateway SFP+ module recommendation from {public}'s network audit"
    rows = rig.recall(question, allowed=frozenset({public}))
    assert original in [row.id for row in rows if row.follows is None]


def test_naming_a_bot_does_not_admit_its_one_word_replies(rig):
    """Review B1: authorship ranks admitted answers; it never waives coverage."""
    # Letters only: a digit-bearing name would be searched as an exact literal.
    public = "orchid" + "".join(chr(97 + int(c, 16) % 26) for c in uuid.uuid4().hex[:8])
    session = rig.add_session(str(uuid.uuid4()), bot=public)
    answer = rig.add("Dashboard exports now write CSV nightly.", at=rig.now - 5 * DAY)
    noise = {rig.add(f"Raised the dashboard brightness a notch ({i}).", at=rig.now - 60 * (i + 1),
                     partition=public, session=session, author=public, author_type="bot")
             for i in range(6)}
    rows = rig.recall(f"{public} dashboard exports", allowed=frozenset({public}))
    assert rows[0].id == answer and not rows[0].weak
    assert not noise & {row.id for row in rows if not row.weak}


def literal_peer(rig):
    # Letters only: a digit-bearing name would be searched as an exact literal.
    peer = "maple" + "".join(chr(97 + int(c, 16) % 26) for c in uuid.uuid4().hex[:8])
    return peer, rig.add_session(str(uuid.uuid4()), bot=peer)


@pytest.mark.parametrize("copies", [1, 8, 110])
def test_messages_repeating_the_question_do_not_hide_the_answer(rig, copies):
    """TASK-3741 live miss: only the operator's own question held every literal;
    the named bot's answer lacked "64k" and was never read."""
    peer, session = literal_peer(rig)
    question = (f"What did {peer} say about increasing context for acme-27b (num_ctx, acme-coder-256k), "
                "and what error happened around 64k tokens?")
    answer = rig.add("Set num_ctx on acme-27b, or pull acme-coder-256k, which has it built in.",
                     at=rig.now - 3600, partition=peer, session=session, author=peer, author_type="bot")
    asked = {rig.add(question, at=rig.now - 60 - i, role="user") for i in range(copies)}
    hits = [row.id for row in rig.recall(question, allowed=frozenset({peer})) if row.follows is None]
    assert hits[0] in asked and answer in hits


def test_named_bot_leads_equal_partial_literal_matches(rig):
    peer, session = literal_peer(rig)
    body = "The num_ctx change for acme-27b is ready."
    answer = rig.add(body, at=rig.now - 5 * DAY, partition=peer, session=session,
                     author=peer, author_type="bot")
    for i in range(110):
        rig.add(body, at=rig.now - i)
    rows = rig.recall(f"What did {peer} say about num_ctx for acme-27b at 64k?", allowed=frozenset({peer}))
    assert rows[0].id == answer


def test_word_matches_fill_slots_the_literals_leave(rig):
    literal = rig.add("num_ctx was mentioned once.", at=rig.now - 60)
    words = rig.add("Raise the context window for the local model to stop the token error.",
                    at=rig.now - 2 * DAY)
    rows = rig.recall("Which num_ctx context window stops the local model token error?")
    assert [row.id for row in rows if row.follows is None] == [literal, words]


def test_private_caller_reads_its_own_history_and_no_other_partition(rig):
    """TASK-2654: the private self-scope from owner_scope, end to end in SQL."""
    peer = f"peer{uuid.uuid4().hex[:8]}"
    peer_session = rig.add_session(str(uuid.uuid4()), bot=peer)
    own = rig.add("The greenhouse sensor moved to the north shelf.", at=rig.now - 3 * DAY)
    rig.add("The greenhouse sensor moved to the south shelf.", at=rig.now - 60,
            partition=peer, session=peer_session, author=peer, author_type="bot")
    delivered = rig.add("Greenhouse sensor shelf update from a peer.", at=rig.now - 30,
                        role="user", author=peer, author_type="bot")
    rows = rig.recall("greenhouse sensor shelf", allowed=frozenset(), excluded=frozenset({peer}))
    assert [row.id for row in rows if row.follows is None] == [own]
    assert delivered not in [row.id for row in rows]


def test_received_deliveries_follow_the_current_allowed_policy(rig):
    query = "What did Caid say about the maintenance_model and query_bounded for TASK-1210?"
    body = "TASK-1210: maintenance_model stays unset; query_bounded caps the read."
    peer = rig.add(body, at=rig.now - 50, role="user", author="peer", author_type="bot")
    protected = rig.add(body, at=rig.now - 40, role="user", author="protected", author_type="bot")
    stranger = rig.add(body, at=rig.now - 30, role="user", author="stranger", author_type="bot")
    # A peer-authored assistant row is an import, not a delivery the caller received.
    imported = rig.add(body, at=rig.now - 20, role="assistant", author="peer", author_type="bot")
    rows = rig.recall(query)
    assert [row.id for row in rows] == [peer]
    assert rows[0].speaker == "bot:peer"
    # Policy is read now: once peer is excluded, its old deliveries disappear.
    assert rig.recall(query, allowed=frozenset(), excluded=frozenset({"peer", "protected"})) == []
    assert {protected, stranger, imported}.isdisjoint(row.id for row in rig.recall(query))


@pytest.mark.parametrize("content,query", [
    (AL_REPLY, "steer"), (NICK_ASK, "hardcoded"),
    ("lead in " + "z" * 300 + "needle tail", "needle"),
    ("short needle", "needle"), ("no literal hit here", "absent"),
    ("x" * 30 + " " + "y" * 45 + "needle", "needle"),
])
def test_sql_window_matches_python_twin_and_opens_on_word_start(engine, content, query):
    from llm_bawt.recall.contracts import MAX_RECORD_CHARS
    from llm_bawt.recall.excerpts import excerpt_window, sql_window, terms_for
    columns, lateral = sql_window("m.content")
    with engine.connect() as conn:
        row = conn.execute(text(
            f"SELECT {columns} FROM (SELECT CAST(:content AS text) AS content) m {lateral}"
        ), {"content": content, "phrase": query.lower(), "terms": terms_for(query),
            "chars": MAX_RECORD_CHARS}).mappings().one()
    excerpt, start, _, kind = excerpt_window(content, query)
    # Window parity only: the twins' `truncated` flags already differ (SQL compares
    # total length to the window size; Python also counts a skipped head).
    assert (row["excerpt"], row["start_char"], row["window_kind"]) == (excerpt, start, kind)


def test_a_private_sessions_leftover_message_is_never_recalled(rig):
    """TASK-3968: rows an older version saved are not history."""
    session = rig.add_session(str(uuid.uuid4()), status="archived")
    hidden = rig.add("zebracorn migration plan", at=rig.now - 60, session=session)
    assert hidden in {row.id for row in rig.recall("zebracorn migration plan")}
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE sessions SET is_private = TRUE WHERE id = :id"), {"id": session})
    assert hidden not in {row.id for row in rig.recall("zebracorn migration plan")}


def test_a_live_voices_lines_are_quoted_as_the_live_voice(rig):
    heard, said = (f"lv-{uuid.uuid4().hex}" for _ in range(2))
    rig.add("When does the zanzibar ferry leave?", at=rig.now - 60, role="user", message_id=heard)
    rig.add("The zanzibar ferry leaves at nine.", at=rig.now - 50, message_id=said)
    aloud = f"lv-own-{uuid.uuid4().hex[:28]}"  # the app's Narrator, in the bot's voice (TASK-4751)
    rig.add("The zanzibar ferry is at nine.", at=rig.now - 40, message_id=aloud)
    speakers = {row.id: row.speaker for row in rig.recall("zanzibar ferry")}
    assert speakers == {heard: "user_to_live_voice", said: "live_voice", aloud: "narrator"}
