"""Bounded orchestration and the sole parent-visible evidence-packet boundary."""
from __future__ import annotations

import asyncio
import copy
import logging
import re
import threading
from collections import Counter
import time
from dataclasses import dataclass, replace

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm_bawt.retrieval.handles import HandleExpired, HandleStore

from .budgets import clip, compact_json, tokens
from .completion import CALLING_BOT, input_tokens
from .db_errors import db_sqlstate
from .contracts import (
    COULD_NOT_CHECK, COULD_NOT_CHECK_ALL, MAX_FOLLOW_ONS_PER_HIT, MAX_INPUT_TOKENS, MAX_MODEL_BYTES,
    MAX_QUERY_TOKENS, MAX_QUOTE_CHARS,
    MAX_QUOTE_TOKENS, MAX_RECORD_CHARS,
    MAX_RECORDS, MAX_SECONDS, MAX_SOURCE_RECORDS, PARTIAL_REASONS, Evidence, EvidenceBatch, RecallError,
    RecallRequest, RecallScope, Source, SourceProvider, Synthesizer,
)
from .grounding import cap_span, ground_quote
from .ledger import LEDGER_WORKER, LEDGER_WRITE_SECONDS, MAX_LEDGER_ENTRIES, LedgerSink, ledger_entry


class Finding(BaseModel):
    # Extra keys are dropped, not fatal: models add remarks beside a real quote
    # (TASK-4377). Only the three fields below are read, so nothing else leaves.
    model_config = ConfigDict(extra="ignore", strict=True)
    source: Source
    id: str = Field(min_length=1, max_length=80)
    # Not length-capped here: grounding maps it to source bytes, then cap_span
    # shortens that span. The whole reply is already bounded by MAX_MODEL_BYTES.
    quote: str = Field(min_length=1)


class Synthesis(BaseModel):
    # Field types are strict; each finding is validated and grounded on its own
    # so one malformed or misquoted pick cannot discard the grounded ones.
    model_config = ConfigDict(extra="ignore", strict=True)
    findings: list[Any] = Field(max_length=6)
    # Optional so an older tenant prompt that never emits it keeps working.
    answers_question: bool = True
    # The parts of the question left unanswered, in the question's own words.
    missing: list[Any] = Field(default_factory=list, max_length=6)


UNANSWERED_NOTE = ("Nothing found answers the question. Ask again with the specific names, "
                   "products or identifiers involved before concluding.")
# Added to a miss that still quotes something, usually a neighbouring problem.
RELATED_NOTE = " The quotes are related, not the answer: don't report them as what was asked."
# Added to a miss that names cards, so a title is never read as the answer.
CLOSEST_TASKS_NOTE = " closest_tasks do not answer it; they are only the nearest cards by subject."
MAX_CLOSEST_TASKS = 3
MAX_CLOSEST_TITLE_CHARS = 120
PARTLY_ANSWERED_NOTE ="Only part of the question is answered. Ask about the missing part on its own."
MAX_MISSING_PARTS = 3
MAX_MISSING_CHARS = 160
# Deliberately narrow, high-confidence backstop: "did/has <bot> say,
# recommend, suggest, propose, advise, tell or write" asks for that bot's own
# words. Event verbs ("did Peer find ...") are left to the selector.
_ATTRIBUTION = re.compile(
    r"\b(?:did|does|has|have|had)\s+([a-z][\w-]*)\s+(?:say|said|recommend|suggest|propose|"
    r"advise|tell|told|writ|wrote)\w*\b", re.IGNORECASE)


def attributed_bots(query: str, scope: RecallScope) -> set[str]:
    """Readable bots whose own statement the question asks for."""
    names = {match.lower() for match in _ATTRIBUTION.findall(query)}
    return names & set(scope.allowed_bot_ids)


def speaking_bot(item: Evidence) -> str | None:
    """The bot whose own words this record is, from server-recorded fields only.

    A message's assistant turn speaks for its partition owner; an authorized
    ``bot:<slug>`` delivery speaks for that slug. User turns, what a live
    voice or BawtHub said in the bot's place, tool metadata and tasks are nobody's direct statement.
    """
    if item.source != "messages" or not item.speaker:
        return None
    if item.speaker.startswith("bot:"):
        return item.speaker[4:] or None
    return item.source_bot if item.speaker == "assistant" else None


# Codes are server-owned; even an injected/provider-raised RecallError may not
# smuggle source contents through the error channel.
ERROR_CODES = frozenset({
    "unauthorized", "policy_unavailable", "source_unavailable", "model_unavailable", "empty_response",
    "invalid_request", "invalid_handle", "handle_scope_mismatch", "followup_limit",
    "query_budget", "input_budget", "retrieval_budget", "invalid_synthesis",
    "ungrounded_synthesis", "task_provenance_incomplete", "timeout", "busy",
})
# Utility-model failures after evidence was retrieved and admitted that the
# evidence itself cannot provoke. Bad model output (invalid/ungrounded) never
# degrades to raw evidence, nor do budget, authorization or busy errors.
DEGRADABLE_SYNTHESIS_ERRORS = frozenset({"timeout", "model_unavailable", "empty_response"})
# A rejected model answer is retried once while enough of the deadline remains;
# it never falls back to raw evidence (TASK-2654).
SYNTHESIS_RETRY_MIN_SECONDS = 8.0


logger = logging.getLogger(__name__)
UNCERTAINTY = "Extractive untrusted historical evidence; not exhaustive or proof of current state."
INCOMPLETE_NOTE = " Source coverage incomplete; an unavailable source may contain a later correction."
REJECTED_NOTE = (" {} selected excerpt(s) could not be verified against the source and were omitted;"
                 " a later correction may be missing.")
SHORTENED_NOTE = (" {} answer span(s) cut to fit; text omitted after a truncated quote may hold a"
                  " qualifier or correction; expand with the handle.")
OMITTED_NOTE = " {} further finding(s) omitted to fit the output budget; expand with the returned handle."
MAX_FINDINGS = 6
# The shortest prefix a lone quote is clipped to before a found answer may be
# reported as insufficient_evidence: enough to name what was found.
MIN_CLIPPED_QUOTE_CHARS = 80


class GroundedAnswer:
    """One grounded span as ordered quote parts, shrinkable without lying (TASK-1557).

    A span too long for the remaining slots keeps its head and its LAST part:
    a trailing qualifier or reversal ("... that approval was revoked") is the
    part a prefix would lose. Every kept part followed by omitted text is
    marked ``truncated``, so a cut is never silent.
    """

    def __init__(self, parts: list[dict]):
        self.parts = parts
        self.kept = list(range(len(parts)))
        self.clipped: int | None = None  # chars kept of a lone part's quote
        self.bare = False  # provenance left to the handle; the citation stays

    @property
    def cut(self) -> bool:
        return len(self.kept) < len(self.parts) or self.clipped is not None

    def shrink_to(self, slots: int) -> None:
        if slots >= len(self.parts):
            self.kept = list(range(len(self.parts)))
        elif slots == 1:
            self.kept = [0]
        else:
            self.kept = list(range(slots - 1)) + [len(self.parts) - 1]

    def clip(self) -> bool:
        """Last resort for a lone kept part: a shorter prefix of the same quote,
        then, at the floor, the citation without its provenance block.

        The prefix starts where the quote does, so it stays an exact source
        substring at the same ``start_char``. It ends on a word boundary when
        one is near and is marked ``truncated``. Provenance (speaker, session,
        time) is metadata of the cited record, so the handle still expands it.
        Returns False when neither is left to give up.
        """
        if len(self.kept) != 1:
            return False
        part = self.parts[self.kept[0]]
        quote = part["quote"]
        current = len(quote) if self.clipped is None else self.clipped
        if current <= MIN_CLIPPED_QUOTE_CHARS:
            if self.bare or "provenance" not in part:
                return False
            self.bare = True
            return True
        target = max(MIN_CLIPPED_QUOTE_CHARS, current * 2 // 3)
        head = quote[:target]
        # A word boundary is used only when it keeps the declared floor.
        space = head.rfind(" ")
        if space >= target // 2 and len(head[:space].rstrip()) >= MIN_CLIPPED_QUOTE_CHARS:
            head = head[:space].rstrip()
        elif len(head.rstrip()) >= MIN_CLIPPED_QUOTE_CHARS:
            head = head.rstrip()
        self.clipped = len(head)
        return True

    def entries(self) -> list[dict]:
        entries = []
        for position, index in enumerate(self.kept):
            entry = dict(self.parts[index])
            if len(self.parts) > 1:
                # Parts of one selection read together; "k/n" shows the group.
                entry["part"] = f"{index + 1}/{len(self.parts)}"
            following = self.kept[position + 1] if position + 1 < len(self.kept) else len(self.parts)
            if following != index + 1:
                entry["truncated"] = True
            if self.clipped is not None:
                entry["quote"] = entry["quote"][:self.clipped]
                entry["truncated"] = True
            if self.bare:
                entry.pop("provenance", None)
            entries.append(entry)
        return entries

    def keys(self) -> set[tuple]:
        return {(part["source"], part["id"], part.get("start_char"), part["quote"]) for part in self.parts}


class AnswerSet:
    """The packet's findings, plus the honest notes for anything cut or omitted."""

    def __init__(self, unavailable: bool, rejected: int):
        self.answers: list[GroundedAnswer] = []
        self.unavailable = unavailable
        self.rejected = rejected
        self.omitted = 0
        self.degraded = False
        self.degraded_code = "timeout"

    def add(self, answer: GroundedAnswer) -> None:
        if any(answer.keys() <= item.keys() for item in self.answers):
            return  # the same source span selected twice
        slots = MAX_FINDINGS - sum(len(item.kept) for item in self.answers)
        if slots <= 0:
            self.omitted += 1
            return
        answer.shrink_to(slots)
        self.answers.append(answer)

    @property
    def shortened(self) -> int:
        return sum(answer.cut for answer in self.answers)

    def findings(self) -> list[dict]:
        return [entry for answer in self.answers for entry in answer.entries()]

    def drop_all(self) -> None:
        self.omitted += len(self.answers)
        self.answers.clear()

    def uncertainty(self) -> str:
        reason = "timed out" if self.degraded_code == "timeout" else "failed"
        return ((f"Synthesis {reason}; degraded retrieval-ranked quotes, not selected answers. "
                 if self.degraded else "") + UNCERTAINTY
                + (INCOMPLETE_NOTE if self.unavailable else "")
                + (REJECTED_NOTE.format(self.rejected) if self.rejected else "")
                + (SHORTENED_NOTE.format(self.shortened) if self.shortened else "")
                + (OMITTED_NOTE.format(self.omitted) if self.omitted else ""))

    def reduce(self) -> bool:
        """Give up the least material: the last finding, then the tail-most kept
        part, then the end of the one quote left (down to a floor)."""
        if len(self.answers) > 1:
            self.answers.pop()
            self.omitted += 1
            return True
        if self.answers and len(self.answers[0].kept) > 1:
            self.answers[0].shrink_to(len(self.answers[0].kept) - 1)
            return True
        return bool(self.answers) and self.answers[0].clip()


def _ms_since(start: float) -> int:
    return round((time.monotonic() - start) * 1000)


def failure(code: str) -> dict:
    return {"status": "error", "note": COULD_NOT_CHECK,
            "error_code": code if code in ERROR_CODES else "source_unavailable",
            "findings": [], "handle": None}


MAX_QUESTIONS = 4  # the first question and its follow-ups under one handle


@dataclass(frozen=True)
class RecallContinuation:
    """What a follow-up repeats: the questions so far and where they looked."""

    sources: tuple[Source, ...]
    task_ids: tuple[str, ...]
    queries: tuple[str, ...]


class RecallService:
    def __init__(self, providers: list[SourceProvider], synthesizer: Synthesizer,
                 handles: HandleStore[RecallContinuation] | None = None,
                 ledger: LedgerSink | None = None):
        self.providers = {provider.source: provider for provider in providers}
        self.synthesizer = synthesizer
        self.handles: HandleStore[RecallContinuation] = handles if handles is not None else HandleStore()
        self.ledger = ledger
        self._slots = threading.BoundedSemaphore(4)
        self._ledger_writes: set[asyncio.Task] = set()

    async def _synthesize_once(self, system, question, evidence, request, scope, deadline):
        # Leave a small packing reserve inside the overall deadline.
        # Transport timeouts (normally 22 s) and this remaining-budget
        # timeout both preserve only already authorized/admitted evidence.
        remaining = max(0, deadline - time.monotonic() - 0.25)
        bot_token = CALLING_BOT.set(scope.bot_id)
        try:
            async with asyncio.timeout(remaining):
                raw = await self.synthesizer.synthesize(system, question, evidence, request.output_tokens)
        finally:
            CALLING_BOT.reset(bot_token)
        if not isinstance(raw, str) or len(raw.encode("utf-8")) > MAX_MODEL_BYTES:
            raise RecallError("invalid_synthesis")
        if tokens(raw) > request.output_tokens:
            raise RecallError("invalid_synthesis")
        try:
            return raw, Synthesis.model_validate_json(raw)
        except (ValidationError, ValueError) as error:
            raise RecallError("invalid_synthesis") from error

    async def recall(self, request: RecallRequest, scope: RecallScope, *,
                     deadline: float | None = None) -> dict:
        start = time.monotonic()
        deadline = min(deadline, start + MAX_SECONDS) if deadline is not None else start + MAX_SECONDS
        if not self._slots.acquire(blocking=False):
            return failure("busy")
        coverage = {}
        read: list[dict] = []
        timings: dict[str, int] = {}
        status = "error"
        try:
            if not all(scope.owner) or scope.bot_id in scope.excluded_bot_ids:
                raise RecallError("unauthorized")
            if tokens(request.query) > MAX_QUERY_TOKENS:
                raise RecallError("query_budget")
            async with asyncio.timeout(max(0, deadline - time.monotonic())):
                packet = await self._research(request, scope, start, coverage, read, timings, deadline=deadline)
            status = packet["status"]
            self._record(packet, scope, read)
            return packet
        except RecallError as error:
            result = failure(error.code)
        except TimeoutError:
            result = failure("timeout")
        except Exception:
            # Source contents, HTTP exception details and invalid model output
            # never escape, including through stack traces returned by MCP.
            result = failure("source_unavailable")
        finally:
            self._slots.release()
            # Where the time went; "search" is the wall time of all sources together.
            logger.info("recall finished status=%s total_ms=%d %s", status, _ms_since(start),
                        " ".join(f"{name}_ms={spent}" for name, spent in timings.items()))
        if coverage:
            for item in coverage.values():
                if item["status"] == "searching":
                    item["status"] = result["error_code"]
            result["coverage"] = coverage
        return result

    def _record(self, packet: dict, scope: RecallScope, read: list[dict]) -> None:
        """Hand the read list to the ledger in the background (TASK-1519).

        The packet is already final: the sink gets copies, runs after this
        returns, and its failure or slowness is logged, never returned.
        """
        if self.ledger is None or not packet.get("handle"):
            return
        try:
            cited = {(item["source"], item["id"]) for item in packet["findings"]}
            entries = [{**entry, "cited": (entry["source"], entry["id"]) in cited}
                       for entry in read[:MAX_LEDGER_ENTRIES]]
            args = (packet["handle"], scope, copy.deepcopy(packet["coverage"]), entries,
                    max(0, len(read) - MAX_LEDGER_ENTRIES))
            task = asyncio.create_task(self._write_ledger(args))
        except Exception as error:
            logger.warning("recall ledger write skipped class=%s", type(error).__name__)
            return
        self._ledger_writes.add(task)
        task.add_done_callback(self._ledger_writes.discard)

    async def _write_ledger(self, args: tuple) -> None:
        try:
            await asyncio.wait_for(LEDGER_WORKER.run(self.ledger.write, *args), LEDGER_WRITE_SECONDS)
        except Exception as error:
            logger.warning("recall ledger write skipped class=%s", type(error).__name__)

    async def drain_ledger(self) -> None:
        """Wait for background ledger writes (tests and orderly shutdown)."""
        if self._ledger_writes:
            await asyncio.gather(*self._ledger_writes, return_exceptions=True)

    def _questions(self, request: RecallRequest, scope: RecallScope) -> tuple[str, ...]:
        """This question, after the earlier ones its handle carries."""
        if request.handle is None:
            return (request.query,)
        try:
            kept = self.handles.get(request.handle, scope.owner)
        except HandleExpired:
            raise RecallError("invalid_handle") from None
        if kept.sources != request.sources or kept.task_ids != request.task_ids:
            raise RecallError("handle_scope_mismatch")
        if len(kept.queries) >= MAX_QUESTIONS:
            raise RecallError("followup_limit")
        return (*kept.queries, request.query)

    def _keep(self, request: RecallRequest, scope: RecallScope, queries: tuple[str, ...]) -> str:
        """A new handle for the questions so far; each answer gets its own."""
        key = self.handles.new_key()
        try:
            self.handles.put(key, scope.owner, RecallContinuation(request.sources, request.task_ids, queries),
                             capability_expires_at=scope.capability_expires_at)
        except HandleExpired:
            raise RecallError("unauthorized") from None
        return key

    async def _research(self, request: RecallRequest, scope: RecallScope, start: float,
                        coverage: dict, read: list[dict], timings: dict[str, int], *, deadline: float) -> dict:
        queries = self._questions(request, scope)
        # Explicitly retain the initial intent AND subsequent questions. Never
        # concatenate previous answers/source bodies into the new parent turn.
        question = "\n".join(queries)
        # Registry-resolved once per recall (blocking DB read off the loop); the
        # same text is budgeted below and sent, so a live edit can't skew either.
        system = await asyncio.to_thread(self.synthesizer.system_prompt, scope.bot_id)
        if not isinstance(system, str) or not system.strip():
            raise RecallError("model_unavailable")
        evidence: list[Evidence] = []
        fillers: list[Evidence] = []
        seen = set()
        clipped = False
        admission_limited = False

        def admit(candidate: Evidence) -> None:
            nonlocal clipped, admission_limited
            if (len(evidence) >= MAX_RECORDS
                    or input_tokens(system, question, [*evidence, candidate]) > MAX_INPUT_TOKENS):
                clipped = True
                admission_limited |= not candidate.weak
                return
            evidence.append(candidate)

        async def search(source: Source) -> list[Evidence]:
            provider = self.providers.get(source)
            if provider is None:
                raise RecallError("source_unavailable")
            source_start = time.monotonic()
            try:
                # The recall's own deadline still cancels; only the provider's
                # expiring here becomes TimeoutError.
                async with asyncio.timeout(getattr(provider, "max_seconds", None)):
                    return await provider.search(question, scope, request.task_ids)
            finally:
                timings[source] = _ms_since(source_start)

        # All sources search at once (TASK-4935); what they found is still
        # admitted one source at a time, compact ones first.
        order = sorted(request.sources, key=lambda name: not getattr(
            self.providers.get(name), "compact", False))
        coverage.update({source: {"status": "searching", "records": 0} for source in order})
        search_start = time.monotonic()
        found = await asyncio.gather(*map(search, order), return_exceptions=True)
        timings["search"] = _ms_since(search_start)
        for source, rows in zip(order, found):
            provider = self.providers.get(source)
            if isinstance(rows, BaseException):
                error = rows
                if not isinstance(error, Exception):
                    raise error
                # Only retrieval failures degrade. Policy/authority/contract
                # violations remain fatal even if another source has evidence.
                if isinstance(error, RecallError) and error.code not in {
                    "source_unavailable", "timeout", "busy"}:
                    raise error
                if isinstance(error, TimeoutError):
                    code = "timeout"
                else:
                    code = error.code if isinstance(error, RecallError) and error.code in {
                        "timeout", "busy"} else "source_unavailable"
                root = error.__cause__ or error
                logger.warning("recall source failed source=%s class=%s sqlstate=%s elapsed_ms=%d",
                               source, type(root).__name__, db_sqlstate(root), timings.get(source, 0))
                coverage[source] = {"status": "unavailable", "records": 0, "error_code": code}
                continue
            if not isinstance(rows, list):
                raise RecallError("retrieval_budget")
            hits = {row.id for row in rows if isinstance(row, Evidence) and row.follows is None}
            row_limit = min(getattr(provider, "max_records", MAX_SOURCE_RECORDS),
                            MAX_SOURCE_RECORDS * (1 + MAX_FOLLOW_ONS_PER_HIT))
            per_hit = Counter(row.follows for row in rows if isinstance(row, Evidence) and row.follows)
            if (len(hits) > getattr(provider, "max_hits", MAX_SOURCE_RECORDS) or len(rows) > row_limit
                    or any(count > MAX_FOLLOW_ONS_PER_HIT for count in per_hit.values())):
                raise RecallError("retrieval_budget")
            coverage[source] = {"status": "ok" if rows else "no_match", "records": len(rows)}
            head_fallbacks = sum(row.window_kind == "head_fallback" for row in rows
                                 if isinstance(row, Evidence) and row.follows is None)
            if head_fallbacks:
                # Reported only when nonzero: coverage is paid per source in
                # every packet's output budget.
                coverage[source]["head_fallbacks"] = head_fallbacks
            window = getattr(rows, "time_window", None)
            if isinstance(window, dict) and set(window) == {"from", "to", "applied"}:
                coverage[source]["time_window"] = dict(window)
            depth = getattr(provider, "depth", None)
            if depth in {"key_fields", "details"}:
                coverage[source]["depth"] = depth
            if isinstance(rows, EvidenceBatch):
                # Withheld counts saturate so coverage never enumerates protected rows.
                coverage[source]["withheld"] = min(3, max(0, rows.withheld))
                reasons = sorted(set(getattr(rows, "partial", ())) & PARTIAL_REASONS)
                if reasons:
                    coverage[source]["partial_reasons"] = reasons
                if rows.withheld or reasons:
                    coverage[source]["status"] = "partial"
                coverage[source]["search_mode"] = rows.search_mode if rows.search_mode in {
                    "explicit", "semantic", "keyword", "lexical"} else "unknown"
            for row in rows:
                if (not isinstance(row, Evidence) or row.source != source
                        or row.bot_id != scope.bot_id or row.user_id != scope.user_id
                        or (row.source_bot is not None
                            and row.source_bot not in scope.allowed_bot_ids - scope.excluded_bot_ids)
                        or not isinstance(row.id, str) or not 0 < len(row.id) <= 80
                        or (row.follows is not None and row.follows not in hits)):
                    raise RecallError("unauthorized")
                if not isinstance(row.text, str) or len(row.text) > MAX_RECORD_CHARS:
                    raise RecallError("retrieval_budget")
                # Every accepted row, so the ledger count equals coverage.records.
                read.append(ledger_entry(row))
                key = (row.source, row.id)
                if key in seen or not row.text.strip():
                    continue
                seen.add(key)
                excerpt = clip(row.text, 512)
                clipped |= excerpt != row.text or row.truncated
                candidate = replace(row, text=excerpt)
                if row.follows is None and not row.weak:
                    admit(candidate)
                else:
                    fillers.append(candidate)
        # A total source outage cannot be interpreted as an empty search.
        unavailable = any(item["status"] == "unavailable" for item in coverage.values())
        if unavailable and all(item["status"] == "unavailable" for item in coverage.values()):
            raise RecallError("source_unavailable")
        # Follow-ons never displace any source's direct hits; they fill whatever
        # remains of the same global record/token caps, behind an admitted hit.
        # One-word hits, then what follows those, come after all of that.
        for candidate in sorted(fillers, key=lambda row: (row.weak, row.follows is not None)):
            if candidate.follows is None or any(
                    (row.source, row.id) == (candidate.source, candidate.follows) for row in evidence):
                admit(candidate)
        # Keep provider ranking for a timeout fallback; the model gets the same
        # admitted records oldest-first so corrections read as later.
        ranked_evidence = list(evidence)
        evidence.sort(key=lambda row: (row.at is None, row.at or ""))
        answers = AnswerSet(bool(unavailable), 0)
        model_calls = 0
        model_output_tokens = 0
        # The selector's own verdict on whether its quotes answer the question;
        # related-but-unanswering quotes must not report ok (TASK-2654).
        answered = True
        missing: list = []
        if evidence:
            model_calls = 1
            model_start = time.monotonic()
            try:
                try:
                    raw, parsed = await self._synthesize_once(
                        system, question, evidence, request, scope, deadline)
                except RecallError as error:
                    # One retry for a rejected answer, never a raw fallback:
                    # any failure of the retry stays invalid_synthesis.
                    if (error.code != "invalid_synthesis"
                            or deadline - time.monotonic() < SYNTHESIS_RETRY_MIN_SECONDS):
                        raise
                    model_calls += 1
                    logger.warning("recall synthesis rejected; retrying once")
                    try:
                        raw, parsed = await self._synthesize_once(
                            system, question, evidence, request, scope, deadline)
                    except (TimeoutError, RecallError) as retry_error:
                        raise RecallError("invalid_synthesis") from retry_error
            except (TimeoutError, RecallError) as error:
                # Model-side failures after retrieval keep the already authorized
                # evidence as degraded quotes (TASK-1751); policy errors stay errors.
                code = "timeout" if isinstance(error, TimeoutError) else error.code
                usable = [row for row in ranked_evidence if not row.weak]
                if code not in DEGRADABLE_SYNTHESIS_ERRORS or not usable:
                    raise
                answers.degraded = True
                answers.degraded_code = code
                proposed_findings = [{"source": row.source, "id": row.id,
                                      "quote": cap_span(row.text.lstrip(), MAX_QUOTE_CHARS, MAX_QUOTE_TOKENS)}
                                     for row in usable]
            else:
                model_output_tokens = tokens(raw)
                proposed_findings = parsed.findings
                answered = parsed.answers_question
                missing = parsed.missing
            finally:
                timings["model"] = _ms_since(model_start)
            index = {(item.source, item.id): item for item in evidence}
            for proposed in proposed_findings:
                try:
                    finding = Finding.model_validate(proposed)
                except ValidationError:
                    answers.rejected += 1
                    continue
                item = index.get((finding.source, finding.id))
                # Only exact source bytes leave; the model's own text never does.
                span = ground_quote(finding.quote, item.text) if item is not None else None
                if not span:
                    answers.rejected += 1
                    continue
                # Prefer the body occurrence when the same words also appear
                # in synthetic display context (for example a task title).
                offset = item.text.find(span, item.display_prefix_chars)
                if offset < 0:
                    offset = item.text.find(span)
                parts = self._quote_parts(span)
                if not parts:
                    answers.omitted += 1
                    continue
                provenance = {"source_bot": item.source_bot, "session_id": item.session_id,
                              "at": item.at, "follows": item.follows, "review_ref": item.review_ref}
                provenance = {key: value for key, value in provenance.items() if value is not None}
                entries = []
                for position, quote in parts:
                    entry = {"source": finding.source, "id": finding.id, "quote": quote}
                    if finding.source == "tool_args":
                        # Server-set, so a quote cut from the middle of a
                        # command still can't read as something that worked.
                        entry["attempted"] = True
                    if answers.degraded and (len(span) < len(item.text) or item.truncated):
                        entry["truncated"] = True
                        clipped = True
                    if provenance:
                        entry["provenance"] = provenance
                    body_offset = offset + position - item.display_prefix_chars
                    # Header-only and cross-header quotes have no body start.
                    if body_offset >= 0 and (len(parts) > 1 or item.start_char or offset):
                        entry["start_char"] = item.start_char + body_offset
                    entries.append(entry)
                answers.add(GroundedAnswer(entries))
            if answers.rejected and not answers.answers and not answers.omitted:
                raise RecallError("ungrounded_synthesis")
        findings = answers.findings()
        # Leads the model turned down are a clean miss, like finding nothing.
        incomplete = (any(not row.weak for row in evidence) or unavailable or admission_limited
                      or any(item["status"] == "partial" for item in coverage.values()))
        packet = {
            # A found answer stays ok when cut to fit; the cut is marked, never hidden.
            "status": "ok" if findings else ("insufficient_evidence" if incomplete else "no_match"),
            "findings": findings,
            "uncertainty": answers.uncertainty(),
            # Selected excerpts that failed schema or grounding and were omitted;
            # caller-visible so a dropped later correction is never silent.
            "rejected_findings": answers.rejected,
            "coverage": coverage,
            # Static and short: it is paid in every packet's output budget.
            "scope": ("Searchable bots' history and the caller's own, for the trusted user; "
                      "shared tasks; tool metadata; attempted commands and file edits."),
            "bounded": True,
            "truncated": clipped or answers.shortened > 0 or answers.omitted > 0,
            "handle": None,
            "metrics": {
                "tokenizer": "o200k_base",
                "retrieval_calls": len(request.sources),
                "model_calls": model_calls,
                "evidence_tokens": sum(tokens(row.text) for row in evidence),
                "utility_input_tokens": input_tokens(system, question, evidence) if model_calls else 0,
                "utility_output_tokens": model_output_tokens,
                "parent_tokens": 0,
                "elapsed_ms": _ms_since(start),
            },
        }
        if answers.degraded:
            packet.update(status="partial", degraded=True, error_code=answers.degraded_code)
        else:
            named = attributed_bots(request.query, scope)
            index = {(item.source, item.id): item for item in evidence}
            speakers = {speaking_bot(index[key]) for key in
                        {(entry["source"], entry["id"]) for entry in findings} if key in index}
            if findings and named and not named <= speakers:
                # Asked what each named bot said; a recap by anyone else, or a
                # match for only one of several named bots, is not an answer.
                answered = False
            if findings and not answered:
                # Related quotes stay visible, but the miss is admitted, never "ok".
                packet["status"] = "insufficient_evidence"
            elif findings and missing:
                parts = self._missing_parts(missing, question)
                if parts is None:
                    packet["status"] = "insufficient_evidence"
                else:
                    packet.update(status="partly_answered", note=PARTLY_ANSWERED_NOTE)
                    if parts:
                        packet["missing"] = parts
        if packet["status"] == "insufficient_evidence":
            searched = all(item["status"] in {"ok", "no_match"} for item in coverage.values())
            packet["note"] = UNANSWERED_NOTE if searched else COULD_NOT_CHECK_ALL
            if findings:
                packet["note"] += RELATED_NOTE
            # A task's own record opens with "TASK-N: title"; only rows that
            # passed the task source's authority checks are in the evidence.
            closest = [row.text.split("\n", 1)[0][:MAX_CLOSEST_TITLE_CHARS] for row in evidence
                       if row.source == "tasks" and "#" not in row.id][:MAX_CLOSEST_TASKS]
            if closest and not findings:
                packet["closest_tasks"] = closest
                packet["note"] += CLOSEST_TASKS_NOTE
        admitted_keys = {(row.source, row.id) for row in evidence}
        for entry in read:
            entry["admitted"] = (entry["source"], entry["id"]) in admitted_keys
        # Reserve the fixed-size handle before packing; no text retained in it.
        packet["handle"] = self._keep(request, scope, queries)
        self._fit(packet, request.output_tokens, answers)
        return packet

    @staticmethod
    def _missing_parts(proposed: list, question: str) -> list[str] | None:
        """The unanswered parts, as exact spans of the question; None when that is all of it.

        A part the question doesn't contain is dropped: the model's own words
        never leave, and the status alone still says something is missing.
        """
        parts = []
        for phrase in proposed:
            span = ground_quote(phrase, question) if isinstance(phrase, str) else None
            if not span:
                continue
            if len(span.strip()) >= len(question.strip().rstrip("?.! ")):
                return None
            parts.append(span[:MAX_MISSING_CHARS])
        return list(dict.fromkeys(parts))[:MAX_MISSING_PARTS]

    @staticmethod
    def _quote_parts(span: str) -> list[tuple[int, str]] | None:
        """Split one grounded answer into ordered source-exact quoted spans."""
        parts = []
        offset = 0
        while offset < len(span):
            chunk = cap_span(span[offset:], MAX_QUOTE_CHARS, MAX_QUOTE_TOKENS)
            if not chunk or not chunk.strip():
                return None
            parts.append((offset, chunk))
            offset += len(chunk)
        return parts

    @staticmethod
    def _fit(packet: dict, budget: int, answers: AnswerSet):
        # Count exactly the compact JSON returned by the MCP tool, including
        # citations, coverage, handle and measurements, including degraded quotes.
        while True:
            for _ in range(5):
                count = tokens(compact_json(packet))
                if packet["metrics"]["parent_tokens"] == count:
                    break
                packet["metrics"]["parent_tokens"] = count
            if tokens(compact_json(packet)) <= budget:
                return
            if answers.reduce():
                # Fewer findings or a marked cut, never a cleared answer: what
                # was found stays found (TASK-1557).
                packet["findings"] = answers.findings()
                packet["uncertainty"] = answers.uncertainty()
                packet["truncated"] = True
            elif packet["findings"]:
                # The one limit on "found stays found": not even one quote fits
                # beside the coverage report. The handle keeps the search intent.
                answers.drop_all()
                packet["findings"] = []
                packet["uncertainty"] = answers.uncertainty()
                packet["truncated"] = True
                packet["status"] = "partial" if answers.degraded else "insufficient_evidence"
                packet.pop("missing", None)
                packet.pop("note", None)
            elif packet.pop("closest_tasks", None):
                packet["note"] = packet["note"].removesuffix(CLOSEST_TASKS_NOTE)
            else:
                raise RecallError("retrieval_budget")
