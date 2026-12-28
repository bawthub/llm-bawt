"""Recall's typed public contracts and non-negotiable resource ceilings."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from llm_bawt.task_refs import task_ref

Source = Literal["messages", "tasks", "task_details", "tool_evidence", "tool_args"]
# Shared tasks are searched by default (key fields only); their reviews and
# step outputs (task_details) are opt-in, as are tool metadata and attempted
# commands and file operations (tool_args) (TASK-1557, TASK-3877).
DEFAULT_SOURCES: tuple[Source, ...] = ("messages", "tasks")
TASK_SOURCES = frozenset({"tasks", "task_details"})
# Fixed reasons a source's coverage is partial beyond withheld records.
PARTIAL_REASONS = frozenset({"reviews_truncated", "reviews_unavailable"})
MAX_RECORDS = 24
MAX_SOURCE_RECORDS = 6
# Message ranking/expansion policy (TASK-1210), kept together on purpose.
# R1: hits order by query coverage first: the share of the query's distinct
# lexemes a message contains, rounded UP into this many buckets so near-equal
# coverage ties (7/10 and 6/10 share the top-but-one bucket). A message that
# matches one or two generic words never outranks one that matches most of the
# question, however old. Within a bucket, one recency term divides the
# full-text rank (rank halves at this age), so the newer of two equally
# relevant statements wins.
COVERAGE_BUCKETS = 4
RECENCY_HALF_WEIGHT_DAYS = 14.0
# R2: a hit may carry its next turns in the same caller session (a correction
# can share no query terms). Follow-ons are admitted only after every source's
# direct hits and still count against MAX_RECORDS / MAX_INPUT_TOKENS.
MAX_FOLLOW_ONS_PER_HIT = 2
FOLLOW_ON_WINDOW_SECONDS = 1800
MAX_RECORD_CHARS = 2400
# Returned quote caps; an over-long grounded pick is shortened to a prefix, not dropped.
MAX_QUOTE_CHARS = 400
MAX_QUOTE_TOKENS = 100
MAX_INPUT_TOKENS = 6000
MAX_QUERY_TOKENS = 256
MAX_MODEL_BYTES = 16_384
MAX_SECONDS = 30.0


class RecallError(Exception):
    """Only a fixed code, never exception/provider/source text, reaches callers."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


# Wire detail of /v1/llm/recall-complete when the model answered with no text,
# so the synthesizer reports `empty_response`, not `model_unavailable` (TASK-1795).
EMPTY_COMPLETION_DETAIL = "recall_empty_completion"

# Every failed history lookup says this. A bare error code beside an empty list
# read as "checked, nothing there", even about allergies (TASK-4377).
_AFTER_FAILURE = ("Never say you checked or found nothing. Unless another try works, tell the user you "
                  "couldn't check, and ask them about anything important your answer depends on.")
COULD_NOT_CHECK = ("COULD NOT CHECK: this lookup failed, so what is on record is unknown. "
                   + _AFTER_FAILURE)
COULD_NOT_CHECK_ALL = ("COULD NOT CHECK everything: part of the history could not be searched (see "
                       "coverage), so what is on record is unknown. " + _AFTER_FAILURE)

# The evidence selector's reply, for providers that can enforce a JSON schema.
# Mirrors ``Synthesis`` and ``Finding`` in service.py, which still check it.
SYNTHESIS_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    # In writing order: naming both problems first keeps the verdict from
    # accepting a neighbouring one (TASK-4522). The service reads neither.
    "required": ["findings", "asked_about", "evidence_about", "answers_question", "missing"],
    "properties": {
        "findings": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["source", "id", "quote"],
            "properties": {name: {"type": "string"} for name in ("source", "id", "quote")}}},
        "asked_about": {"type": "string"},
        "evidence_about": {"type": "string"},
        "answers_question": {"type": "boolean"},
        "missing": {"type": "array", "items": {"type": "string"}},
    },
}


class RecallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    query: str = Field(min_length=1, max_length=1000)
    sources: tuple[Source, ...] = DEFAULT_SOURCES
    task_ids: tuple[str, ...] = Field(default=(), max_length=3)
    handle: str | None = Field(default=None, max_length=64)
    output_tokens: int = Field(default=1000, ge=400, le=1600, strict=True)

    @model_validator(mode="before")
    @classmethod
    def plain_question(cls, value: Any) -> Any:
        # Deferred-discovery callers can call before loading the schema and
        # pass the question itself; keeps the published schema unchanged
        # (TASK-2654).
        return {"query": value} if isinstance(value, str) else value

    @field_validator("handle", mode="before")
    @classmethod
    def blank_handle(cls, value: Any) -> Any:
        # A blank handle from a client that fills every field means "none".
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("query")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()

    @field_validator("sources")
    @classmethod
    def valid_sources(cls, value: tuple[Source, ...]) -> tuple[Source, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("select one or more distinct sources")
        return value

    @field_validator("task_ids")
    @classmethod
    def valid_tasks(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        refs = tuple(task_ref(ref) for ref in value)
        if None in refs:
            raise ValueError("invalid task reference")
        return tuple(dict.fromkeys(refs))

    @model_validator(mode="after")
    def task_scope(self):
        if self.task_ids and not TASK_SOURCES & set(self.sources):
            object.__setattr__(self, "sources", (*self.sources, "tasks"))
        return self


@dataclass(frozen=True)
class RecallScope:
    bot_id: str
    user_id: str
    session_id: str
    excluded_bot_ids: frozenset[str] = frozenset()
    # Read from the current DB policy, not caller/model supplied.
    allowed_bot_ids: frozenset[str] = frozenset()
    capability_expires_at: float | None = None

    @property
    def owner(self) -> tuple[str, str, str]:
        return self.bot_id, self.user_id, self.session_id


@dataclass(frozen=True)
class Evidence:
    source: Source
    id: str
    bot_id: str
    user_id: str
    text: str
    start_char: int = 0
    truncated: bool = False
    window_kind: str = "matched"
    # Server-owned provenance so the model can order and supersede statements.
    # `at` is UTC ISO-8601 (`...Z`); `speaker` is the stored
    # role or author (`live_voice` for a call's live voice), never model text.
    at: str | None = None
    speaker: str | None = None
    # Id of the direct hit this record continues; None for a direct hit.
    follows: str | None = None
    # Shares one word with a longer question (or continues such a hit). A lead
    # for the model to judge, never quoted without its verdict (TASK-4463).
    weak: bool = False
    # These identify the authorized source row, not the recipient/owner above.
    # Never derive a review reference from model output: it must occur in the
    # original, authorized message excerpt.
    source_bot: str | None = None
    session_id: str | None = None
    review_ref: str | None = None
    # Server-built display context preceding the source-body window. It is
    # visible to synthesis but never part of the body's character coordinates.
    display_prefix_chars: int = 0


class EvidenceBatch(list[Evidence]):
    """List-compatible source result with bounded, non-identifying coverage."""

    def __init__(self, values=(), *, withheld: int = 0, search_mode: str = "lexical"):
        super().__init__(values)
        self.withheld = withheld
        self.search_mode = search_mode
        # Codes from PARTIAL_REASONS: searched, but not everything was readable.
        self.partial: set[str] = set()


class WindowedEvidence(list[Evidence]):
    """Message hits for a dated question, with the period that was searched.

    ``time_window`` is ``{"from", "to", "applied"}``: ISO dates of the padded
    period, and whether hits came from inside it (False: nothing matched in
    the period, so the whole history was searched instead).
    """

    def __init__(self, values=(), time_window: dict | None = None):
        super().__init__(values)
        self.time_window = time_window


class SourceProvider(ABC):
    source: Source
    # Direct hits a source may return, and its rows in all: only follow-ons may
    # take a source past its hits.
    max_hits: int = MAX_SOURCE_RECORDS
    max_records: int = MAX_SOURCE_RECORDS
    # Own search deadline, inside the recall's MAX_SECONDS: a slow source is
    # reported unavailable (timeout) and the other sources' evidence is kept.
    # None: bounded only by the recall deadline.
    max_seconds: float | None = None
    # Every record is short: searched before the other sources, whose long
    # records would otherwise fill the input budget first.
    compact: bool = False

    @abstractmethod
    async def search(self, query: str, scope: RecallScope, task_ids: tuple[str, ...]) -> list[Evidence]:
        """Return at most ``max_hits`` provenance-checked hits (plus declared follow-ons)."""


class Synthesizer(ABC):
    @abstractmethod
    def system_prompt(self, bot_id: str) -> str:
        """Resolve the live instructions once per recall (prompt registry; never hardcoded).

        The service budgets evidence against exactly this text and passes it
        back to ``synthesize``, so what is counted is what is sent.
        """

    @abstractmethod
    async def synthesize(self, system: str, query: str, evidence: list[Evidence],
                         output_tokens: int) -> str:
        """Return JSON {findings:[{source,id,quote}]}; no tools or side effects."""
