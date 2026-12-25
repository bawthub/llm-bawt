"""TASK-2999: older full messages fill the raw cap before summaries."""

from types import SimpleNamespace

from llm_bawt.models.message import Message
from llm_bawt.service.history_seed import binding_limit
from llm_bawt.memory.history import HistoryManager
from tests.context_rows import context_rows
from tests.setting_doubles import settings_reader


class _Client:
    console = SimpleNamespace(print=lambda *a, **k: None)


class _Backend:
    def __init__(self, sources: dict):
        self.sources = sources
        self.reads: list[str] = []

    def get_messages_for_summary(self, summary_id):
        self.reads.append(summary_id)
        return list(self.sources.get(summary_id, []))


def _history(settings: dict, backend) -> HistoryManager:
    config = SimpleNamespace(HISTORY_FILE=None, SYSTEM_MESSAGE="system", MAX_CONTEXT_MESSAGES=0)
    hm = HistoryManager(
        client=_Client(), config=config, bot_id="sample",
        settings_getter=settings_reader(settings),
    )
    hm._db_backend = backend
    return hm


def _session(tag: str, start: float, n: int = 4):
    return [
        Message("user" if i % 2 == 0 else "assistant", f"{tag} message {i}", timestamp=start + i)
        for i in range(n)
    ]


def _pool():
    # Three summarized sessions (A oldest), then unsummarized raw.
    sources = {"sA": _session("A", 10), "sB": _session("B", 20), "sC": _session("C", 30)}
    summaries = [
        Message("summary", f"summary {k}", timestamp=t, db_id=f"s{k}")
        for k, t in (("A", 14.0), ("B", 24.0), ("C", 34.0))
    ]
    raw = _session("R", 40)
    return sources, summaries + raw


def test_room_under_raw_cap_swaps_newest_summaries_for_their_messages():
    sources, pool = _pool()
    backend = _Backend(sources)
    hm = _history({"history_tokens": 60, "summary_count": 5}, backend)
    hm.messages = pool

    context = context_rows(hm, max_tokens=10_000, delivery="seed")

    summaries = [m.content for m in context if m.role == "summary"]
    raw = [m.content for m in context if m.role in ("user", "assistant")]
    # C (and maybe B) expand; the oldest left summarized is A; no overlap.
    assert all("summary C" not in s for s in summaries)
    assert any(r.startswith("C message") for r in raw)
    for s in summaries:
        tag = s.split("summary ")[-1][0]
        assert not any(r.startswith(f"{tag} message") for r in raw)
    # Raw stays chronological and ends with the unsummarized rows.
    assert raw[-1] == "R message 3"
    assert hm.last_assembly["expanded_summaries"] >= 1


def test_no_room_keeps_summaries_and_reads_nothing():
    sources, pool = _pool()
    backend = _Backend(sources)
    hm = _history({"history_tokens": 5, "summary_count": 5}, backend)
    hm.messages = pool

    context = context_rows(hm, max_tokens=10_000, delivery="seed")

    assert len([m for m in context if m.role == "summary"]) == 3
    assert backend.reads == []
    assert binding_limit(hm.last_assembly) == "raw_cap"


def test_everything_fits_reports_history():
    sources, pool = _pool()
    hm = _history({"history_tokens": 100_000, "summary_count": 5}, _Backend(sources))
    hm.messages = pool

    context = context_rows(hm, max_tokens=200_000, delivery="seed")

    assert not [m for m in context if m.role == "summary"]
    assert len([m for m in context if m.role in ("user", "assistant")]) == 16
    assert binding_limit(hm.last_assembly) == "history"


def test_summary_only_scope_never_expands():
    sources, pool = _pool()
    backend = _Backend(sources)
    hm = _history({"history_tokens": 100_000, "summary_count": 5}, backend)
    hm.messages = pool

    context_rows(hm, max_tokens=200_000, delivery="seed", include_history=False)

    assert backend.reads == []


def test_binding_limit_summary_count():
    assert binding_limit({"summaries_available": 9, "summaries_included": 5, "summary_count": 5}) == "summary_count"
    assert binding_limit({"summaries_available": 9, "summaries_included": 2, "summary_count": 5}) == "budget"
    assert binding_limit(None) is None
