"""The app-authored /new receipt cites only bridge-acknowledged continuity."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from llm_bawt.service.session_lifecycle.receipt import RESET_CONFIRMATION, reset_confirmation


def _ts(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def _restored(**overrides) -> dict:
    continuity = {
        "status": "restored", "summary_count": 0, "message_count": 40,
        "approx_tokens": 11034, "oldest_timestamp": _ts("2026-10-21T03:28:00"),
        "newest_timestamp": _ts("2026-10-21T21:14:00"),
    }
    return {"continuity": {**continuity, **overrides}}


@pytest.mark.parametrize("metadata", [
    None, {}, {"continuity": None}, {"continuity": "restored"},
    {"continuity": {"status": "prepared", "message_count": 40}},
    {"continuity": {"status": "failed", "message_count": 40}},
    {"continuity": {"status": "empty", "message_count": 0}},
])
def test_unacknowledged_or_absent_continuity_keeps_the_plain_confirmation(metadata):
    assert reset_confirmation(metadata) == RESET_CONFIRMATION


def test_restored_inline_history_reports_messages_without_a_zero_summary_clause():
    assert reset_confirmation(_restored()) == (
        "Session reset. Seeded 40 recent messages (~11.0k tokens), from 2026-10-21. "
        "Continuity restored."
    )


def test_restored_summaries_and_messages_report_both_buckets_and_span():
    metadata = _restored(summary_count=1, message_count=1, approx_tokens=812,
                         oldest_timestamp=_ts("2026-09-29T12:00:00"))
    assert reset_confirmation(metadata) == (
        "Session reset. Seeded 1 summary record + 1 recent message (~812 tokens), "
        "spanning 2026-09-29 → 2026-10-21. Continuity restored."
    )


def test_restored_summaries_only_and_missing_span_stay_factual():
    metadata = _restored(summary_count=3, message_count=0, approx_tokens=2100,
                         oldest_timestamp=None, newest_timestamp=None)
    assert reset_confirmation(metadata) == (
        "Session reset. Seeded 3 summary records (~2.1k tokens). Continuity restored."
    )


@pytest.mark.parametrize("counts", [
    {"summary_count": 0, "message_count": 0},
    {"summary_count": True, "message_count": "40"},
    {"summary_count": -1, "message_count": None},
])
def test_restored_record_without_countable_sources_is_not_described(counts):
    assert reset_confirmation(_restored(**counts)) == RESET_CONFIRMATION


def test_bridge_ack_and_app_receipt_share_one_formatter():
    """TASK-1750: the bridge ack and app receipt can't drift (no zero bucket)."""
    from agent_bridge.continuity import format_seed_ack

    stats = {**_restored()["continuity"], "seeded": True}
    assert format_seed_ack(stats) == reset_confirmation(_restored())
    assert format_seed_ack({"clean_start": True}) == RESET_CONFIRMATION


SKILLS = {"refs": ["agent-system", "bawthub", "llm-bawt"], "tokens": 18342, "turn_id": "t"}


def test_restored_receipt_names_injected_skills_and_their_tokens():
    metadata = {**_restored(), "reset_injected_skills": SKILLS}
    assert reset_confirmation(metadata) == (
        "Session reset. Seeded 40 recent messages (~11.0k tokens), from 2026-10-21. "
        "Injected skills: agent-system, bawthub, llm-bawt (~18.3k tokens). Continuity restored."
    )


def test_clean_reset_still_names_injected_skills():
    metadata = {"continuity": {"status": "empty"},
                "reset_injected_skills": {"refs": ["peer-review"], "tokens": 900}}
    assert reset_confirmation(metadata) == (
        "Session reset. Injected skills: peer-review (~900 tokens). Ready for a new conversation."
    )


@pytest.mark.parametrize("skills", [
    None, "agent-system", {"refs": [], "tokens": 0}, {"refs": "llm-bawt", "tokens": 5},
    {"refs": [None, ""], "tokens": 10},
])
def test_no_or_unknown_skills_add_nothing(skills):
    metadata = {**_restored(), "reset_injected_skills": skills}
    assert reset_confirmation(metadata) == reset_confirmation(_restored())
    assert reset_confirmation({"reset_injected_skills": skills}) == RESET_CONFIRMATION


def test_skills_without_a_token_count_omit_the_size():
    metadata = {"reset_injected_skills": {"refs": ["llm-bawt"], "tokens": None}}
    assert reset_confirmation(metadata) == (
        "Session reset. Injected skills: llm-bawt. Ready for a new conversation."
    )


# TASK-2892: working memory from the same render the reset turn injected.
MEMORY = {"state": "ok", "items": 3, "tokens": 412}


def test_receipt_names_working_memory_after_skills():
    metadata = {**_restored(), "reset_injected_skills": {**SKILLS, "working_memory": MEMORY}}
    assert reset_confirmation(metadata) == (
        "Session reset. Seeded 40 recent messages (~11.0k tokens), from 2026-10-21. "
        "Injected skills: agent-system, bawthub, llm-bawt (~18.3k tokens). "
        "Working memory: 3 items (~412 tokens). Continuity restored."
    )


@pytest.mark.parametrize(("memory", "clause"), [
    ({"state": "empty", "items": 0, "tokens": 40}, "Working memory: empty."),
    ({"state": "unavailable", "items": 0, "tokens": 30}, "Working memory: couldn't be loaded."),
    ({"state": "ok", "items": 1, "tokens": 1500}, "Working memory: 1 item (~1.5k tokens)."),
])
def test_working_memory_alone_is_named_without_skills(memory, clause):
    metadata = {"reset_injected_skills": {"working_memory": memory}}
    assert reset_confirmation(metadata) == f"Session reset. {clause} Ready for a new conversation."


@pytest.mark.parametrize("memory", [None, "ok", {"items": 3}, {"state": None, "items": 2}])
def test_malformed_working_memory_adds_nothing(memory):
    metadata = {"reset_injected_skills": {**SKILLS, "working_memory": memory}}
    assert reset_confirmation(metadata) == reset_confirmation({"reset_injected_skills": SKILLS})


def test_bridge_field_round_trips_working_memory_and_ack_matches():
    from agent_bridge.continuity import (
        format_seed_ack, reset_skill_tokens, reset_skills_field, reset_skills_from_field,
    )

    only_memory = {"working_memory": MEMORY}
    decoded = reset_skills_from_field(reset_skills_field(only_memory))
    assert decoded == only_memory
    assert reset_skill_tokens(decoded) == 0
    both = reset_skills_from_field(reset_skills_field({**SKILLS, "working_memory": MEMORY}))
    assert reset_skill_tokens(both) == 18342
    assert format_seed_ack({"clean_start": True}, decoded) == reset_confirmation(
        {"reset_injected_skills": only_memory})


def test_fresh_facts_merge_skills_and_working_memory():
    from types import SimpleNamespace

    from llm_bawt.service.system_prompt_pin import fresh_injected_skill_facts

    entry = SimpleNamespace(ref="llm-bawt", tokens=900)
    llm = SimpleNamespace(_skill_resolution=SimpleNamespace(injected=[entry]),
                          _injected_skill_refs=["llm-bawt"], _working_memory_facts=MEMORY)
    assert fresh_injected_skill_facts(SimpleNamespace(llm_bawt=llm)) == {
        "refs": ["llm-bawt"], "tokens": 900, "working_memory": MEMORY}
    llm._skill_resolution = None
    assert fresh_injected_skill_facts(SimpleNamespace(llm_bawt=llm)) == {"working_memory": MEMORY}
    llm._working_memory_facts = None
    assert fresh_injected_skill_facts(SimpleNamespace(llm_bawt=llm)) is None
