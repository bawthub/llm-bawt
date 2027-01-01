"""Stale pinned prompt helpers (TASK-1771); the trigger is in test_cache_expired_session.py."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from llm_bawt.service.scheduled_prompts.stale import PREAMBLE, changed_sections, public_view, settled

NOW = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)
PROMPT = "intro\n## Rules\nnever release\n### Skill: git\nuse worktrees\n"


def test_changed_sections_names_only_what_differs():
    edited = PROMPT.replace("never release", "release via ops cards")
    assert changed_sections(PROMPT, edited) == ["Rules"]
    assert changed_sections(PROMPT, PROMPT) == []
    assert changed_sections(PROMPT, PROMPT + "## New\nx\n") == ["New"]
    assert changed_sections(PROMPT, PROMPT.replace("### Skill: git\nuse worktrees\n", "")) == ["Skill: git"]
    assert changed_sections(PROMPT, "other intro" + PROMPT[5:]) == [PREAMBLE]
    # Names only: no section content leaks into the marker.
    assert "release via ops cards" not in json.dumps(changed_sections(PROMPT, edited))


def marker(minutes_ago, **extra):
    stamp = (NOW - timedelta(minutes=minutes_ago)).isoformat()
    return {"since": stamp, "changed_at": stamp, "rendered_sha256": "b", "pinned_sha256": "a",
            "sections": ["Rules"], **extra}


def test_settled_waits_for_the_last_change():
    assert settled(marker(11), now=NOW, settle_minutes=10)
    assert not settled(marker(9), now=NOW, settle_minutes=10)
    assert settled(json.dumps(marker(11)), now=NOW, settle_minutes=10)
    assert not settled(None, now=NOW, settle_minutes=0)
    assert not settled({"sections": []}, now=NOW, settle_minutes=0)
    assert public_view(marker(1)) == {"since": marker(1)["since"], "changed_at": marker(1)["changed_at"],
                                      "sections": ["Rules"]}
    assert public_view({}) is None


def test_legacy_memory_marker_is_hidden_but_real_or_mixed_markers_are_not():
    memory = marker(20, sections=["Working Memory"])
    assert public_view(memory) is None
    assert not settled(json.dumps(memory), now=NOW, settle_minutes=10)
    for edits in (marker(20, sections=["Rules", "Working Memory"]),
                  {**memory, "comparison": "instructions"}):
        assert public_view(edits)["sections"] == edits["sections"]
        assert settled(edits, now=NOW, settle_minutes=10)
