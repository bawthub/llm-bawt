"""Skill listing overrides on the Claude CLI --settings value (TASK-3280)."""
from __future__ import annotations

import json

from agent_bridge.skill_selection import (
    CLAUDE_BUNDLED_SKILLS,
    ManagedSelection,
    claude_skill_settings,
)


def _deny(disabled: tuple[str, ...]) -> ManagedSelection:
    return ManagedSelection(("bawthub",), "a" * 64, disabled)


def _overrides(value: str | None) -> dict:
    return json.loads(value)["skillOverrides"]


def test_bundled_skills_are_listed_by_name_only() -> None:
    overrides = _overrides(claude_skill_settings(None, None))
    assert overrides == {name: "name-only" for name in CLAUDE_BUNDLED_SKILLS}
    assert overrides == _overrides(claude_skill_settings(
        ManagedSelection(("bawthub",), "a" * 64), None))


def test_disables_become_off_and_the_file_is_kept(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"hooks": {"x": 1}, "skillOverrides": {"dataviz": "on"}}))
    value = json.loads(claude_skill_settings(_deny(("murmur", "loop")), str(path)))
    assert value["hooks"] == {"x": 1}
    overrides = value["skillOverrides"]
    assert overrides["dataviz"] == "on"  # the file's own choice wins
    assert overrides["murmur"] == "off"
    assert overrides["loop"] == "off"  # an explicit disable beats name-only
    assert overrides["init"] == "name-only"
