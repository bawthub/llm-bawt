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


def test_bundled_skills_are_listed_by_name_only() -> None:
    expected = {"skillOverrides": {name: "name-only" for name in CLAUDE_BUNDLED_SKILLS}}
    assert json.loads(claude_skill_settings(None, None)) == expected
    assert json.loads(claude_skill_settings(
        ManagedSelection(("bawthub",), "a" * 64), None)) == expected


def test_disables_become_off(tmp_path) -> None:
    overrides = json.loads(claude_skill_settings(_deny(("murmur", "loop")), None))["skillOverrides"]
    assert overrides["murmur"] == "off"
    assert overrides["loop"] == "off"  # an explicit disable beats name-only
    assert overrides["init"] == "name-only"


def test_the_files_own_overrides_stand(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"skillOverrides": {"dataviz": "off", "simplify": "off"}}))
    overrides = json.loads(claude_skill_settings(_deny(("murmur",)), str(path)))["skillOverrides"]
    assert "dataviz" not in overrides and "simplify" not in overrides
    assert overrides["murmur"] == "off" and overrides["init"] == "name-only"


def test_settings_file_contents_stay_out_of_argv(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"env": {"PROVIDER_KEY": "marker-secret"}}))
    value = claude_skill_settings(_deny(("murmur",)), str(path))
    assert "marker-secret" not in value
    assert set(json.loads(value)) == {"skillOverrides"}
