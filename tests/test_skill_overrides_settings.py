"""Disabled skills leave the Claude listing via skillOverrides (TASK-3280)."""
from __future__ import annotations

import json

from agent_bridge.skill_selection import ManagedSelection, claude_skill_settings


def _deny(disabled: tuple[str, ...]) -> ManagedSelection:
    return ManagedSelection(("bawthub",), "a" * 64, disabled)


def test_no_disables_keeps_the_settings_path(tmp_path) -> None:
    path = str(tmp_path / "settings.json")
    assert claude_skill_settings(None, path) == path
    assert claude_skill_settings(ManagedSelection(("bawthub",), "a" * 64), path) == path
    assert claude_skill_settings(_deny(()), path) == path


def test_disables_become_off_overrides_merged_with_the_file(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"hooks": {"x": 1}, "skillOverrides": {"dataviz": "name-only"}}))
    value = json.loads(claude_skill_settings(_deny(("murmur", "everquest-legends")), str(path)))
    assert value["hooks"] == {"x": 1}
    assert value["skillOverrides"] == {
        "dataviz": "name-only", "murmur": "off", "everquest-legends": "off"}


def test_disables_without_a_settings_file() -> None:
    value = json.loads(claude_skill_settings(_deny(("murmur",)), None))
    assert value == {"skillOverrides": {"murmur": "off"}}
