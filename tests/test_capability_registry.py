"""The capability registry covers every capability code checks (TASK-3235)."""
from __future__ import annotations

import re
from pathlib import Path

from llm_bawt.bot_tags.capabilities import (
    KNOWN_CAPABILITIES, LABEL_ONLY, SETTING_CAPABILITIES, registry)
from llm_bawt.bot_tags.catalog import STARTER_ROLES

SRC = Path(__file__).resolve().parents[1] / "src" / "llm_bawt"
# A capability literal in code: ``FOO_CAPABILITY = "x"`` or ``holds_capability(..., "x")``.
_LITERAL = re.compile(r'^\s*[A-Z_]*CAPABILITY\s*=\s*"([^"]+)"', re.M)
_CHECK = re.compile(r'holds_capability\([^)]*?,\s*"([^"]+)"')
# ``*_CAPABILITY_SETTING = "key"`` names a setting, not a capability.
_SETTING = re.compile(r'^\s*[A-Z_]*CAPABILITY_SETTING\s*=\s*"([^"]+)"', re.M)


def _known() -> set[str]:
    return {c.slug for c in KNOWN_CAPABILITIES}


def test_every_capability_literal_code_checks_is_in_the_registry():
    found: dict[str, str] = {}
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for match in [*_LITERAL.finditer(text), *_CHECK.finditer(text)]:
            found.setdefault(match.group(1), str(path.relative_to(SRC)))
    assert found, "the scan found no capability checks; its patterns are stale"
    missing = {cap: where for cap, where in found.items() if cap not in _known()}
    assert not missing, f"add these to bot_tags/capabilities.py KNOWN_CAPABILITIES: {missing}"


def test_every_capability_setting_is_described():
    keys = set()
    for path in SRC.rglob("*.py"):
        keys |= set(_SETTING.findall(path.read_text(encoding="utf-8")))
    assert keys, "the scan found no capability settings; its pattern is stale"
    assert keys <= set(SETTING_CAPABILITIES), keys - set(SETTING_CAPABILITIES)


def test_starter_role_capabilities_are_known():
    for _slug, _name, _desc, capabilities in STARTER_ROLES:
        assert set(capabilities) <= _known()


def test_registry_merges_setting_named_capabilities():
    entries = {e["slug"]: e for e in registry({
        "bots_house_assign_capability": " lead ",
        "ops_grant_manager_capability": "grant_admin",
        "ops_resume_coordinator_capability": "",
    })}
    assert entries["lead"]["description"] == SETTING_CAPABILITIES["bots_house_assign_capability"]
    assert entries["lead"]["settings"] == ["bots_house_assign_capability"]
    assert entries["grant_admin"]["settings"] == ["ops_grant_manager_capability"]
    assert entries["mediate"]["description"] == LABEL_ONLY
    assert entries["coordinate"]["settings"] == []
