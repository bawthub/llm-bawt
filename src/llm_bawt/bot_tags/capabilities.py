"""What each role capability does (TASK-3235).

A role tag's ``capabilities`` are tokens; code reads a few of them. This is
the one place that says which, in words the tag editor shows the operator.
``tests/test_capability_registry.py`` fails when code checks a capability
literal that is missing here.

Some capabilities are named by a global runtime setting instead of a literal
(``SETTING_CAPABILITIES``); the editor describes whichever token each setting
currently names.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

COORDINATE = "coordinate"
LABEL_ONLY = "Only a label in instructions. No code reads it yet."


@dataclass(frozen=True)
class Capability:
    slug: str
    description: str


#: Capabilities code reads by name, plus the routing labels the shipped roles use.
KNOWN_CAPABILITIES: tuple[Capability, ...] = (
    Capability(COORDINATE,
               "Gets new tasks by default, is told when a task stalls, sees the fleet status "
               "line, may assign bots to houses and can defer a review blocker to a follow-up."),
    Capability("implement",
               "Other bots can find it when they look for a coder. It gives no extra permissions."),
    Capability("review",
               "Other bots can find it when they look for a reviewer. It gives no extra permissions."),
    Capability("lead", LABEL_ONLY),
    Capability("mediate", LABEL_ONLY),
    Capability("ship_check", LABEL_ONLY),
    Capability("product", LABEL_ONLY),
)

#: Global runtime settings that name a capability, and what holding it does.
SETTING_CAPABILITIES: Mapping[str, str] = {
    "ops_grant_manager_capability":
        "May grant or revoke ops approver and other grants on other bots.",
    "bots_model_switch_capability": "May switch another bot's model.",
    "bots_house_assign_capability": "May assign or pin another bot's house.",
    "ops_resume_coordinator_capability":
        "Is told when bots held for an ops job could not be resumed.",
}


def registry(global_settings: Mapping[str, object]) -> list[dict[str, object]]:
    """Every known capability with its description, setting-named ones merged in."""
    entries: dict[str, dict[str, object]] = {
        c.slug: {"slug": c.slug, "description": c.description, "settings": []}
        for c in KNOWN_CAPABILITIES}
    for key, description in SETTING_CAPABILITIES.items():
        value = global_settings.get(key)
        slug = value.strip() if isinstance(value, str) else ""
        if not slug:
            continue
        entry = entries.setdefault(slug, {"slug": slug, "description": "", "settings": []})
        before = "" if entry["description"] == LABEL_ONLY else str(entry["description"])
        entry["description"] = " ".join(filter(None, [before, description]))
        entry["settings"].append(key)  # type: ignore[union-attr]
    return list(entries.values())
