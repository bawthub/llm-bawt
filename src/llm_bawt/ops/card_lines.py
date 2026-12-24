"""What a Docker job's approval card adds to its prompt."""
from __future__ import annotations

from typing import Any, Mapping

SELF_TARGET_CARD_LINE = "Target is the ops service itself"


def runtime_card_lines(runtime: Mapping[str, Any] | None) -> list[str]:
    """A guarded restart's source disclosure, for its own card or a sequence step (TASK-1800)."""
    lines: list[str] = []
    if runtime:
        if runtime.get("allow_dirty"):
            lines.append("BREAK-GLASS / UNTESTED: allow_dirty=true; approved actual runtime bytes, "
                         "not a tested-tree guarantee.")
        lines.extend([
            f"Tested runtime revision: {runtime['expected_runtime_sha']}",
            f"Observed checkout HEAD: {runtime['observed_head']}",
            f"Runtime tree identity: {runtime['runtime_tree_hash']}",
            "Runtime bytes and source mounts are rechecked immediately before restart; "
            "changed runtime source refuses with tree_changed. Non-runtime changes are allowed.",
        ])
        if "publication" in runtime:
            lines.append(f"Tested revision publication: {runtime['publication']}")
        if runtime.get("allow_dirty"):
            dirty = runtime["dirty_paths"]
            # Names are untrusted display text, not markdown or terminal control.
            shown = ["".join(c if c.isascii() and (c.isalnum() or c in "._/-") else "?"
                             for c in path)[:200] for path in dirty[:20]]
            lines.append(f"Dirty runtime files ({len(dirty)} total): " + (", ".join(shown) or "none"))
            if len(dirty) > len(shown):
                lines.append(f"{len(dirty) - len(shown)} additional dirty runtime files recorded in the binding.")
    return lines


def with_card_lines(prompt: str | None, snapshot: Mapping[str, Any]) -> str | None:
    """The prompt with a Docker job's self-target and runtime-source lines."""
    if (snapshot.get("execution") or {}).get("executor_kind") != "docker":
        return prompt
    lines = [SELF_TARGET_CARD_LINE] if snapshot.get("self_target") else []
    lines.extend(runtime_card_lines(snapshot.get("runtime_source")))
    return "\n".join([*([prompt] if prompt else []), *lines]) or prompt
