"""Catalog-owned approval text, enriched from the immutable operation snapshot."""
from __future__ import annotations

from . import actions

DEFAULT_PROMPT = "Run this operator-configured operation?"


def approval_text(snapshot: dict) -> str:
    prefix = snapshot["operation"].get("approval_prompt_prefix") or DEFAULT_PROMPT
    prompt = actions.for_snapshot(snapshot).approval_text(snapshot, prefix)
    from .call_guard import card_lines
    from .card_lines import with_card_lines
    from .operation_revision import with_safety_lines

    prompt = "\n".join([*([prompt] if prompt else []), *card_lines(snapshot)])
    return with_safety_lines(with_card_lines(prompt, snapshot), snapshot)
