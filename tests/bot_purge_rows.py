"""The purge's row deletion alone, without the preview, locks and refusals around it."""
from __future__ import annotations

from llm_bawt.bot_purge_execute import delete_scoped_rows
from llm_bawt.prompts.purge import PromptPurgeGuard


def purge_rows(engine, slug: str) -> dict[str, int]:
    """Delete ``slug``'s rows in one transaction; returns the rows deleted per table."""
    with engine.begin() as conn:
        guard = PromptPurgeGuard(conn)
        guard.guard({slug})
        return delete_scoped_rows(conn, slug, guard.tables)
