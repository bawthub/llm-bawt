"""The live ops-job ledger read: what every banner and the Operations strip show.

Shared by ``GET /v1/ops/jobs/live`` and the state watcher's ``ops_jobs_live``
event (TASK-3183), so a client that patches from the event and one that reloads
hold the same rows.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from .quiesce_status import attach_members
from .release_status import attach_release_status

#: Outcomes stay this long, so a short job can't finish and vanish between reads.
RECENT_TERMINAL_SECONDS = 60


def live_jobs_snapshot(store: Any) -> list[dict]:
    """All nonterminal jobs plus fresh outcomes, unpaginated."""
    since = datetime.now(timezone.utc) - timedelta(seconds=RECENT_TERMINAL_SECONDS)
    rows = store.find_active_jobs(limit=None, recent_terminal_since=since)
    return attach_members(store.engine, attach_release_status(
        store.engine, [r.to_api(include_output=False) for r in rows]))
