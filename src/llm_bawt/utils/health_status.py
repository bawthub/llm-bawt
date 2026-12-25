"""One row of the health report and its statuses."""

from __future__ import annotations

OK, DEGRADED, DOWN = "ok", "degraded", "down"


def health_check(name: str, status: str, reason: str | None = None) -> dict:
    return {"name": name, "status": status, "reason": reason}
