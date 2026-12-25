"""Time helpers: UTC text for stored times."""

from __future__ import annotations

from datetime import datetime, timezone


def iso_utc(value: datetime | None) -> str | None:
    """Stable UTC ISO string; a naive value is stored UTC.

    A browser reads a time without an offset as local time. Pooled connections
    may also carry different session TimeZones, so one instant can load as
    +00:00 or -04:00; this always writes the same text for it.
    """
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()
