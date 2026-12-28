"""Time arguments shared by the message search tools and routes."""

from __future__ import annotations

from datetime import datetime, timezone


def parse_timestamp(value: str | float | int | datetime | None) -> float | None:
    """Convert a flexible date/time input to a Unix timestamp (float).

    Accepts:
      - None → None
      - datetime → that moment, UTC when it names no zone
      - float/int → returned as-is (assumed Unix seconds)
      - ISO-8601 date string: "2026-06-01" → start of that day UTC
      - ISO-8601 datetime: "2026-06-01T14:30:00" → that moment UTC
      - ISO-8601 with tz: "2026-06-01T14:30:00-04:00" → converted to UTC

    Raises ValueError on unparseable strings.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()
    if not isinstance(value, str):
        return None

    s = value.strip()
    if not s:
        return None

    # Try as a bare number first (Unix seconds passed as a string).
    try:
        return float(s)
    except ValueError:
        pass

    # Try ISO-8601 datetime formats
    for fmt in (
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue

    raise ValueError(f"Cannot parse timestamp: {value!r}")
