"""What a turn used before and after it moved to the bot's fallback route (TASK-4798).

The bridge reports the split as ``token_usage.route_switch``: when it moved, and
each route with its own request totals. The app names both accounts and prices
them (``llm_bawt.service.usage.route_switch``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .send_route import TurnRoute

NO_REQUESTS = {
    "unmeasured_requests": 0, "output_tokens": 0, "max_request_input_tokens": 0, "requests": 0,
    "input_tokens": 0, "cache_read_tokens": 0, "cache_creation_tokens": 0, "requests_with_cache_read": 0,
}


def add_totals(before: dict, after: dict) -> dict:
    """One turn's request totals from its two parts. The largest request is a maximum, not a sum."""
    total = {key: before.get(key, 0) + after.get(key, 0) for key in {**before, **after}}
    total["max_request_input_tokens"] = max(
        part.get("max_request_input_tokens", 0) for part in (before, after))
    return total


@dataclass(frozen=True)
class RouteSwitch:
    """The finished part of a turn that ran out of quota, and where the rest runs."""

    source: dict
    target: dict
    at_ms: int = field(default_factory=lambda: time.time_ns() // 1_000_000)

    @classmethod
    def between(
        cls, old: TurnRoute, new: TurnRoute, *,
        totals: dict | None, cost: dict | None, endpoint_id: str | None,
    ) -> RouteSwitch:
        """``totals`` and ``cost`` are what the turn used on ``old`` before it was refused."""
        cost, totals = cost or {}, totals or NO_REQUESTS
        return cls(
            source={
                "model": old.model, "access_path": old.access_path,
                "turn_request_totals": totals, "output_tokens": totals["output_tokens"],
                **{key: cost[key] for key in ("total_cost_usd", "cost_source")
                   if cost.get(key) is not None},
            },
            target={
                "model": new.model, "access_path": new.access_path, "endpoint_id": endpoint_id,
            },
        )

    def turn_totals(self, after: dict | None) -> dict:
        return add_totals(self.source["turn_request_totals"], after or NO_REQUESTS)

    def payload(self, after: dict | None) -> dict:
        return {
            "at_ms": self.at_ms, "from": self.source,
            "to": {**self.target, "turn_request_totals": after or NO_REQUESTS},
        }


__all__ = ["NO_REQUESTS", "RouteSwitch", "add_totals"]
