"""The status words of a turn and of a delivery, and the groups code asks about.

A finished turn is ``ok`` in ``turn_logs`` and ``completed`` in events, and a
stopped one ``aborted`` or ``cancelled``; test against a group, never one word.
SQL keeps its own literals.
"""
from __future__ import annotations

TURN_SUCCEEDED = frozenset({"ok", "completed"})
TURN_STOPPED = frozenset({"aborted", "cancelled"})
TURN_FAILED = frozenset({"error", "timeout"})
TURN_UNSUCCESSFUL = TURN_STOPPED | TURN_FAILED
TURN_ENDED = TURN_SUCCEEDED | TURN_UNSUCCESSFUL
TURN_RUNNING = frozenset({"pending", "streaming"})
# A reserved turn has its row but no worker yet.
TURN_OPEN = TURN_RUNNING | {"reserved"}

DELIVERY_CLAIMED = frozenset({"STEERING", "DISPATCHING"})
DELIVERY_PENDING = DELIVERY_CLAIMED | {"QUEUED"}
DELIVERY_SETTLED = frozenset({"DELIVERED", "FAILED", "CANCELLED"})
DELIVERY_STATUSES = DELIVERY_PENDING | DELIVERY_SETTLED
# What a caller waiting for the reply sees while there is none yet.
DELIVERY_REPLY_PENDING = DELIVERY_PENDING | {"IN_FLIGHT"}
