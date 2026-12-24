"""The one parser for a reference to a card: ``TASK-N`` or its database id."""
from __future__ import annotations

import re

_SHORT = re.compile(r"TASK-[1-9][0-9]{0,9}", re.IGNORECASE)
_CUID = re.compile(r"c[a-z0-9]{20,40}")


def is_cuid(value: object) -> bool:
    return isinstance(value, str) and _CUID.fullmatch(value) is not None


def task_ref(value: object) -> str | None:
    """``TASK-N`` in upper case, or a database id as given; None for anything else."""
    if not isinstance(value, str):
        return None
    ref = value.strip()
    if _SHORT.fullmatch(ref):
        return ref.upper()
    return ref if is_cuid(ref) else None


def short_task_ref(value: object) -> str | None:
    """``task_ref`` limited to the ``TASK-N`` form."""
    ref = task_ref(value)
    return ref if ref and ref.startswith("TASK-") else None
