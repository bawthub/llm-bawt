"""Named moments of one piece of work, for a single timing log line (TASK-4342)."""
from __future__ import annotations

import time
from collections.abc import Callable


class StageClock:
    """Milliseconds from its creation to the first time each stage was reached."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._start = clock()
        self._marks: dict[str, int] = {}

    def mark(self, stage: str) -> bool:
        """Note ``stage`` now; False if it was reached before."""
        if stage in self._marks:
            return False
        self._marks[stage] = round((self._clock() - self._start) * 1000)
        return True

    def __str__(self) -> str:
        return " ".join(f"{stage}={ms}" for stage, ms in self._marks.items())
