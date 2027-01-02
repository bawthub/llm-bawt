"""Keeps a long cleanup out of the way of people using the system (TASK-5203).

File deletes and the database share a disk, so a nightly sweep made every turn
of a voice call wait seconds to save itself. A sweep rests through its pace
between small batches: that waits out a live call, and says when to stop for
the night. Whatever is left is found again by the next run.
"""
from __future__ import annotations

import logging
import time

from ...calls.live import live_calls

logger = logging.getLogger(__name__)

#: A sweep stops starting batches after this long; well under the scheduler's
#: ORPHANED_RUN_TIMEOUT, past which a run is taken for dead.
SWEEP_SECONDS = 45 * 60

#: How often a sweep held by a call looks whether it is over.
CALL_RECHECK_SECONDS = 15.0


def _on_a_call() -> bool:
    try:
        return bool(live_calls("cleanup-pace", timeout=2.0))
    except Exception as error:  # no voice server, or it is down: nobody is on a call
        logger.debug("live calls could not be read: %s", type(error).__name__)
        return False


class SweepPace:
    """Call it between batches: rests, and returns True once the sweep should stop."""

    def __init__(self) -> None:
        self._stop_at = time.monotonic() + SWEEP_SECONDS

    def __call__(self, seconds: float) -> bool:
        time.sleep(seconds)
        while time.monotonic() < self._stop_at:
            if not _on_a_call():
                return False
            time.sleep(CALL_RECHECK_SECONDS)
        return True
