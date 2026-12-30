"""Is a turn's process tree doing work? (TASK-2698)

The turn watchdog's limits are clocks. Before one of them ends a turn, the
watchdog compares two samples of the CLI's process tree taken some seconds
apart: CPU time the tree used (including children it reaped) and processes
it started. Either one means the turn is still doing something; neither
means it is wedged. A busy but pointless loop still ends at the watchdog's
hard ceiling.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .run_teardown import ProcTable

# Below this share of one core over the window, CPU is idle background
# noise (event-loop timers, GC), not work.
MIN_CPU_SHARE = 0.01


def _clock_ticks_per_second() -> int:
    try:
        return int(os.sysconf("SC_CLK_TCK"))
    except (AttributeError, OSError, ValueError):
        return 100


@dataclass(frozen=True)
class TreeSample:
    """CPU ticks per process (keyed by pid and start time) at one instant."""

    at: float
    root: tuple[int, int]
    ticks: dict[tuple[int, int], int]
    names: dict[int, str]

    def children_since(self, earlier: "TreeSample") -> tuple[str, ...]:
        """Names of live children absent from *earlier* (same CLI only)."""
        if earlier.root != self.root:
            return ()
        return tuple(sorted(
            self.names.get(key[0], "?") for key in self.ticks
            if key != self.root and key not in earlier.ticks
        ))


@dataclass(frozen=True)
class ActivityEvidence:
    active: bool
    cpu_seconds: float
    new_processes: int
    live_processes: int
    names: tuple[str, ...]

    def detail(self) -> str:
        names = ",".join(self.names) or "none"
        return (
            f"cpu_s={self.cpu_seconds:.2f} new_processes={self.new_processes} "
            f"live_processes={self.live_processes} names={names}"
        )


class TreeActivityProbe:
    """Sample the CLI process tree; compare two samples for signs of work."""

    def __init__(
        self,
        root_pid: Callable[[], int | None],
        *,
        procs: ProcTable | None = None,
        ticks_per_second: int | None = None,
    ) -> None:
        self._root_pid = root_pid
        self._procs = procs or ProcTable()
        self._hz = ticks_per_second or _clock_ticks_per_second()

    def sample(self, at: float) -> TreeSample | None:
        """None when the CLI process is unknown or gone."""
        pid = self._root_pid()
        if not pid:
            return None
        start = self._procs.start_time(pid)
        if start is None:
            return None
        if not self._procs.is_alive(pid, start):
            return None
        tree = {pid: start, **self._procs.descendants(pid)}
        ticks: dict[tuple[int, int], int] = {}
        names: dict[int, str] = {}
        for child, child_start in tree.items():
            if child != pid and not self._procs.is_alive(child, child_start):
                continue  # zombie or gone: not work
            used = self._procs.cpu_ticks(child)
            if used is None:
                continue
            ticks[(child, child_start)] = used
            names[child] = self._procs.name(child) or "?"
        return TreeSample(at=at, root=(pid, start), ticks=ticks, names=names)

    def compare(self, before: TreeSample, after: TreeSample) -> ActivityEvidence:
        used = sum(
            max(0, ticks - before.ticks[key])
            for key, ticks in after.ticks.items() if key in before.ticks
        )
        new = sum(1 for key in after.ticks if key not in before.ticks)
        cpu_seconds = used / self._hz
        window = max(after.at - before.at, 0.0)
        busy = used > 0 and cpu_seconds >= window * MIN_CPU_SHARE
        names = tuple(sorted({n for pid, n in after.names.items() if pid != after.root[0]}))
        return ActivityEvidence(
            active=busy or new > 0,
            cpu_seconds=cpu_seconds,
            new_processes=new,
            live_processes=len(after.ticks),
            names=names,
        )


class WorkspaceActivityProbe(TreeActivityProbe):
    """The same for a program in the bots' workspace, which says what it runs."""

    def __init__(self, work: Callable[[], Mapping[str, Any] | None]) -> None:
        super().__init__(lambda: None)
        self._work = work

    def sample(self, at: float) -> TreeSample | None:
        work = self._work()
        if not work:
            return None
        ticks = {(pid, start): used for pid, start, used, _ in work["processes"]}
        root = next((key for key in ticks if key[0] == work["first"]), None)
        if root is None:
            return None
        return TreeSample(at=at, root=root, ticks=ticks, names={pid: name for pid, _, _, name in work["processes"]})
