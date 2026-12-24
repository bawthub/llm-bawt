"""One heavy test run at a time on this host, first come first served.

BawtHub's ``scripts/heavy_gate_slot.py`` implements the same protocol: a flock
excludes other runs, and locked ticket files order the waiters. A dead process
releases both locks, so a stale ticket never reserves capacity.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time
import uuid


def _reserve_ticket(tickets: Path):
    """The next numbered ticket, locked; the caller holds the registry lock."""
    counter = tickets / "sequence"
    number = int(counter.read_text()) + 1 if counter.exists() else 1
    counter.write_text(str(number))
    path = tickets / f"gate-{number:020d}-{uuid.uuid4().hex}"
    handle = path.open("x+")
    fcntl.flock(handle, fcntl.LOCK_EX)
    handle.write(str(os.getpid()))
    handle.flush()
    return handle, path


def _live_tickets(tickets: Path, own: Path) -> list[str]:
    """Names of tickets whose owner still runs; removes the others."""
    live = [own.name]
    for path in tickets.glob("gate-*"):
        if path == own:
            continue
        try:
            with path.open("r+") as probe:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    live.append(path.name)
                else:
                    path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
    return live


@contextmanager
def heavy_slot(lock_path: Path, *, wait_seconds: float, poll_seconds: float = 1.0):
    tickets = lock_path.with_name(lock_path.name + ".tickets")
    tickets.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # The registry lock closes the check-tickets/take-flock race. It is held
    # only for admission and release, never while waiting or during the run.
    with (tickets / "registry.lock").open("a+") as registry, lock_path.open("a+") as slot:
        fcntl.flock(registry, fcntl.LOCK_EX)
        try:
            ticket, ticket_path = _reserve_ticket(tickets)
        finally:
            fcntl.flock(registry, fcntl.LOCK_UN)
        try:
            announced = False
            while True:
                fcntl.flock(registry, fcntl.LOCK_EX)
                try:
                    if min(_live_tickets(tickets, ticket_path)) == ticket_path.name:
                        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                except BlockingIOError:
                    pass
                finally:
                    fcntl.flock(registry, fcntl.LOCK_UN)
                waited = time.monotonic() - started
                if waited >= wait_seconds:
                    raise RuntimeError(f"another llm-bawt test suite is running on this host (waited {waited:.1f}s)")
                if not announced:
                    print(f"Test runner lock: busy, waiting up to {wait_seconds:.0f}s", flush=True)
                    announced = True
                time.sleep(min(poll_seconds, wait_seconds - waited))
            if announced:
                print(f"Test runner lock: acquired after {time.monotonic() - started:.1f}s", flush=True)
            yield
        finally:
            fcntl.flock(registry, fcntl.LOCK_EX)
            try:
                ticket_path.unlink(missing_ok=True)
                ticket.close()
            finally:
                fcntl.flock(registry, fcntl.LOCK_UN)
