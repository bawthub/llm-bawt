"""Whether a job may touch a house now, and its hold on one it recreates
(TASK-2100, TASK-2406). ``OpsService`` asks before an approval card, at dispatch
and after a job ends; the rules themselves live in ``house_guard``."""
from __future__ import annotations

import json
import logging

from .executor_types import ExecutorError, OpsDispatchError
from .house_guard import (HouseOccupancyUnverifiable, hold_id, house_targets, occupancy_reader, override_requested,
                          recreate_houses, release_houses, reservations, reserve_houses)
from .models import JOB_FAILED, JOB_SUCCEEDED

logger = logging.getLogger(__name__)


def _recreated(snapshot: dict) -> tuple[str, ...]:
    return recreate_houses(snapshot.get("spec") or {}, snapshot.get("resolved_args") or {})


class HouseAdmission:
    """``occupancy`` is ``house -> reasons``; tests inject one."""

    def __init__(self, store, occupancy=None):
        self.store = store
        self._occupancy = occupancy

    def occupied(self, spec: dict, args: dict, error) -> str | None:
        """Occupancy text over every house the target may denote, else None.
        None too when the card itself asks to override. Unreadable occupancy
        raises ``error`` (fail closed)."""
        if override_requested(args):
            return None
        parts = [f"house {house!r} is occupied ({'; '.join(reasons)})"
                 for house in house_targets(spec, args) if (reasons := self._reasons(house, error))]
        if not parts:
            return None
        return "; ".join(parts) + "; wait until it is vacated, or set override_occupied on the approval card"

    def _reasons(self, house: str, error) -> list[str]:
        reader = self._occupancy or occupancy_reader(getattr(self.store, "config", None), self.store.engine)
        try:
            return reader(house)
        except HouseOccupancyUnverifiable as exc:
            if error is OpsDispatchError:
                raise OpsDispatchError("house_occupancy_unverifiable", str(exc)) from exc
            raise error(f"house_occupancy_unverifiable: {exc}") from exc

    def reserve(self, job_id: str, snapshot: dict) -> str | None:
        """Hold the houses this job recreates against new assignments, from here
        through its terminal receipt. Returns why it can't, else None."""
        houses = _recreated(snapshot)
        if not houses:
            return None
        return reserve_houses(self.store.engine, lambda house: self._reasons(house, ExecutorError),
                              houses, hold_id(job_id))

    def unreserve(self, job_id: str, snapshot: dict) -> None:
        """Drop the hold of a job that never started."""
        if houses := _recreated(snapshot):
            release_houses(self.store.engine, houses, hold_id(job_id))

    def release(self, job_id: str, snapshot: dict, state: str) -> None:
        """A known outcome (succeeded, or failed with nothing changed / the
        previous container restored healthy) frees the house. LOST or any other
        state keeps the reservation: the house may be down or half-swapped, and
        the hold is the visible, actionable marker."""
        if state not in (JOB_SUCCEEDED, JOB_FAILED):
            return
        try:
            self.unreserve(job_id, snapshot)
        except Exception as exc:  # noqa: BLE001 - the receipt stands; the hold stays visible
            logger.warning("ops job %s: house reservation not released: %s", job_id, type(exc).__name__)

    def settle(self) -> None:
        """Retry the release of any ops-owned house hold whose job already
        reached a known outcome (the release after the terminal commit is a
        second transaction and may have failed). Holds of active, lost or
        unreadable jobs stay."""
        try:
            with self.store.engine.connect() as conn:
                held = reservations(conn)
            for owner in sorted(set(held.values())):
                if not owner.startswith("ops-"):
                    continue
                job = self.store.get_job(owner[len("ops-"):])
                if job is not None and job.invocation_snapshot_json:
                    self.release(job.id, json.loads(job.invocation_snapshot_json), job.state)
        except Exception:  # noqa: BLE001 - retried next cycle; holds fail closed
            logger.exception("house hold settlement pass failed; holds stay")


__all__ = ["HouseAdmission"]
