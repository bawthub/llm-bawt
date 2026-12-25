"""GPU and house reservations a finished job still holds, and how an operator frees them."""
from __future__ import annotations

import logging
from typing import Any

from .house_guard import hold_id, release_houses, reservations
from .models import JOB_TERMINAL_STATES

logger = logging.getLogger(__name__)


def stuck_holds(store) -> list[dict[str, Any]]:
    """Finished jobs that still reserve the GPU or a house, with what they
    hold. ``release_job_holds`` frees one."""
    from ..media.gpu_handoff_store import RECONCILE_PHASE, GpuHandoffStore

    engine = store.engine
    held: list[tuple[Any, str]] = []
    gpu = GpuHandoffStore(engine).status()
    if gpu.phase == RECONCILE_PHASE and gpu.reconcile_key:
        held.append((store.get_job_by_key(gpu.reconcile_key), "gpu"))
    with engine.connect() as conn:
        houses = sorted(reservations(conn).items())
    held.extend((store.get_job(owner.removeprefix("ops-")), f"house {house}")
                for house, owner in houses if owner.startswith("ops-"))
    stuck: dict[str, dict[str, Any]] = {}
    for job, name in held:
        if job is None or job.state not in JOB_TERMINAL_STATES:
            continue
        row = stuck.setdefault(job.id, {"job": job.to_api(include_output=False), "held": []})
        row["held"].append(name)
    return list(stuck.values())


def release_job_holds(store, job_id: str, *, actor: str, reason: str | None = None):
    """Drop the GPU and house reservations a finished job still holds, once
    the operator has checked its target. Returns ``(outcome, job_api,
    released)``: outcome is released | nothing_held | not_finished | missing."""
    from ..media.gpu_handoff_store import GpuHandoffStore

    job = store.get_job(job_id)
    if job is None:
        return "missing", None, []
    if job.state not in JOB_TERMINAL_STATES:
        return "not_finished", job.to_api(include_output=False), []
    released = []
    if GpuHandoffStore(store.engine).release_gpu_reconcile(job.idempotency_key):
        released.append("gpu")
    with store.engine.connect() as conn:
        houses = sorted(h for h, owner in reservations(conn).items() if owner == hold_id(job.id))
    if houses:
        release_houses(store.engine, houses, hold_id(job.id))
        released.extend(f"house {house}" for house in houses)
    if released:
        note = f"holds released by {actor} ({', '.join(released)})" + (f": {reason}" if reason else "")
        logger.info("ops job %s: %s", job.id, note)
        job = store.note_finished(job.id, "; ".join(filter(None, (job.error_text, note))))
    return "released" if released else "nothing_held", job.to_api(include_output=False), released


__all__ = ["release_job_holds", "stuck_holds"]
