"""Which GPU voice service a job starts, recreates or stops, and whether a GPU
handoff admits it (TASK-1171, 1707, 1844). ``OpsService`` asks at creation, at
dispatch and after a job ends; the rules themselves live in ``gpu_guard``."""
from __future__ import annotations

import logging

from . import actions
from .executor_types import ExecutorError, OpsDispatchError
from .gpu_guard import (GPU_VOICE_SERVICES, STOP_ACTION, GpuGuardUnverifiable, NoReads, gpu_voice_stop_target,
                        gpu_voice_target)
from .gpu_reconcile import is_gpu_reconcile, nested_gpu_reconcile

logger = logging.getLogger(__name__)


class GpuAdmission:
    """``resolve_executor`` maps an executor kind to the executor that reads
    Docker for it; ``admission_only`` (the app) never may."""

    def __init__(self, store, resolve_executor, *, admission_only: bool = False):
        self.store = store
        self._resolve_executor = resolve_executor
        self.admission_only = admission_only

    def _executor(self, snapshot):
        return self._resolve_executor(snapshot["execution"]["executor_kind"])

    def _handoff(self):
        from ..media.gpu_handoff_store import GpuHandoffStore

        return GpuHandoffStore(self.store.engine)

    @staticmethod
    def _start_target(snapshot, executor, *, live):
        return gpu_voice_target(snapshot["spec"], snapshot["resolved_args"], executor, live=live,
                                step_targets=actions.for_snapshot(snapshot).step_targets(snapshot))

    def creation_target(self, snapshot):
        """The GPU voice service a job would start or recreate, for the creation
        guard. Prepare records it as ``gpu_target`` (TASK-1169 S3b), which must
        agree with whatever the spec alone proves. A snapshot from before that
        field is resolved from the spec; one whose target needs a Docker read
        refuses in a process without Docker, and reads it in the ops service."""
        try:
            from_spec, proven = self._start_target(snapshot, NoReads(), live=False), True
        except GpuGuardUnverifiable:
            from_spec, proven = None, False
        if "gpu_target" in snapshot:
            return self._recorded(snapshot, "gpu_target", from_spec, proven)
        if proven:
            return from_spec
        if self.admission_only:
            raise GpuGuardUnverifiable("the snapshot records no gpu_target and its target needs a Docker read; "
                                       "prepare the operation again")
        return self._start_target(snapshot, self._executor(snapshot), live=False)

    def stop_target(self, snapshot, *, live):
        """The GPU voice service a job would stop (TASK-1707), mirroring
        :meth:`creation_target`: at creation, prepare's recorded
        ``gpu_stop_target`` must agree with whatever the spec alone proves; a
        named target without that record is read only where Docker is. ``live``
        (the dispatch re-check) always reads the container itself."""
        spec, args = snapshot["spec"], snapshot["resolved_args"]
        if spec.get("action") != STOP_ACTION:
            return None
        try:
            from_spec, proven = gpu_voice_stop_target(spec, args, NoReads()), True
        except GpuGuardUnverifiable:
            from_spec, proven = None, False
        if not live and "gpu_stop_target" in snapshot:
            return self._recorded(snapshot, "gpu_stop_target", from_spec, proven)
        if proven:
            return from_spec
        if self.admission_only and not live:
            raise GpuGuardUnverifiable("the snapshot records no gpu_stop_target and its target needs a "
                                       "Docker read; prepare the operation again")
        return gpu_voice_stop_target(spec, args, self._executor(snapshot))

    @staticmethod
    def _recorded(snapshot, field, from_spec, proven):
        recorded = snapshot[field]
        if recorded is not None and recorded not in GPU_VOICE_SERVICES:
            raise GpuGuardUnverifiable(f"the snapshot records an unknown {field} {recorded!r}")
        if proven and recorded != from_spec:
            raise GpuGuardUnverifiable(f"the snapshot's {field} contradicts its spec")
        return recorded

    def require_handoff(self, snapshot, create_fence):
        """Creation point of the GPU voice guard (TASK-1171): a job that would
        start or recreate a GPU voice service is created only under a fence the
        handoff controller built, in the job-insert transaction."""
        from ..media.gpu_handoff_store import GpuHandoffFence

        try:
            service = self.creation_target(snapshot)
            stopped = self.stop_target(snapshot, live=False)
        except GpuGuardUnverifiable as exc:
            raise OpsDispatchError("gpu_guard_unverifiable", str(exc)) from exc
        if service is not None and not isinstance(create_fence, GpuHandoffFence):
            raise OpsDispatchError("gpu_handoff_required", (
                f"this operation starts or recreates the GPU voice service {service!r}; "
                "only a GPU handoff can run it"))
        if stopped is not None and not (isinstance(create_fence, GpuHandoffFence)
                                        and create_fence.kind in ("voice_stop", "tts_sleep")):
            # TASK-1707: only a handoff can start it again, so only a handoff stops it.
            # TASK-1678: a TTS sleep is such a stop; its wake is the handoff's start.
            raise OpsDispatchError("gpu_handoff_required", (
                f"this operation stops the GPU voice service {stopped!r}; only a GPU handoff "
                "can run it, because only a handoff can start it again"))

    @staticmethod
    def reconcile_fence(snapshot, create_fence, key, operation_slug):
        """TASK-1844: a GPU-service reconcile reserves the GPU handoff row in
        its job-insert transaction, after any approval fence. It runs only as
        its own job: a plan or sequence carrying one refuses."""
        from ..media.gpu_handoff_store import GpuHandoffFence

        if nested_gpu_reconcile(snapshot):
            raise OpsDispatchError("gpu_reconcile_nested", "a GPU service reconcile runs only as its own job")
        if not is_gpu_reconcile(snapshot.get("spec")):
            return create_fence
        if snapshot.get("quiesce"):
            # Quiesce terminal writes bypass mark_terminal's settlement, so a
            # never-dispatched job would strand the reservation.
            raise OpsDispatchError("gpu_reconcile_quiesce_unsupported",
                                   "a GPU service reconcile cannot run behind a quiesce hold")
        reserve = GpuHandoffFence.gpu_reconcile(key, operation_slug)
        if create_fence is None:
            return reserve

        def fence(session):
            create_fence(session)
            reserve(session)
        return fence

    def check_handoff(self, job, snapshot):
        """Dispatch point: re-run the guard against the live container and
        require the handoff row to still admit this job. Raises ExecutorError,
        so a refusal keeps the job queued with no worker, as any preflight."""
        if is_gpu_reconcile(snapshot.get("spec")) and not self._handoff().admits(
                job.idempotency_key, job.operation_slug):
            raise ExecutorError("gpu_reconcile_unreserved: the GPU handoff no longer holds this reconcile")
        try:
            service = (self._start_target(snapshot, self._executor(snapshot), live=True)
                       or self.stop_target(snapshot, live=True))
        except GpuGuardUnverifiable as exc:
            raise ExecutorError(f"gpu_guard_unverifiable: {exc}") from exc
        if service is not None and not self._handoff().admits(job.idempotency_key, job.operation_slug):
            raise ExecutorError(f"gpu_handoff_required: no GPU handoff admits this {service!r} job")

    def settle(self) -> None:
        """Retry the release of a GPU reservation whose job already ended: it is
        a second transaction, so a crash after the outcome was saved skips it."""
        try:
            key = self._handoff().status().reconcile_key
            if key:
                self.store.settle_gpu_reconcile(self.store.get_job_by_key(key))
        except Exception:  # noqa: BLE001 - retried next cycle; the hold fails closed
            logger.exception("GPU hold settlement pass failed; the hold stays")


__all__ = ["GpuAdmission"]
