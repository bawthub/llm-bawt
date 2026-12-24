"""Scoped GPU handoff between Moshi voice and local Wan video.

Forward: park voice, stop Moshi STT/TTS, verify released VRAM. The first
acquisition is a calibration reservation, not ordinary render admission.
Restore: reset the Wan worker, start Moshi, wait for health, unpark voice. It
is also the recovery path: it may start from ``recovery_required`` because every
step converges on a known state (docker start is idempotent, reset ends the
worker). Nothing retries automatically; each run needs fresh consent.
Resume: leave recovery back to video with no side effects, when live state
still is video's (voice parked under our lease, Moshi stopped, Wan idle).
"""
from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from datetime import UTC, datetime

from .gpu_handoff_store import (ASLEEP_OWNER, OPS_ACTIONS, START_OPERATIONS, STOP_OPERATIONS,
                                 TTS_POWER_PHASES, TTS_RESTART_KEY_PREFIX, TTS_SLEEP_KEY_PREFIX,
                                 TTS_WAKE_KEY_PREFIX, GpuHandoffStore, HandoffConflict)
from .gpu_profile import CALIBRATION_PROFILE

ACTIONS = ("park_voice", "stop_moshi_stt", "stop_moshi_tts", "verify_video_capacity")
RESTORE_ACTIONS = ("reset_video_worker", "start_moshi_stt", "start_moshi_tts", "verify_voice", "unpark_voice")
SERVICES = ("stt", "tts")
#: Ops job states whose side effect is unknown: only start evidence releases them.
_UNCERTAIN_STATES = frozenset({"lost", "timed_out", "cancelled", "failed"})
_REQUEST_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")

logger = logging.getLogger(__name__)


class HandoffAdapter(ABC):
    """External observations/actions; tests substitute controlled adapters."""

    @abstractmethod
    async def observe(self) -> dict: ...

    @abstractmethod
    async def prepare_operations(self, slugs: tuple[str, ...] = STOP_OPERATIONS) -> list[dict]: ...

    @abstractmethod
    async def check_operations(self, snapshots: list[dict], slugs: tuple[str, ...] = STOP_OPERATIONS) -> None: ...

    @abstractmethod
    async def park(self) -> str: ...

    @abstractmethod
    async def unpark(self, lease_id: str) -> None: ...

    @abstractmethod
    async def unload_chat_model(self) -> None:
        """Free the local chat model's GPU memory; HandoffConflict while it answers."""

    @abstractmethod
    async def reset_video(self) -> None: ...

    @abstractmethod
    async def dispatch(self, snapshot: dict, *, user: str, generation: int) -> dict: ...

    @abstractmethod
    async def job_status(self, job_id: str) -> dict: ...

    @abstractmethod
    async def find_operation(self, *, generation: int, slug: str) -> dict | None: ...

    @abstractmethod
    async def observe_service(self, service: str) -> dict:
        """One fresh instance of a voice service; HandoffConflict (with a code) otherwise."""

    @abstractmethod
    async def prepare_tts_restart(self) -> dict:
        """The exact, policy-checked TTS restart snapshot; refuses anything else."""

    @abstractmethod
    async def dispatch_tts_restart(self, snapshot: dict, *, key: str) -> dict: ...

    @abstractmethod
    async def prepare_tts_power(self, action: str) -> dict:
        """TASK-1678: the exact, policy-checked TTS stop (sleep) or start (wake) snapshot."""

    @abstractmethod
    async def dispatch_tts_power(self, action: str, snapshot: dict, *, key: str) -> dict: ...

    @abstractmethod
    async def job_by_key(self, key: str) -> dict | None:
        """The job's status, read without reconciling it."""


class GpuHandoff:
    def __init__(self, store: GpuHandoffStore, adapter: HandoffAdapter, *, poll_interval: float = 1,
                 job_timeout: float = 150, health_timeout: float = 300, drain_timeout: float = 1800):
        self.store, self.adapter = store, adapter
        self.poll_interval, self.job_timeout = poll_interval, job_timeout
        self.health_timeout, self.drain_timeout = health_timeout, drain_timeout

    @staticmethod
    def _check(observed: dict, *, stopped: tuple[str, ...] = (), lease: str | None = None,
               original: dict | None = None) -> None:
        gpu, model, voice, services = (observed[k] for k in ("gpu", "model", "voice", "services"))
        if gpu.get("ready") is not True or not isinstance(gpu.get("uuid"), str) or not gpu["uuid"].startswith("GPU-"):
            raise HandoffConflict("GPU driver telemetry unavailable")
        try:
            age = (datetime.now(UTC) - datetime.fromisoformat(gpu["observed_at"])).total_seconds()
            total, free = gpu["total_mib"], gpu["free_mib"]
            valid = (0 <= age <= 15 and type(total) is int and type(free) is int and 0 <= free <= total and total > 0)
        except (TypeError, ValueError, KeyError):
            valid = False
        if not valid:
            raise HandoffConflict("GPU telemetry is stale or invalid")
        if (model.get("installed") is not True or model.get("worker_ready") is not True
                or model.get("resident") is not False or model.get("worker_uncertain") is not False
                or model.get("active") is not False or type(model.get("queued")) is not int or model["queued"] != 0):
            raise HandoffConflict("Wan installation/worker is unavailable, busy or uncertain")
        if (type(voice.get("active_count")) is not int or voice["active_count"] != 0
                or type(voice.get("active_gpu_work")) is not int or voice["active_gpu_work"] != 0):
            raise HandoffConflict("Active or unverified voice work blocks handoff")
        if lease is None:
            if voice.get("parked") is not False:
                raise HandoffConflict("Voice admission is already parked")
        elif voice.get("parked") is not True or voice.get("park_id") != lease:
            raise HandoffConflict("Voice park lease was lost; do not stop services")
        for service in ("stt", "tts"):
            current = services[service]
            if not current.get("id"):
                raise HandoffConflict("Moshi container identity is unavailable")
            if service in stopped:
                if current.get("running") is not False or current.get("status") not in ("exited", "created"):
                    raise HandoffConflict("Moshi stop has not been verified")
            elif current.get("running") is not True or current.get("health") != "healthy":
                raise HandoffConflict("Moshi source services are not healthy")
            if original and current["id"] != original["services"][service]["id"]:
                raise HandoffConflict("Moshi container changed since confirmation")
        if original and (gpu["uuid"] != original["gpu"]["uuid"] or total != original["gpu"]["total_mib"]):
            raise HandoffConflict("GPU changed since confirmation")
        # Calibration is experimental, NOT a guessed peak. Require essentially
        # exclusive capacity before reserving it; never test under Moshi's load.
        if len(stopped) == 2 and (free < total - 2048 or (original and free <= original["gpu"]["free_mib"])):
            raise HandoffConflict("GPU memory was not sufficiently released for isolated calibration")

    @staticmethod
    def _refuse_tts_fence(state) -> None:
        """A TTS restart, sleep or wake holds the GPU; an asleep TTS wakes first."""
        if state.phase == "tts_restarting":
            raise HandoffConflict("A TTS restart holds the GPU for voice", code="tts_restart_in_progress")
        if state.phase in TTS_POWER_PHASES:
            raise HandoffConflict("A TTS sleep or wake holds the GPU for voice", code="tts_power_in_progress")
        if state.owner == ASLEEP_OWNER:
            raise HandoffConflict("TTS is asleep; wake it before switching the GPU", code="tts_asleep")

    async def offer(self, *, user: str, expected_generation: int, calibration: bool) -> dict:
        if calibration is not True:
            raise HandoffConflict("Ordinary video needs a measured profile; explicitly request first-render calibration")
        state = await asyncio.to_thread(self.store.status)
        self._refuse_tts_fence(state)
        if state.owner not in ("unknown", "voice") or state.phase not in ("idle", "offered"):
            raise HandoffConflict("GPU ownership requires reconciliation")
        if await asyncio.to_thread(self.store.active_video_jobs):
            raise HandoffConflict("Active video claims block switching")
        observed = await self.adapter.observe()
        self._check(observed)
        snapshots = await self.adapter.prepare_operations()
        await self.adapter.check_operations(snapshots)
        plan = {"user": user, "target": "video_calibration", "observed": observed, "operations": snapshots,
                "calibration_profile": CALIBRATION_PROFILE}
        token, offered = await asyncio.to_thread(
            self.store.offer, user=user, target="video_calibration", actions=ACTIONS,
            expected_generation=expected_generation, plan=plan,
        )
        prior = await asyncio.to_thread(self.store.calibration)
        measured = ("The first render re-measures memory against the last passing calibration."
                    if prior and prior.get("supported") else
                    "First-render memory is unmeasured; calibration may fail.")
        return {"token": token, "generation": offered.generation, "expires_at": offered.expires_at,
                "target": "video_calibration", "actions": list(ACTIONS),
                "operations": list(STOP_OPERATIONS), "calibration_profile": CALIBRATION_PROFILE,
                "warning": f"Stops Moshi speech until a separate voice handoff. {measured} "
                           "Ordinary renders unlock once it passes."}

    async def confirm(self, *, user: str, token: str, expected_generation: int, approved: bool) -> dict:
        if approved is not True:
            raise HandoffConflict("Switch not approved; no service actions performed")
        plan = await asyncio.to_thread(self.store.plan, expected_generation)
        # Validate all policies and fresh observations BEFORE consuming consent or
        # touching voice. confirm's DB row lock arbitrates concurrent executors.
        await self.adapter.check_operations(plan["operations"])
        observed = await self.adapter.observe()
        self._check(observed, original=plan["observed"])
        await self.adapter.unload_chat_model()
        state = await asyncio.to_thread(self.store.confirm, user=user, token=token,
                                        expected_generation=expected_generation)
        generation = state.generation
        try:
            if state.actions != ACTIONS or state.target != "video_calibration" or plan["user"] != user:
                raise HandoffConflict("Unexpected transition plan")
            await asyncio.to_thread(self.store.begin_action, generation=generation, action="park_voice")
            lease = await self.adapter.park()
            await asyncio.to_thread(self.store.record_voice_lease, generation=generation, lease_id=lease)
            await asyncio.to_thread(self.store.finish_action, generation=generation, action="park_voice")
            for index, service in enumerate(("stt", "tts")):
                fresh = await self.adapter.observe()
                self._check(fresh, stopped=("stt",)[:index], lease=lease, original=observed)
                await self.adapter.check_operations(plan["operations"])
                action = f"stop_moshi_{service}"
                await self._run_operation(generation=generation, action=action, user=user,
                                          snapshot=plan["operations"][index], slug=STOP_OPERATIONS[index])
                # Receipt success alone isn't proof of released services/VRAM.
                fresh = await self.adapter.observe()
                self._check(fresh, stopped=("stt", "tts")[:index + 1], lease=lease, original=observed)
                await asyncio.to_thread(self.store.finish_action, generation=generation, action=action)
            await asyncio.to_thread(self.store.begin_action, generation=generation, action="verify_video_capacity")
            fresh = await self.adapter.observe()
            self._check(fresh, stopped=("stt", "tts"), lease=lease, original=observed)
            await asyncio.to_thread(self.store.finish_action, generation=generation, action="verify_video_capacity")
            completed = await asyncio.to_thread(self.store.complete, generation=generation, target="video_calibration")
            return {"owner": completed.owner, "generation": completed.generation,
                    "calibration_profile": plan["calibration_profile"], "ordinary_render_ready": False}
        except BaseException as exc:
            # Preserve parked voice, plan, cursor and job ID; never silently
            # replay a stop/start or reopen admission after an ambiguous outcome.
            try:
                await asyncio.shield(asyncio.to_thread(self.store.recover, generation=generation,
                    reason=f"Switch to video failed: {_reason(exc)}"))
            except HandoffConflict:
                pass  # Startup/another observer has already fenced the generation.
            raise

    async def _run_operation(self, *, generation: int, action: str, user: str, snapshot: dict, slug: str) -> None:
        """Record intent, dispatch the consented snapshot once, await its receipt."""
        await asyncio.to_thread(self.store.begin_action, generation=generation, action=action)
        job = await self.adapter.dispatch(snapshot, user=user, generation=generation)
        job_id = job["id"]
        await asyncio.to_thread(self.store.record_job, generation=generation, action=action, job_id=job_id)
        async with asyncio.timeout(self.job_timeout):
            while True:
                receipt = await self.adapter.job_status(job_id)
                if receipt.get("operation") != slug or receipt.get("id") != job_id:
                    raise HandoffConflict("Operation receipt does not match the planned action")
                if type(receipt.get("terminal")) is not bool:
                    raise HandoffConflict("Operation receipt has an invalid terminal state")
                if receipt["terminal"]:
                    if (receipt.get("state") != "succeeded" or type(receipt.get("exit_code")) is not int
                            or receipt["exit_code"] != 0):
                        raise HandoffConflict(f"{slug} failed; inspect ops job {job_id}")
                    return
                await asyncio.sleep(self.poll_interval)

    async def claim_resolution(self, *, job_id: str) -> dict:
        record = await asyncio.to_thread(self.store.resolved_video_claim, job_id)
        if record is None:
            raise HandoffConflict("No archived resolution for that video claim")
        return record

    async def resolve_video_claim(self, *, user: str, job_id: str, expected_generation: int,
                                  outcome: str, evidence: str, approved: bool,
                                  media_observation: dict | None) -> dict:
        """Operator-reviewed claim disposition; never infer a render's outcome."""
        if approved is not True:
            raise HandoffConflict("Claim resolution was not approved; no ledger change")
        state = await asyncio.to_thread(self.store.status)
        if state.owner != "voice" or state.phase != "idle" or state.generation != expected_generation:
            raise HandoffConflict("Restore voice and refresh GPU state before reviewing uncertain renders")
        observed = await self.adapter.observe()
        self._check_restorable(observed)
        if (observed["model"].get("resident") is not False
                or observed["voice"].get("parked") is not False
                or any(observed["services"][service].get("running") is not True
                       or observed["services"][service].get("health") != "healthy" for service in SERVICES)):
            raise HandoffConflict("Worker unload and healthy, open voice must be verified before resolving claims")
        media = media_observation or None
        if media and media.get("provider") != "local-video":
            raise HandoffConflict("Claim media record does not belong to local video")
        if outcome == "completed" and not (media and media.get("status") == "completed" and media.get("file_path")):
            raise HandoffConflict("Completed outcome requires a persisted local-video artifact")
        if outcome == "failed" and not (media and media.get("status") == "failed"):
            raise HandoffConflict("Failed outcome requires a terminal failed local-video record")
        if outcome == "unknown" and media and media.get("status") == "completed" and media.get("file_path"):
            raise HandoffConflict("A completed media artifact exists; inspect and resolve it as completed")
        record = {"gpu": {"uuid": observed["gpu"]["uuid"], "observed_at": observed["gpu"]["observed_at"]},
                  "model": {key: observed["model"].get(key) for key in ("resident", "active", "queued", "worker_uncertain")},
                  "services": {service: {key: observed["services"][service].get(key)
                                          for key in ("id", "running", "health")} for service in SERVICES},
                  "media": media}
        return await asyncio.to_thread(self.store.resolve_video_claim, job_id=job_id, user=user,
                                       expected_generation=expected_generation, outcome=outcome,
                                       evidence=evidence, observations=record)

    async def resume_video(self, *, user: str, expected_generation: int) -> dict:
        """Recovery toward video. Never clear an unresolved external operation."""
        state = await asyncio.to_thread(self.store.status)
        if state.phase != "recovery_required" or state.generation != expected_generation:
            raise HandoffConflict("GPU state changed; refresh and try again")
        await self._check_recovery_receipt(state)
        lease = await asyncio.to_thread(self.store.voice_lease)
        if not lease:
            raise HandoffConflict("No recorded voice pause to resume under; restore voice first")
        calibration = await asyncio.to_thread(self.store.calibration)
        if not (calibration and calibration.get("supported")):
            raise HandoffConflict("No passing memory calibration; restore voice, then switch to video")
        await self.adapter.unload_chat_model()
        observed = await self.adapter.observe()
        self._check(observed, stopped=SERVICES, lease=lease)
        state = await asyncio.to_thread(self.store.resume_video, expected_generation=expected_generation)
        logger.info("GPU resumed to video for %s after verification (generation %s)", user, state.generation)
        return {"owner": state.owner, "generation": state.generation}

    @staticmethod
    def _check_restore_telemetry(observed: dict) -> None:
        gpu = observed["gpu"]
        try:
            age = (datetime.now(UTC) - datetime.fromisoformat(gpu["observed_at"])).total_seconds()
            total, free = gpu["total_mib"], gpu["free_mib"]
            valid = (gpu.get("ready") is True and isinstance(gpu.get("uuid"), str)
                     and gpu["uuid"].startswith("GPU-") and 0 <= age <= 15
                     and type(total) is int and type(free) is int and 0 <= free <= total and total > 0)
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            raise HandoffConflict("GPU telemetry is stale or unavailable; do not transfer ownership")

    @staticmethod
    def _check_restorable(observed: dict, *, allow_busy: bool = False, recovery: bool = False) -> None:
        """Never reset a busy/uncertain worker; a consented drain can await it."""
        GpuHandoff._check_restore_telemetry(observed)
        model, voice, services = observed["model"], observed["voice"], observed["services"]
        if (not isinstance(model, dict) or type(model.get("active")) is not bool
                or type(model.get("queued")) is not int or model["queued"] < 0
                or type(model.get("worker_uncertain")) is not bool
                or (model["worker_uncertain"] and not recovery)):
            raise HandoffConflict("Video worker state is unavailable or uncertain; reconcile before switching")
        if not allow_busy and (model["active"] or model["queued"]):
            raise HandoffConflict("A local video render is still running; wait for it to finish")
        if (type(voice.get("active_count")) is not int or voice["active_count"] != 0
                or type(voice.get("active_gpu_work")) is not int or voice["active_gpu_work"] != 0):
            raise HandoffConflict("Active voice work blocks the switch")
        if any(not services[service].get("id") for service in SERVICES):
            raise HandoffConflict("Moshi container identity is unavailable")

    async def _check_restore_lease(self, observed: dict) -> str | None:
        lease = await asyncio.to_thread(self.store.voice_lease)
        voice = observed["voice"]
        if voice.get("parked") is True:
            if not lease or voice.get("park_id") != lease:
                raise HandoffConflict("Voice park lease was lost; do not reset the video worker")
        elif voice.get("parked") is not False:
            raise HandoffConflict("Voice admission state is unavailable")
        return lease

    async def _check_restore_admission(self, state, observed: dict) -> None:
        claims = await asyncio.to_thread(self.store.active_video_jobs)
        # A busy worker with no durable claims is not one of our accepted jobs.
        recovering = state.owner == "unknown" and state.phase in ("recovery_required", "offered")
        if state.owner in ("video", "video_calibration") and claims:
            self._check_restorable(observed, allow_busy=True)
        else:
            self._check_restorable(observed, recovery=recovering)
        await self._check_restore_lease(observed)
        if state.owner in ("video", "video_calibration") and observed["voice"].get("parked") is not True:
            raise HandoffConflict("Voice park lease was lost; reconcile before unloading Wan")
        if state.owner not in ("video", "video_calibration") and state.phase not in ("recovery_required", "offered"):
            raise HandoffConflict("Video ownership requires reconciliation")
        if state.owner in ("video", "video_calibration") and (observed["model"]["active"] or observed["model"]["queued"]) and not claims:
            raise HandoffConflict("Busy video worker has no durable claims; reconcile before switching")
        if state.phase == "recovery_required" and (observed["model"]["active"] or observed["model"]["queued"]):
            raise HandoffConflict("A video render may still be running; do not reset its worker")


    async def _check_recovery_receipt(self, state) -> dict | None:
        """A missing dispatch response is not evidence that the op never ran."""
        if state.phase != "recovery_required" or state.pending_action not in OPS_ACTIONS:
            return None
        actions = state.actions
        index = state.next_action
        if index >= len(actions) or actions[index] != state.pending_action:
            raise HandoffConflict("Recovery cursor is inconsistent; inspect the stored transition")
        slug = (START_OPERATIONS if state.target == "voice" else STOP_OPERATIONS)[
            0 if state.pending_action.endswith("stt") else 1]
        receipt = (await self.adapter.job_status(state.last_job_id) if state.last_job_id
                   else await self.adapter.find_operation(generation=state.generation - 1, slug=slug))
        if (not isinstance(receipt, dict) or receipt.get("operation") != slug
                or (state.last_job_id and receipt.get("id") != state.last_job_id)
                or receipt.get("terminal") is not True
                or receipt.get("state") not in ("succeeded", "failed")
                or (receipt.get("state") == "succeeded" and receipt.get("exit_code") != 0)):

            raise HandoffConflict(f"Outcome of {slug} is unverified; inspect its ops receipt before restoring voice")
        return {"action": state.pending_action, "job_id": receipt["id"], "state": receipt.get("state")}

    async def offer_restore(self, *, user: str, expected_generation: int) -> dict:
        state = await asyncio.to_thread(self.store.status)
        self._refuse_tts_fence(state)
        if state.phase in ("transitioning", "draining"):
            raise HandoffConflict("A GPU switch is already running")
        observed = await self.adapter.observe()
        await self._check_restore_admission(state, observed)
        receipt = await self._check_recovery_receipt(state)
        if any(observed["services"][s].get("running") is not False
               and observed["services"][s].get("health") == "unhealthy" for s in SERVICES):
            raise HandoffConflict("A running Moshi service is unhealthy; inspect it before restoring voice")
        snapshots = await self.adapter.prepare_operations(START_OPERATIONS)
        await self.adapter.check_operations(snapshots, START_OPERATIONS)
        # A service already running must be verified, not started a second time.
        # In particular, a lost ops response may describe a successful start.
        starts = tuple(service for service in SERVICES if observed["services"][service].get("running") is False)
        actions = ("reset_video_worker", *(f"start_moshi_{s}" for s in starts),
                   "verify_voice", "unpark_voice")
        plan = {"user": user, "target": "voice", "observed": observed, "operations": snapshots,
                "recovery_receipt": receipt, "prior_error": state.last_error,
                "start_services": starts}
        token, offered = await asyncio.to_thread(
            self.store.offer, user=user, target="voice", actions=actions,
            expected_generation=expected_generation, plan=plan,
        )
        return {"token": token, "generation": offered.generation, "expires_at": offered.expires_at,
                "target": "voice", "actions": list(actions),
                "operations": [START_OPERATIONS[SERVICES.index(s)] for s in starts],
                "warning": "Accepted videos finish first; Wan unloads before missing Moshi services start. "
                           "Moshi may take a minute or two to load."}

    async def accept_restore(self, *, user: str, token: str, expected_generation: int, approved: bool) -> int:
        """Validate and consume consent synchronously; execution runs separately."""
        if approved is not True:
            raise HandoffConflict("Switch not approved; no service actions performed")
        plan = await asyncio.to_thread(self.store.plan, expected_generation)
        if plan.get("target") != "voice" or plan["user"] != user:
            raise HandoffConflict("Unexpected transition plan")
        await self.adapter.check_operations(plan["operations"], START_OPERATIONS)
        observed = await self.adapter.observe()
        await self._check_restore_admission(await asyncio.to_thread(self.store.status), observed)
        if (tuple(s for s in SERVICES if observed["services"][s].get("running") is False)
                != tuple(plan["start_services"]) or
                any(observed["services"][s].get("id") != plan["observed"]["services"][s].get("id")
                    for s in SERVICES)):
            raise HandoffConflict("Moshi state changed since the offer; request a fresh plan")
        await self.adapter.unload_chat_model()
        state = await asyncio.to_thread(self.store.confirm, user=user, token=token,
                                        expected_generation=expected_generation)
        expected_actions = ("reset_video_worker", *(f"start_moshi_{s}" for s in plan["start_services"]),
                            "verify_voice", "unpark_voice")
        if state.actions != expected_actions or state.target != "voice":
            await asyncio.to_thread(self.store.recover, generation=state.generation,
                                    reason="Unexpected restore plan")
            raise HandoffConflict("Unexpected transition plan")
        return state.generation

    async def execute_restore(self, *, user: str, generation: int) -> None:
        plan = await asyncio.to_thread(self.store.plan, generation - 1)
        try:
            state = await asyncio.to_thread(self.store.status)
            if state.generation != generation or state.phase not in ("draining", "transitioning"):
                raise HandoffConflict("Voice switch executor is no longer current")
            if state.phase == "draining":
                try:
                    async with asyncio.timeout(self.drain_timeout):
                        while True:
                            current = await asyncio.to_thread(self.store.status)
                            if current.phase != "draining" or current.generation != generation:
                                raise HandoffConflict("Video drain was interrupted; inspect accepted renders")
                            observed = await self.adapter.observe()
                            self._check_restorable(observed, allow_busy=True)
                            await self._check_restore_lease(observed)
                            if observed["voice"].get("parked") is not True:
                                raise HandoffConflict("Voice park lease was lost during video drain")
                            claims = await asyncio.to_thread(self.store.active_video_jobs)
                            if not claims and not observed["model"]["active"] and not observed["model"]["queued"]:
                                break
                            await asyncio.sleep(self.poll_interval)
                except TimeoutError as exc:
                    raise HandoffConflict("Video drain timed out; inspect accepted renders before restoring voice") from exc
                await asyncio.to_thread(self.store.finish_drain, generation=generation)
            else:
                observed = await self.adapter.observe()
                self._check_restorable(observed, recovery=state.owner == "unknown")
                await self._check_restore_lease(observed)
                if state.owner in ("video", "video_calibration") and observed["voice"].get("parked") is not True:
                    raise HandoffConflict("Voice park lease was lost before unloading Wan")
            await asyncio.to_thread(self.store.begin_action, generation=generation, action="reset_video_worker")
            await self.adapter.reset_video()
            await asyncio.to_thread(self.store.finish_action, generation=generation, action="reset_video_worker")
            for service in plan["start_services"]:
                index = SERVICES.index(service)
                action = f"start_moshi_{service}"
                await self._run_operation(generation=generation, action=action, user=user,
                                          snapshot=plan["operations"][index], slug=START_OPERATIONS[index])
                await asyncio.to_thread(self.store.finish_action, generation=generation, action=action)
            await asyncio.to_thread(self.store.begin_action, generation=generation, action="verify_voice")
            observed = await self._await_moshi_healthy(plan["observed"])
            await asyncio.to_thread(self.store.finish_action, generation=generation, action="verify_voice")
            await asyncio.to_thread(self.store.begin_action, generation=generation, action="unpark_voice")
            observed = await self.adapter.observe()
            self._check_restore_telemetry(observed)
            if any(observed["services"][s].get("running") is not True
                   or observed["services"][s].get("health") != "healthy" for s in SERVICES):
                raise HandoffConflict("Moshi health changed before reopening voice")
            lease = await self._check_restore_lease(observed)
            if (observed["voice"].get("active_count") != 0
                    or observed["voice"].get("active_gpu_work") != 0):
                raise HandoffConflict("Voice work changed during restore; do not reopen admission")
            if observed["voice"].get("parked") is True:
                await self.adapter.unpark(lease)
            await asyncio.to_thread(self.store.finish_action, generation=generation, action="unpark_voice")
            await asyncio.to_thread(self.store.complete, generation=generation, target="voice")
        except BaseException as exc:
            try:
                await asyncio.shield(asyncio.to_thread(self.store.recover, generation=generation,
                    reason=f"Switch to voice failed: {_reason(exc)}"))
            except HandoffConflict:
                pass
            raise

    async def _await_moshi_healthy(self, original: dict) -> dict:
        """Moshi loads its models after start; health, not the receipt, is proof."""
        try:
            async with asyncio.timeout(self.health_timeout):
                while True:
                    observed = await self.adapter.observe()
                    services = observed["services"]
                    if any(services[s]["id"] != original["services"][s]["id"] for s in SERVICES):
                        raise HandoffConflict("Moshi container changed during the switch")
                    if all(services[s].get("running") is True and services[s].get("health") == "healthy"
                           for s in SERVICES):
                        self._check_restore_telemetry(observed)
                        return observed
                    if any(services[s].get("health") == "unhealthy" or services[s].get("status") == "exited"
                           for s in SERVICES):
                        raise HandoffConflict("Moshi started but reports unhealthy; check its container logs")
                    await asyncio.sleep(self.poll_interval * 5)
        except TimeoutError as exc:
            raise HandoffConflict(f"Moshi did not become healthy within {int(self.health_timeout)}s") from exc


    # ── TTS restart (TASK-1171) ─────────────────────────────────────────────
    @staticmethod
    def _restart_key(request_id: str) -> str:
        if (not isinstance(request_id, str) or not 1 <= len(request_id) <= 64
                or not set(request_id) <= _REQUEST_ID_CHARS):
            raise HandoffConflict("request_id must be 1..64 URL-safe characters", code="args_invalid")
        return TTS_RESTART_KEY_PREFIX + request_id

    async def tts_restart(self, *, request_id: str) -> dict:
        """Restart TTS once while voice owns the GPU. The fence and the job
        commit together; a replay of ``request_id`` reads the same job."""
        key = self._restart_key(request_id)
        snapshot = await self.adapter.prepare_tts_restart()
        await self.adapter.dispatch_tts_restart(snapshot, key=key)
        return await self.tts_restart_status(request_id=request_id)

    async def tts_restart_status(self, *, request_id: str) -> dict:
        """Idempotent, and the only releaser of the TTS restart fence.

        Releases only on the job's own outcome: success with start evidence, a
        preflight refusal (never dispatched), or an uncertain end with start
        evidence. Anything else holds; no timeout releases it.
        """
        key = self._restart_key(request_id)
        job = await self.adapter.job_by_key(key)
        state = await asyncio.to_thread(self.store.status)
        held = state.phase == "tts_restarting" and state.tts_restart_key == key
        restart = {"request_id": request_id, "job_id": None, "job_state": None, "dispatched_at": None,
                   "observed_started_at": None, "observed_restart_count": None, "reason": None}
        if job is None:
            # The fence and the job commit atomically, so a held fence always has one.
            restart["reason"] = "awaiting_job" if held else "no_job"
            return {"outcome": "in_progress" if held else "refused", "restart": restart}
        restart.update(job_id=job["id"], job_state=job["state"], dispatched_at=job["dispatched_at"])
        if not held:
            return {"outcome": "released" if job["terminal"] else "in_progress", "restart": restart}
        if not job["terminal"]:
            restart["reason"] = "awaiting_job"
            return {"outcome": "in_progress", "restart": restart}
        never_dispatched = job["state"] == "failed" and job["dispatched_at"] is None
        if not never_dispatched:
            if job["state"] == "succeeded" and job["exit_code"] != 0 or (
                    job["state"] != "succeeded" and job["state"] not in _UNCERTAIN_STATES):
                restart["reason"] = "awaiting_start_evidence"
                return {"outcome": "held", "restart": restart}
            restart["reason"] = await self._start_evidence(restart, job["dispatched_at"])
            if restart["reason"] is not None:
                return {"outcome": "held", "restart": restart}
        try:
            await asyncio.to_thread(self.store.release_tts_restart, key)
        except HandoffConflict:
            pass  # A concurrent status read released it first.
        return {"outcome": "released", "restart": restart}

    # ── TTS idle sleep and wake (TASK-1678) ─────────────────────────────────
    _POWER = {"sleep": (TTS_SLEEP_KEY_PREFIX, "tts_sleeping", "voice", ASLEEP_OWNER),
              "wake": (TTS_WAKE_KEY_PREFIX, "tts_waking", ASLEEP_OWNER, "voice")}

    def _power_key(self, action: str, request_id: str) -> str:
        if action not in self._POWER:
            raise HandoffConflict("action must be sleep or wake", code="args_invalid")
        return self._POWER[action][0] + self._restart_key(request_id)[len(TTS_RESTART_KEY_PREFIX):]

    async def tts_power(self, *, action: str, request_id: str) -> dict:
        """Stop (sleep) or start (wake) TTS once under its own fence. The fence
        and the job commit together; a replay of ``request_id`` reads the same job."""
        key = self._power_key(action, request_id)
        snapshot = await self.adapter.prepare_tts_power(action)
        await self.adapter.dispatch_tts_power(action, snapshot, key=key)
        return await self.tts_power_status(action=action, request_id=request_id)

    async def tts_power_status(self, *, action: str, request_id: str) -> dict:
        """Idempotent, and the only releaser of a TTS sleep/wake fence.

        A never-dispatched job returns the GPU to its source owner. Otherwise
        only container evidence moves it: TTS stopped → ``asleep``; one fresh,
        API-started TTS instance → ``voice``. Readiness of the model itself is
        the voice backend's to prove (Moshi's own listener, not Docker health).
        Anything else holds; no timeout releases it.
        """
        key = self._power_key(action, request_id)
        _, phase, source, target = self._POWER[action]
        job = await self.adapter.job_by_key(key)
        state = await asyncio.to_thread(self.store.status)
        held = state.phase == phase and state.tts_restart_key == key
        power = {"action": action, "request_id": request_id, "job_id": None, "job_state": None,
                 "dispatched_at": None, "observed_started_at": None, "observed_restart_count": None,
                 "reason": None}
        if job is None:
            power["reason"] = "awaiting_job" if held else "no_job"
            return {"outcome": "in_progress" if held else "refused", "owner": state.owner, "power": power}
        power.update(job_id=job["id"], job_state=job["state"], dispatched_at=job["dispatched_at"])
        if not held:
            return {"outcome": "released" if job["terminal"] else "in_progress", "owner": state.owner,
                    "power": power}
        if not job["terminal"]:
            power["reason"] = "awaiting_job"
            return {"outcome": "in_progress", "owner": state.owner, "power": power}
        owner = source
        if not (job["state"] == "failed" and job["dispatched_at"] is None):
            if job["state"] == "succeeded" and job["exit_code"] != 0 or (
                    job["state"] != "succeeded" and job["state"] not in _UNCERTAIN_STATES):
                power["reason"] = "awaiting_evidence"
                return {"outcome": "held", "owner": state.owner, "power": power}
            power["reason"] = await (self._stop_evidence(power) if action == "sleep"
                                     else self._wake_evidence(power, job["dispatched_at"]))
            if power["reason"] is not None:
                return {"outcome": "held", "owner": state.owner, "power": power}
            owner = target
        try:
            state = await asyncio.to_thread(self.store.release_tts_power, key, owner=owner)
        except HandoffConflict:
            state = await asyncio.to_thread(self.store.status)  # A concurrent read released it first.
        return {"outcome": "released", "owner": state.owner, "power": power}

    async def _stop_evidence(self, power: dict) -> str | None:
        """None when the one TTS instance is stopped; else the hold reason."""
        try:
            observed = await self.adapter.observe_service("tts")
        except HandoffConflict as exc:
            return "ambiguous_instances" if exc.code == "ambiguous_instances" else "observation_unavailable"
        power.update(observed_started_at=observed.get("started_at"),
                     observed_restart_count=observed.get("restart_count"))
        if observed.get("running") is not False or observed.get("status") not in ("exited", "created"):
            return "awaiting_stop_evidence"
        return None

    async def _wake_evidence(self, power: dict, dispatched_at: str) -> str | None:
        """None when exactly one TTS instance is running and not unhealthy.

        A wake only needs TTS up; unlike a restart it need not prove this job
        started it. TTS that is already running (started by hand, or restarted
        by Docker's policy after a crash) used to hold the wake forever on
        ``awaiting_start_evidence`` / ``policy_restart_observed``, leaving voice
        silent with Moshi listening (TASK-2833). Health ``starting`` is enough:
        the voice backend waits for Moshi itself."""
        try:
            observed = await self.adapter.observe_service("tts")
        except HandoffConflict as exc:
            return "ambiguous_instances" if exc.code == "ambiguous_instances" else "observation_unavailable"
        power.update(observed_started_at=observed.get("started_at"),
                     observed_restart_count=observed.get("restart_count"))
        if observed.get("running") is not True or observed.get("health") not in ("healthy", "starting", None):
            return "unhealthy"
        return None

    async def _start_evidence(self, restart: dict, dispatched_at: str, *,
                              healthy: tuple = ("healthy",)) -> str | None:
        """None when exactly one fresh TTS instance started after the job's
        dispatch by an API start (restart count reset to 0); else the hold reason."""
        try:
            observed = await self.adapter.observe_service("tts")
        except HandoffConflict as exc:
            return "ambiguous_instances" if exc.code == "ambiguous_instances" else "observation_unavailable"
        restart.update(observed_started_at=observed.get("started_at"),
                       observed_restart_count=observed.get("restart_count"))
        if observed.get("running") is not True or observed.get("health") not in healthy:
            return "unhealthy"
        count = observed.get("restart_count")
        if type(count) is not int:
            return "observation_unavailable"
        if count != 0:
            return "policy_restart_observed"
        try:
            started = datetime.fromisoformat(observed["started_at"])
            dispatched = datetime.fromisoformat(dispatched_at)
        except (KeyError, TypeError, ValueError):
            return "awaiting_start_evidence"
        if started.tzinfo is None or dispatched.tzinfo is None or started <= dispatched:
            return "awaiting_start_evidence"
        return None


def _reason(exc: BaseException) -> str:
    detail = str(exc).strip()
    return f"{detail[:400]}" if detail else type(exc).__name__
