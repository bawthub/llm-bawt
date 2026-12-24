"""Immutable, bounded health snapshots. Readers never touch Docker or the DB."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
import json
from threading import Condition, Lock
import time

STALE_SECONDS = 30.0
FUTURE_TOLERANCE_SECONDS = 5.0
MAX_CONTAINERS = 1000
# TASK-1169 S2a: bounds on the /v1/health/services service set. The catalog
# and the inventory are each bounded at collection; the union is bounded
# again at read time so the consumers' 512 KiB body limit always holds. The
# envelope around the services list is under 1 KiB.
MAX_SERVICES = 256
MAX_SERVICES_BODY_BYTES = 512 * 1024 - 1024


@dataclass(frozen=True)
class SampleTime:
    wall: datetime
    monotonic: float

    @property
    def iso(self):
        return self.wall.isoformat()


@dataclass(frozen=True)
class ContainerObservation:
    name: str
    state: str
    health: str | None
    started_at: str | None
    # TASK-1169 S1c: typed Compose identity (None when the container has no
    # valid project/service labels) and an opaque instance id derived from
    # the Docker Id. The raw Id and the labels dict are never kept.
    project: str | None = None
    service: str | None = None
    instance_id: str | None = None
    # TASK-1171: Docker's RestartCount. An API start/restart resets it to 0
    # and only a restart-policy restart increments it, so consumers can tell
    # an operator restart from a crash recovery. None when not reported.
    restart_count: int | None = None

    def to_api(self):
        """The /v1/health/containers row; its shape is frozen for consumers."""
        return {"name": self.name, "state": self.state, "health": self.health,
                "startedAt": self.started_at}

    def instance_api(self):
        return {"instanceId": self.instance_id, **self.to_api(), "restartCount": self.restart_count}


@dataclass(frozen=True)
class HealthSample:
    sampled: SampleTime
    status: str
    reason: str | None = None
    containers: tuple[ContainerObservation, ...] = ()


@dataclass(frozen=True)
class ExecutorModeSample:
    """Optional diagnostics; never an independent /health/ready gate.

    The oldest child start is monotonic. Labels contain only first-party
    capability names and booleans, never Docker label values or worker IDs.
    """

    sampled: SampleTime
    status: str
    reason: str | None = None
    live_children: int | None = None
    bound: int | None = None
    oldest_started: float | None = None
    worker_image_available: bool | None = None
    capability_labels: tuple[tuple[str, bool], ...] = ()

    def to_api(self, mode: str, *, now: SampleTime, unavailable: str | None):
        fresh = unavailable is None
        body = {"status": self.status if fresh else "down", "reason": unavailable or self.reason,
                "runtime": mode}
        if mode == "process":
            body.update({"liveChildren": self.live_children if fresh else None,
                         "bound": self.bound if fresh else None,
                         "oldestAgeSeconds": (max(0, round(now.monotonic - self.oldest_started, 3))
                                              if fresh and self.oldest_started is not None else None)})
        else:
            body.update({"workerImageAvailable": self.worker_image_available if fresh else None,
                         "capabilityLabels": (dict(self.capability_labels)
                                              if fresh and self.status == "ok" else None)})
        return body


@dataclass(frozen=True)
class ServiceCapability:
    """One enabled catalog operation that targets a service. ``args`` is the
    selector argument (name, value) for an enum-selected op, else empty."""

    operation: str
    action: str
    args: tuple[tuple[str, str], ...] = ()

    def to_api(self):
        return {"operation": self.operation, "action": self.action, "args": dict(self.args)}


@dataclass(frozen=True)
class ServiceTarget:
    project: str
    service: str
    capabilities: tuple[ServiceCapability, ...]

    @property
    def service_id(self):
        return f"{self.project}.{self.service}"

    def to_api(self, instances, *, capabilities_known=True):
        """One /v1/health/services entry. ``instances`` is a list or None;
        ``capabilities`` is None when the catalog snapshot is not fresh."""
        return {"id": self.service_id, "project": self.project, "service": self.service,
                "instances": instances,
                "capabilities": [c.to_api() for c in self.capabilities] if capabilities_known else None}


@dataclass(frozen=True)
class CatalogSample:
    """Services that enabled catalog ops target, read by the database worker."""

    sampled: SampleTime
    status: str
    reason: str | None = None
    services: tuple[ServiceTarget, ...] = ()


class OpsHealthState:
    """Locks protect pointer swaps only, never probing or serialization."""

    def __init__(self, *, clock=time.monotonic, utcnow=lambda: datetime.now(UTC)):
        self.clock, self.utcnow = clock, utcnow
        self._lock = Lock()
        # TASK-2105 S2: bumped on any content change (not a re-stamp), so
        # consumers wait for changes instead of polling the snapshots.
        self._changed = Condition(self._lock)
        # Seeded from the wall clock so a restart never reuses a version a
        # consumer already saw.
        self._version = time.time_ns() // 1_000_000
        initial = HealthSample(self.sample_time(), "down", "not yet collected")
        self._samples = dict.fromkeys(("database", "docker", "ops.executor", "reconciler.loop"), initial)
        # A dormant mode may be unconfigured while the other mode can run.
        self._modes = dict.fromkeys(("process", "isolated"),
                                    ExecutorModeSample(initial.sampled, "down", "not yet collected"))
        self._catalog = CatalogSample(initial.sampled, "down", "not yet collected")
        self._stopping = False

    def sample_time(self):
        return SampleTime(self.utcnow(), self.clock())

    def publish(self, name: str, sample: HealthSample):
        with self._lock:
            if name not in self._samples:
                raise ValueError("unknown health capability")
            if not self._stopping:
                self._swap(self._samples, name, sample)

    def confirm(self, name: str):
        """Re-stamp the last sample: its producer is mid-pass, not silent."""
        now = self.sample_time()
        with self._lock:
            if not self._stopping:
                self._samples[name] = replace(self._samples[name], sampled=now)

    def publish_mode(self, mode: str, sample: ExecutorModeSample):
        if mode not in ("process", "isolated"):
            raise ValueError("unknown executor mode")
        with self._lock:
            if not self._stopping:
                self._swap(self._modes, mode, sample)

    def publish_catalog(self, sample: CatalogSample):
        with self._lock:
            if not self._stopping:
                if replace(sample, sampled=self._catalog.sampled) != self._catalog:
                    self._bump()
                self._catalog = sample

    def confirm_catalog(self, now: SampleTime):
        """Re-stamp an ok catalog read that a live LISTEN proves current.

        The caller guarantees the read was taken while listening and no
        ``ops_catalog_changed`` notify arrived since; a failed read is never
        kept current, so it is retried instead."""
        with self._lock:
            if not self._stopping and self._catalog.status == "ok":
                self._catalog = replace(self._catalog, sampled=now)

    def _swap(self, table, key, sample):
        """Caller holds the lock. Notify only when more than ``sampled`` changed."""
        old = table[key]
        if type(old) is not type(sample) or replace(sample, sampled=old.sampled) != old:
            self._bump()
        table[key] = sample

    def _bump(self):
        self._version += 1
        self._changed.notify_all()

    def wait_for_change(self, seen: int, timeout: float) -> int:
        """Block until the version differs from ``seen``, stop, or timeout; return the version.

        Intentional: a sample aging out to stale (a hung collector) does not
        bump the version; consumers see it on their 60s reconciliation run."""
        with self._changed:
            self._changed.wait_for(lambda: self._version != seen or self._stopping, timeout)
            return self._version

    def confirm_docker(self, changed_after: SampleTime, now: SampleTime):
        """Re-stamp Docker-derived samples the live event stream proves current.

        Only samples collected at or after the last observed change (or the
        stream's connect) are re-stamped, so a pre-change snapshot is never
        kept fresh; anything older ages out to stale as before."""
        def fresh(sample):
            # Only ok samples: a failed collection must be retried, not kept current.
            return sample.status == "ok" and sample.sampled.monotonic >= changed_after.monotonic
        with self._lock:
            if self._stopping:
                return
            for name in ("docker", "ops.executor"):
                if fresh(self._samples[name]):
                    self._samples[name] = replace(self._samples[name], sampled=now)
            if fresh(self._modes["isolated"]):
                self._modes["isolated"] = replace(self._modes["isolated"], sampled=now)

    def catalog_ok(self):
        """True when the last catalog read succeeded."""
        with self._lock:
            return self._catalog.status == "ok"

    def docker_ok(self):
        """True when the last docker, ops.executor and isolated publishes were ok."""
        with self._lock:
            return (self._samples["docker"].status == "ok"
                    and self._samples["ops.executor"].status == "ok"
                    and self._modes["isolated"].status == "ok")

    def stop(self):
        with self._lock:
            self._stopping = True
            self._bump()

    def _read(self):
        with self._lock:
            return self._samples.copy(), self._modes.copy(), self._stopping

    def _read_services(self):
        with self._lock:
            return self._samples["docker"], self._catalog, self._stopping

    def _unavailable_reason(self, sample, now, stopping):
        if stopping:
            return "ops reconciler is shutting down"
        age = now.monotonic - sample.sampled.monotonic
        wall_age = (now.wall - sample.sampled.wall).total_seconds()
        if age > STALE_SECONDS or wall_age > STALE_SECONDS:
            return "observation stale (older than 30 seconds)"
        if wall_age < -FUTURE_TOLERANCE_SECONDS:
            return "observation timestamp is in the future"
        return None

    def silent(self, max_age: float) -> list[str]:
        """Producers that have published nothing for ``max_age`` seconds.

        A published "down" is a reported outage, not silence; only a producer
        that stopped publishing at all (a stuck thread) is listed. Monotonic
        time only, so wall-clock steps never trip it."""
        samples, _modes, stopping = self._read()
        if stopping:
            return []
        now = self.clock()
        return sorted(name for name, sample in samples.items()
                      if now - sample.sampled.monotonic > max_age)

    def ready(self):
        samples, modes, stopping = self._read()
        now = self.sample_time()
        checks = []
        for name, sample in samples.items():
            unavailable = self._unavailable_reason(sample, now, stopping)
            status = "down" if unavailable else sample.status
            check = {"name": name, "status": status, "reason": unavailable or sample.reason}
            if name == "ops.executor":
                check["modes"] = {mode: modes[mode].to_api(
                    mode, now=now, unavailable=self._unavailable_reason(modes[mode], now, stopping))
                    for mode in ("process", "isolated")}
            checks.append(check)
        # Diagnostic modes never change the four existing readiness gates.
        status = max((c["status"] for c in checks), key={"ok": 0, "degraded": 1, "down": 2}.__getitem__)
        return (200 if status == "ok" else 503), {
            "status": status, "checkedAt": min(s.sampled.wall for s in samples.values()).isoformat(),
            "checks": checks,
        }

    def containers(self):
        samples, _, stopping = self._read()
        sample = samples["docker"]
        reason = self._unavailable_reason(sample, self.sample_time(), stopping) or sample.reason
        ok = sample.status == "ok" and reason is None
        return (200 if ok else 503), {
            "schemaVersion": 1, "checkedAt": sample.sampled.iso,
            "status": "ok" if ok else "down", "reason": reason,
            "containers": [c.to_api() for c in sample.containers] if ok else [],
        }

    def services(self, service_id: str | None = None):
        """TASK-1169 S1c/S2a: ``/v1/health/services[/{id}]``.

        The service set is every catalog target together with every Compose
        service the inventory observes (S2a); a service no enabled op targets
        has ``capabilities: []``. 200 needs a fresh inventory and a fresh
        catalog; otherwise 503 with ``inventoryFresh``/``catalogFresh``
        saying which half is usable. ``observedAt`` is the older sample start;
        ``inventoryObservedAt``/``catalogObservedAt`` date each half:

        * stale catalog: the observed services are listed with real
          ``instances`` and ``capabilities: null`` (actions unknown);
        * stale inventory: the catalogued services are listed with
          ``instances: null`` (``[]`` stays "observed, none present");
        * both stale: ``services`` is null.

        Containers without valid Compose labels are counted in
        ``unlabeledCount``, never listed. A union past ``MAX_SERVICES`` or the
        body budget fails the inventory half closed rather than truncating.
        """
        inventory, catalog, stopping = self._read_services()
        now = self.sample_time()

        def unavailable(sample):
            return self._unavailable_reason(sample, now, stopping) or (
                None if sample.status == "ok" else sample.reason)

        inventory_reason, catalog_reason = unavailable(inventory), unavailable(catalog)
        catalog_ok = catalog_reason is None
        instances: dict[tuple[str, str], list[ContainerObservation]] = {}
        unlabeled = 0
        for container in inventory.containers if inventory_reason is None else ():
            if container.project is None or container.service is None:
                unlabeled += 1
            else:
                instances.setdefault((container.project, container.service), []).append(container)

        def entries(inventory_ok):
            targets = {(t.project, t.service): t for t in catalog.services} if catalog_ok else {}
            if inventory_ok:
                for key in instances:
                    targets.setdefault(key, ServiceTarget(*key, ()))
            return [
                t.to_api([c.instance_api() for c in instances.get(key, [])] if inventory_ok else None,
                         capabilities_known=catalog_ok)
                for key, t in sorted(targets.items(), key=lambda item: item[1].service_id)]

        rendered = None
        if inventory_reason is None:
            rendered = entries(True)
            if (len(rendered) > MAX_SERVICES or len(json.dumps(
                    rendered, separators=(",", ":")).encode()) > MAX_SERVICES_BODY_BYTES):
                inventory_reason, rendered = "service inventory exceeds bounded snapshot", None
        inventory_ok = inventory_reason is None
        if rendered is None:
            # Catalog-only (or nothing): bounded by the catalog's own budget.
            rendered = entries(False) if catalog_ok else None

        fresh = inventory_ok and catalog_ok
        body = {
            "schemaVersion": 1,
            "observedAt": min(inventory.sampled.wall, catalog.sampled.wall).isoformat(),
            # Per-half sample starts: a consumer judges each half's age on its
            # own, so a fresh inventory is never dated by an aged catalog.
            "inventoryObservedAt": inventory.sampled.wall.isoformat(),
            "catalogObservedAt": catalog.sampled.wall.isoformat(),
            "fresh": fresh,
            "inventoryFresh": inventory_ok,
            "catalogFresh": catalog_ok,
            "reason": inventory_reason or catalog_reason,
            "unlabeledCount": unlabeled if inventory_ok else None,
        }
        code = 200 if fresh else 503
        if service_id is None:
            body["services"] = rendered
            return code, body
        found = next((e for e in rendered or () if e["id"] == service_id), None)
        if found is None and fresh:
            return 404, {"error": "not found"}
        # Not fresh: an id missing from the usable half is unknown, not absent.
        body["service"] = found
        return code, body
