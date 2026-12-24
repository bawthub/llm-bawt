"""The one check that a GPU reading is fresh and usable. Fails closed."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

MAX_AGE_SECONDS = 15


@dataclass(frozen=True)
class GpuReading:
    uuid: str
    total_mib: int
    free_mib: int


def parse_telemetry(gpu: object) -> GpuReading:
    """The reading in a ``/gpu/telemetry`` answer; ValueError says why it can't be used."""
    if not isinstance(gpu, dict) or gpu.get("ready") is not True:
        raise ValueError("GPU driver telemetry unavailable")
    uuid, total, free = gpu.get("uuid"), gpu.get("total_mib"), gpu.get("free_mib")
    try:
        # A time without a zone can't be compared, so it is invalid too.
        age = (datetime.now(UTC) - datetime.fromisoformat(gpu["observed_at"])).total_seconds()
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError("GPU telemetry values are invalid") from None
    if not 0 <= age <= MAX_AGE_SECONDS:
        raise ValueError("GPU telemetry is stale")
    if (type(total) is not int or type(free) is not int or not 0 <= free <= total or total == 0
            or not isinstance(uuid, str) or not uuid.startswith("GPU-")):
        raise ValueError("GPU telemetry values are invalid")
    return GpuReading(uuid=uuid, total_mib=total, free_mib=free)
