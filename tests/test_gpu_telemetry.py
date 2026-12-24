from datetime import UTC, datetime, timedelta

import pytest

from llm_bawt.media.gpu_telemetry import GpuReading, parse_telemetry


def _reading(age=1.0, **changes):
    """Built inside each test: a reading made at import is stale by the time a long run reaches it."""
    return {"ready": True, "uuid": "GPU-test", "total_mib": 16303, "free_mib": 1000,
            "observed_at": (datetime.now(UTC) - timedelta(seconds=age)).isoformat(), **changes}


def test_a_fresh_reading_is_returned():
    assert parse_telemetry(_reading()) == GpuReading("GPU-test", 16303, 1000)


@pytest.mark.parametrize("gpu, why", [
    (None, "unavailable"), ({}, "unavailable"), (dict(ready=1), "unavailable"),
    (dict(age=60), "stale"), (dict(age=-60), "stale"),
    (dict(observed_at="2026-01-01T00:00:00"), "invalid"), (dict(observed_at=None), "invalid"),
    (dict(uuid=None), "invalid"), (dict(uuid="0"), "invalid"),
    (dict(total_mib=0, free_mib=0), "invalid"), (dict(free_mib=True), "invalid"),
    (dict(free_mib=-1), "invalid"), (dict(free_mib=16304), "invalid"),
    (dict(free_mib=float("nan")), "invalid"),
])
def test_an_unusable_reading_says_why(gpu, why):
    with pytest.raises(ValueError, match=why):
        parse_telemetry(_reading(**gpu) if gpu else gpu)
