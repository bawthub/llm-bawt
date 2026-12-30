"""The Usage page's charges take 92 local calendar days, which can be an hour longer than 92 times 24."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from llm_bawt.service.routes import usage


@pytest.mark.parametrize(("length", "status"), [
    (timedelta(days=92, hours=1), 503),  # allowed: only the missing store stops it
    (timedelta(days=92, hours=2), 400),
    (timedelta(0), 400),
])
def test_period_limit(monkeypatch, length, status):
    service = SimpleNamespace(_turn_log_store=SimpleNamespace(engine=None))
    monkeypatch.setattr(usage, "get_service", lambda: service)
    start = datetime(2026, 9, 1, 4, tzinfo=timezone.utc)
    with pytest.raises(HTTPException) as refused:
        usage.get_charges(start, start + length)
    assert refused.value.status_code == status
