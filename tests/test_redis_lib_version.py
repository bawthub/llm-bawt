"""TASK-2665: new Redis connections must not read package metadata per connection."""

from __future__ import annotations

from importlib import metadata

import pytest
import redis.asyncio as aioredis
import redis.utils as redis_utils
from redis.driver_info import DriverInfo

from llm_bawt.utils.redis_lib_version import pin_redis_lib_version


@pytest.fixture
def restore_get_lib_version():
    original = redis_utils.get_lib_version
    yield original
    redis_utils.get_lib_version = original


def test_pin_resolves_once_and_connections_skip_metadata(restore_get_lib_version, monkeypatch):
    expected = metadata.version("redis")
    assert pin_redis_lib_version() == expected

    def fail(*_args, **_kwargs):
        raise AssertionError("importlib.metadata read after the version was pinned")

    monkeypatch.setattr(metadata, "version", fail)
    # Both the sync and asyncio connection paths build a DriverInfo per connection.
    assert DriverInfo().lib_version == expected
    client = aioredis.Redis(host="127.0.0.1", port=1)
    connection = client.connection_pool.make_connection()
    assert connection.driver_info.lib_version == expected


def test_pin_is_idempotent(restore_get_lib_version):
    first = pin_redis_lib_version()
    pinned_fn = redis_utils.get_lib_version
    assert pin_redis_lib_version() == first
    assert redis_utils.get_lib_version is pinned_fn
