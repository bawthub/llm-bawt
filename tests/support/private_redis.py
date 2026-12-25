"""A real Redis owned by the test module, on a Unix socket."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import uuid

import pytest
import redis
from redis.exceptions import ConnectionError, TimeoutError


@pytest.fixture(scope="module")
def private_redis(tmp_path_factory):
    """Test-owned Redis only: no TCP port, inherited URL or persisted data."""
    executable = shutil.which("redis-server")
    directory = tmp_path_factory.mktemp("terminal-redis")
    socket = directory / "redis.sock"
    log = directory / "redis.log"
    container = None
    if executable is not None:
        command = [
            executable, "--port", "0", "--unixsocket", str(socket),
            "--unixsocketperm", "700", "--save", "", "--appendonly", "no",
            "--dir", str(directory), "--loglevel", "warning",
        ]
    else:
        if shutil.which("docker") is None:
            pytest.fail("private Redis tests require redis-server or Docker")
        container = f"private-redis-test-{uuid.uuid4().hex}"
        command = [
            "docker", "run", "--rm", "--network", "none", "--name", container,
            "--user", f"{os.getuid()}:{os.getgid()}", "--memory", "128m", "--cpus", "1",
            "--mount", f"type=bind,source={directory},target=/data",
            "redis@sha256:8da19c7399dca900c6822a1cf30f9d2285585e2c4b457ff4095b0f4500054d3f",
            "redis-server", "--port", "0", "--unixsocket", "/data/redis.sock",
            "--unixsocketperm", "700", "--save", "", "--appendonly", "no",
            "--dir", "/data", "--loglevel", "warning",
        ]
    with log.open("wb") as output:
        process = subprocess.Popen(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        probe = redis.Redis(
            unix_socket_path=str(socket),
            socket_timeout=0.1,
            socket_connect_timeout=0.1,
        )
        try:
            # Readiness polling, not an assertion about scheduler timing.
            deadline = time.monotonic() + 30
            while True:
                if process.poll() is not None:
                    pytest.fail(f"private Redis exited: {log.read_text()}")
                try:
                    if probe.ping():
                        break
                except (ConnectionError, TimeoutError):
                    pass
                if time.monotonic() >= deadline:
                    pytest.fail(f"private Redis did not become ready: {log.read_text()}")
                time.sleep(0.01)
            yield str(socket)
        finally:
            probe.close()
            if container is not None:
                subprocess.run(
                    ["docker", "stop", "--time", "5", container],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                )
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            if container is not None:
                subprocess.run(
                    ["docker", "rm", "--force", container],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                )
