"""TASK-2699: the test_run ops action (spec, args, container shape, worker flow)."""
from __future__ import annotations

import json

import pytest

from llm_bawt.ops import executor, seeds, test_run

SHA = "a" * 40


def _spec(**over):
    spec = {"action": "test_run", "repo": "sample", "source_path": "/srv/sample",
            "toolchain_image": "sample-toolchain:1",
            "suites": {"gate": [{"name": "unit", "targets": ["ci-unit"]},
                                {"name": "db", "targets": ["ci-db"], "postgres": True}]}}
    spec.update(over)
    return spec


def test_validate_spec_accepts_and_routes_through_executor():
    assert executor.validate_spec(json.dumps(_spec()))["repo"] == "sample"


@pytest.mark.parametrize("bad", [
    {"source_path": "relative"}, {"source_path": "/a/../b"}, {"suites": {}},
    {"suites": {"gate": [{"name": "x", "targets": []}]}},
    {"suites": {"gate": [{"name": "x", "targets": ["ok; rm -rf /"]}]}},
    {"suites": {"gate": [{"name": "x", "targets": ["a"]}, {"name": "x", "targets": ["b"]}]}},
    {"extra": 1},
])
def test_validate_spec_refuses(bad):
    with pytest.raises(ValueError):
        test_run.validate_spec(_spec(**bad))


@pytest.mark.parametrize("args", [
    {"commit": "abc", "suite": "gate"}, {"commit": SHA, "suite": "nope"},
    {"commit": SHA}, {"commit": SHA, "suite": "gate", "extra": 1}, {"commit": SHA.upper(), "suite": "gate"},
])
def test_validate_args_refuses(args):
    with pytest.raises(ValueError):
        test_run.validate_args(_spec(), args)


def test_suite_container_is_sealed():
    body = test_run.suite_body(_spec(), {"name": "unit", "targets": ["ci-unit"]}, "job1", "vol", "net", None)
    host = body["HostConfig"]
    assert body["Entrypoint"][:2] == ["/usr/bin/env", "-i"]
    assert not any(e.startswith(("MAKEFLAGS", "MFLAGS", "MAKELEVEL")) for e in body["Entrypoint"])
    assert host["Privileged"] is False and host["CapDrop"] == ["ALL"]
    assert all("docker.sock" not in str(m) for m in host["Mounts"])
    assert host["Memory"] == 6144 * 1024 * 1024 and body["Cmd"] == ["ci-unit"]


def test_export_mounts_checkout_read_only_without_network():
    body = test_run.export_body(_spec(), SHA, "job1", "vol")
    repo = [m for m in body["HostConfig"]["Mounts"] if m["Target"] == "/repo"][0]
    assert repo["ReadOnly"] is True and body["HostConfig"]["NetworkMode"] == "none"
    assert body["Cmd"] == [SHA]


class FakeStream:
    def __init__(self, data):
        self.data = data

    def read(self, *_):
        return self.data

    def close(self):
        pass


class FakeAPI:
    def __init__(self, exits):
        self.exits, self.calls, self.created, self.n = exits, [], {}, 0

    def request(self, method, path, body=None):
        self.calls.append((method, path))
        if path.startswith("/containers/create"):
            self.n += 1
            cid = f"c{self.n}"
            self.created[cid] = body
            return {"Id": cid}
        if path.endswith("/wait"):
            cid = path.split("/")[2]
            role = self.created[cid]["Labels"][test_run.RUN_LABEL]
            return {"StatusCode": self.exits.get(role, 0)}
        if path.endswith("/exec"):
            return {"Id": "e1"}
        if path.startswith("/exec/") and path.endswith("/json"):
            return {"ExitCode": 0}
        if path.endswith("/json"):
            return {"Name": "/pg-host"}
        return {}

    def attach_stream(self, cid):
        role = self.created[cid]["Labels"][test_run.RUN_LABEL]
        return FakeStream(b"tree0123\n" if role == "export" else b"ok\n")


def _snapshot(args=None):
    return {"spec": _spec(), "resolved_args": args or {"commit": SHA, "suite": "gate"}}


def test_run_worker_passes_and_cleans_up():
    api, receipt = FakeAPI({}), {}
    summary = test_run.run_worker(api, _snapshot(), "job1", receipt)
    result = receipt["test_run"]
    assert result["verdict"] == "PASSED" and "PASSED" in summary
    assert [j["name"] for j in result["jobs"]] == ["unit", "db"]
    assert result["key"] == f"sample:{SHA}:gate" and result["tree"] == "tree0123"
    db = [b for b in api.created.values() if b["Labels"][test_run.RUN_LABEL] == "job-db"][0]
    assert any(e.startswith("DATABASE_URL=postgresql://test:") and "@pg-host:5432/test" in e
               for e in db["Entrypoint"])
    deletes = [p for m, p in api.calls if m == "DELETE"]
    assert len([p for p in deletes if p.startswith("/containers/")]) == len(api.created)
    assert any(p.startswith("/networks/") for p in deletes) and any(p.startswith("/volumes/") for p in deletes)
    assert "test_run_cleanup" not in receipt


def test_run_worker_reports_failure_and_still_cleans_up():
    api, receipt = FakeAPI({"job-unit": 2}), {}
    with pytest.raises(RuntimeError, match="FAILED"):
        test_run.run_worker(api, _snapshot(), "job1", receipt)
    assert receipt["test_run"]["verdict"] == "FAILED"
    assert receipt["test_run"]["jobs"][0]["exit"] == 2
    assert len([p for m, p in api.calls if m == "DELETE" and p.startswith("/containers/")]) == len(api.created)


def test_export_failure_is_an_error_not_a_pass():
    api, receipt = FakeAPI({"export": 128}), {}
    with pytest.raises(RuntimeError, match="could not export"):
        test_run.run_worker(api, _snapshot(), "job1", receipt)
    assert receipt["test_run"]["verdict"] == "ERROR" and receipt["test_run"]["jobs"] == []


def test_seeds_are_general_and_disabled_until_configured(monkeypatch):
    for seed in seeds._TEST_RUN_SEEDS:
        assert seed["slug"].endswith(".test-run")
        spec = test_run.validate_spec(json.loads(seed["command_script"]))
        assert "gate" in spec["suites"]
    monkeypatch.setenv("LLM_BAWT_OPS_TEST_RUN_BAWTHUB_SOURCE", "/srv/sample")
    monkeypatch.setenv("LLM_BAWT_OPS_TEST_RUN_BAWTHUB_TOOLCHAIN_IMAGE", "sample:1")
    assert seeds._test_run_seed("bawthub")["enabled"] is True
    monkeypatch.delenv("LLM_BAWT_OPS_TEST_RUN_BAWTHUB_SOURCE")
    assert seeds._test_run_seed("bawthub")["enabled"] is False
