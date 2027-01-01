"""TASK-4948: the saved list of helper PCs, its settings file and what the ops service sees."""
import json
import os
from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import Session

from llm_bawt.ops import helper_pcs, job_protocol, test_host, test_run
from llm_bawt.ops.models import OpsJob
from tests.ops_tables import create_ops_tables

INFO = {"OperatingSystem": "Docker Desktop", "NCPU": 8, "MemTotal": 16 * 1024 ** 3}


@pytest.fixture
def engine():
    return create_ops_tables(create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool))


@pytest.fixture
def add(engine, tmp_path):
    return lambda name="Studio PC", **fields: helper_pcs.create_helper(engine, {"name": name, **fields}, key_sha256=name, root=tmp_path)


@pytest.fixture
def watch(engine, tmp_path, monkeypatch):
    """A watch whose PCs answer with ``info[slug]``, or not at all."""
    info = {}
    monkeypatch.setattr(test_host, "_get", lambda api, path: info.get(api))
    watcher = helper_pcs.HelperWatch(engine, root=tmp_path, connect=lambda path: path.split("/")[-2])
    watcher.info = info
    return watcher


def _ledger(root, slug, *units):
    folder = root / job_protocol.LOCKS_DIR / f"host-{slug}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / test_run.LEDGER_FILE).write_text(json.dumps({"seq": 1, "units": {
        f"{job}:{i}": {"job": job, "granted": granted} for i, (job, granted) in enumerate(units)}}))


def test_a_new_pc_takes_no_work_until_it_is_turned_on(engine, add, tmp_path):
    row = add(memory_limit_mb=8192)
    assert (row["slug"], row["enabled"], row["suites"], row["answering"]) == ("studio-pc", False, ["focused"], None)
    assert test_host.helpers(tmp_path) == [
        {"slug": "studio-pc", "name": "Studio PC", "enabled": False, "suites": ["focused"], "memory_mb": 8192}]
    row = helper_pcs.update_helper(engine, row["id"], {"enabled": True, "suites": ["full", "focused"],
                                                       "memory_limit_mb": None, "name": "Den PC"}, root=tmp_path)
    assert (row["slug"], row["name"]) == ("studio-pc", "Den PC")  # Its folder keeps its name.
    assert test_host.helpers(tmp_path) == [
        {"slug": "studio-pc", "name": "Den PC", "enabled": True, "suites": ["focused", "full"]}]
    assert helper_pcs.delete_helper(engine, row["id"], root=tmp_path)
    assert not helper_pcs.delete_helper(engine, row["id"], root=tmp_path)
    assert test_host.helpers(tmp_path) == [] and helper_pcs.list_helpers(engine) == []


def test_names_that_make_the_same_folder_name_get_their_own(add):
    assert [add(name)["slug"] for name in ("Studio PC", "studio-pc!", "デスク", "x" * 64)] == [
        "studio-pc", "studio-pc-2", "helper", "x" * 28]
    with pytest.raises(helper_pcs.HelperPcError, match="already has that name"):
        add("Studio  PC")


@pytest.mark.parametrize("fields", [
    {}, {"slug": "x"}, {"name": " "}, {"name": "a\x00b"}, {"enabled": 1}, {"enabled": None}, {"only_when_idle": 1}, {"suites": []},
    {"suites": ["gpu"]}, {"suites": None}, {"memory_limit_mb": 1024}, {"memory_limit_mb": True}])
def test_bad_changes_are_refused(engine, add, tmp_path, fields):
    row = add()
    before = test_host.helpers(tmp_path)
    with pytest.raises(helper_pcs.HelperPcError):
        helper_pcs.update_helper(engine, row["id"], fields, root=tmp_path)
    assert test_host.helpers(tmp_path) == before


def test_one_slow_answer_is_not_news_but_silence_is(engine, add, watch):
    add()
    watch.info["studio-pc"] = INFO
    assert watch.tick() and not watch.tick()
    row = helper_pcs.list_helpers(engine)[0]
    assert (row["answering"], row["cpus"], row["memory_mb"], row["system"]) == (True, 8, 16384, "Docker Desktop")
    watch.info.clear()
    assert [watch.tick() for _ in range(helper_pcs.MISSES + 1)] == [False, False, True, False]
    gone = helper_pcs.list_helpers(engine)[0]
    assert gone["answering"] is False and gone["answering_since"] > row["answering_since"]
    assert gone["memory_mb"] == 16384  # Still what it is when it comes back.


def test_a_pc_that_never_answered_says_so_at_once(engine, add, watch):
    add()
    assert watch.tick()
    assert helper_pcs.list_helpers(engine)[0]["answering"] is False


def test_the_list_names_the_runs_that_hold_room_there(engine, add, watch, tmp_path):
    add()
    with Session(engine) as session:
        session.add(OpsJob(id="job-1", idempotency_key="k", operation_slug="photos.test-run", state="running", caller_turn_id="t1",
                           display_args_json=json.dumps({"commit": "91ac3d7", "suite": "focused", "tests": ["a.py"]}),
                           invocation_snapshot_json=json.dumps({"spec": {"repo": "photos"}}),
                           started_at=datetime(2026, 1, 2, tzinfo=timezone.utc)))
        session.commit()
    _ledger(tmp_path, "studio-pc", ("job-1", True), ("job-1", True), ("waiting", False), ("unknown", True))
    assert watch.tick()
    assert helper_pcs.list_helpers(engine)[0]["running"] == [{
        "job_id": "job-1", "repo": "photos", "suite": "focused", "commit": "91ac3d7", "tests": ["a.py"],
        "task": None, "started_at": "2026-01-02T00:00:00+00:00"}]
    (tmp_path / "job-1").mkdir()  # Over, though nobody has cleared its room yet.
    (tmp_path / "job-1" / "receipt.json").write_text('{"state": "succeeded"}')
    assert watch.tick()
    assert helper_pcs.list_helpers(engine)[0]["running"] == []


def test_a_lost_settings_file_comes_back_and_an_unused_feature_writes_none(add, watch, tmp_path):
    assert not watch.tick() and not os.listdir(tmp_path)
    add()
    path = tmp_path / test_host.HELPERS_DIR / test_host.SETTINGS
    path.write_text("{")
    watch.tick()
    assert test_host.helpers(tmp_path)[0]["slug"] == "studio-pc"


def test_the_routes_turn_a_pc_on_and_refuse_bad_settings(engine, add, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_bawt.service.routes import ops as routes

    monkeypatch.setenv("LLM_BAWT_OPS_RECEIPT_ROOT", str(tmp_path))
    monkeypatch.setattr(routes, "_store", lambda: SimpleNamespace(engine=engine))
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.require_service_token] = lambda: None
    client, row = TestClient(app), add()
    url = f"/v1/ops/helper-pcs/{row['id']}"
    assert client.patch(url, json={"enabled": True}).json()["enabled"] is True
    assert test_host.helpers(tmp_path)[0]["enabled"] is True
    assert client.get("/v1/ops/helper-pcs").json()["helpers"][0]["enabled"] is True
    assert client.patch(url, json={"suites": []}).status_code == 400
    assert client.patch(url, json={"slug": "x"}).status_code == 422
    assert client.delete(url).json() == {"deleted": row["id"]}
    assert client.patch(url, json={"enabled": True}).status_code == client.delete(url).status_code == 404
