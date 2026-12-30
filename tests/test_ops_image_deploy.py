"""TASK-997: digest-bound BawtHub prod image deploy/rollback.

Worker side (ImageDeployer against a fake Docker API), app side (approval-time
release verification, rollback binding, snapshot consistency), catalog seeds
and the GitHub verifier against a fake transport. No network, no Docker.
"""
from __future__ import annotations

import concurrent.futures
import copy
import fcntl
import hashlib
import io
import json
import struct
import threading
import zipfile
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
import pytest

from llm_bawt.ops import OpsDispatchError, OpsService
from llm_bawt.ops.compose_render import RENDER_DOCKER_CONFIG, RENDER_LABEL, RENDER_PATH
from llm_bawt.ops.actions import validate_spec
from llm_bawt.ops.executor import (ConfigCheckError, DispatchResult, DockerExecutor, Executor, ExecutorError,
                                   ReconcileResult, ReleaseImagePulling)
from llm_bawt.ops.image_deploy import (DEPLOY_SCHEMA, DeployFailed, ImageDeployer, StepError,
                                       clone_create_body, parse_deployment)
from llm_bawt.ops.release import (GitHubReleaseVerifier, ReleaseVerificationError, ReleaseVerifier,
                                  binding_matches_args)
from tests.ops_install_rows import SEEDS
from tests.support.stores import ops_store
from llm_bawt.ops.validation import canonical_json
from llm_bawt.ops.worker import run as worker_run

REPO = "ghcr.io/bawthub/frontend"
OLD_ID, NEW_ID = "sha256:" + "a" * 64, "sha256:" + "b" * 64
DIGEST = "sha256:" + "d" * 64
SOURCE, TRIGGER = "1" * 40, "2" * 40
JOB_ID = "f" * 32
NAME = "bawthub-frontend-prod-1"
SEED = {s["slug"]: s for s in SEEDS}
SPEC = json.loads(SEED["bawthub.deploy-prod-image"]["command_script"])
# TASK-1535: the seeded prod target uses the overlap cutover; the classic
# stop-first path stays covered with this variant.
STOP_FIRST_SPEC = {**SPEC, "cutover": "stop_first"}
ARGS = {"workflow_run_id": "123456"}
# TASK-1518: the target's Compose project, as its own labels record it.
PROJECT_DIR = "/srv/compose/bawthub"
COMPOSE_FILES = [f"{PROJECT_DIR}/{name}" for name in SPEC["compose_config"]["compose_files"]]
RENDERER = SPEC["compose_config"]["renderer_image"]
RENDERER_ID = "sha256:" + "9" * 64
CONFIG_HASH = "c0" * 32
TOKEN_TARGET = "/run/bawthub-service-token/token"
IMAGE_VARIABLE = "${" + SPEC["compose_config"]["image_variable"] + "}"


def compose_project(**service):
    """What ``docker compose config --format json frontend-prod`` prints for the
    fixture target: no drift by default. Keys mirror real Compose output, and
    the image is interpolated from the renderer's one injected variable."""
    body = {"command": None, "entrypoint": None, "environment": {"NODE_ENV": "production"},
            "image": IMAGE_VARIABLE, "labels": {}, "networks": {"default": None},
            "pull_policy": "missing", "restart": "unless-stopped",
            "volumes": [{"type": "bind", "source": f"{PROJECT_DIR}/token", "target": TOKEN_TARGET,
                         "read_only": True, "bind": {"create_host_path": True}}]}
    body.update(service)
    return {"name": "bawthub", "services": {"frontend-prod": body},
            "networks": {"default": {"name": "bawthub_default"}}}


def _frame(stream, text):
    payload = text.encode()
    return struct.pack(">BxxxI", stream, len(payload)) + payload


class _Stream:
    def __init__(self, raw):
        self.raw, self.closed = raw, False

    def read(self, limit):
        return self.raw[:limit]

    def close(self):
        self.closed = True


def _labels(source=SOURCE, version="1.4.2", run="123456"):
    return {"com.bawthub.release.schema": "1", "org.opencontainers.image.version": version,
            "org.opencontainers.image.revision": source, "com.bawthub.release.workflow-run-id": run}


def _release(**over):
    rel = {"workflow_run_id": "123456", "workflow_run_url": "https://github.com/x/actions/runs/123456",
           "source_sha": SOURCE, "version": "1.4.2", "tag": "v1.4.2", "digest": DIGEST,
           "image_ref": f"{REPO}@{DIGEST}", "expected_current_image_id": OLD_ID}
    rel.update(over)
    return rel


class FakeDocker:
    """Just enough of the Engine API for ImageDeployer, keyed like dockerd."""

    def __init__(self, *, new_health="healthy", new_labels=None, repo_digests=None,
                 local_new=True, old_restart_fails=False, compose=None, render_status=0, render_stderr=""):
        self.side_effect_started = False
        self._seq = 13  # created container ids: "e"*64, "f"*64, ...
        self.calls: list[tuple[str, str]] = []
        self.create_bodies: list[dict] = []
        self.render_bodies: list[dict] = []
        self.compose = compose_project() if compose is None else compose
        self.render_status, self.render_stderr = render_status, render_stderr
        self.old_restart_fails = old_restart_fails
        self.connect_fails = False
        # Health replies after a network reattach, oldest first: (exit code, body).
        self.reattached_replies: list = []
        self.reattached, self._exec_code = set(), 0
        self.started_networks: dict = {}
        self.images = {OLD_ID: {"Id": OLD_ID, "RepoDigests": [], "_health": "healthy",
                                "_release": None,
                                "Config": {"Labels": {"org.opencontainers.image.title": "old"},
                                           "Env": ["PATH=/usr/bin"], "Cmd": ["node", "server"],
                                           "Healthcheck": {"Test": ["CMD", "curl"]}}},
                       RENDERER_ID: {"Id": RENDERER_ID, "RepoDigests": [RENDERER], "Config": {}}}
        self._new = {"Id": NEW_ID, "RepoDigests": [f"{REPO}@{DIGEST}"] if repo_digests is None else repo_digests,
                     "_health": new_health, "_refs": [f"{REPO}@{DIGEST}"],
                     "_release": {"version": "1.4.2", "sourceSha": SOURCE, "workflowRunId": "123456"},
                     "Config": {"Labels": _labels() if new_labels is None else new_labels,
                                "Env": ["PATH=/usr/bin"], "Cmd": ["node", "server"],
                                "Healthcheck": {"Test": ["CMD", "curl"]}}}
        if local_new:
            self.images[NEW_ID] = self._new
        old_id = "c" * 64
        self.containers = {old_id: {
            "Id": old_id, "Name": f"/{NAME}", "Image": OLD_ID,
            "Config": {"Image": "bawthub-frontend-prod:latest", "Env": ["PATH=/usr/bin", "NODE_ENV=production"],
                       "Cmd": ["node", "server"], "Healthcheck": {"Test": ["CMD", "curl"]},
                       "Labels": {"com.docker.compose.project": "bawthub",
                                  "com.docker.compose.service": "frontend-prod",
                                  "com.docker.compose.project.working_dir": PROJECT_DIR,
                                  "com.docker.compose.project.config_files": ",".join(COMPOSE_FILES),
                                  "org.opencontainers.image.title": "old"}},
            "HostConfig": {"RestartPolicy": {"Name": "unless-stopped"},
                           "Binds": [f"{PROJECT_DIR}/token:{TOKEN_TARGET}:ro"]},
            "NetworkSettings": {"Networks": {"bawthub_default": {"Aliases": [NAME, "frontend-prod", old_id[:12]]}}},
            "State": {"Running": True, "Status": "running", "Health": {"Status": "healthy"}}}}
        self.old_id = old_id
        # TASK-1995: checkouts the project's other running containers were
        # created from; by default one sibling in the target's own checkout.
        self.sibling_dirs = [PROJECT_DIR]
        # TASK-3292: the project's .env pin as the sealed pin writer leaves it.
        self.env_owner, self.env_pin, self.pin_status, self.pin_bodies = "1000:1000", "", 0, []

    def _project_rows(self, query):
        labels = json.loads(query["filters"])["label"]
        project = next(v.partition("=")[2] for v in labels if v.startswith("com.docker.compose.project="))
        return [{"Id": "5" * 62 + f"{i:02x}",
                 "Labels": {"com.docker.compose.project": project,
                            "com.docker.compose.project.working_dir": d}}
                for i, d in enumerate(self.sibling_dirs)]

    # ── helpers ─────────────────────────────────────────────────────────
    def _find_container(self, key):
        for c in self.containers.values():
            if c["Id"] == key or c["Name"] == f"/{key}":
                return c
        raise RuntimeError("Docker HTTP 404: no such container")

    def _find_image(self, ref):
        for img in self.images.values():
            if img["Id"] == ref or ref in img["RepoDigests"] or ref in img.get("_refs", ()):
                return img
        raise RuntimeError("Docker HTTP 404: no such image")

    def by_name(self, name):
        return self._find_container(name)

    def renderers_left(self):
        return [c for c in self.containers.values() if c.get("_render")]

    # ── the sealed Compose renderer (TASK-1518) ─────────────────────────
    def _create_renderer(self, name, body):
        self.render_bodies.append(body)
        cid = hashlib.sha256(name.encode()).hexdigest()
        self.containers[cid] = {"Id": cid, "Name": f"/{name}", "Image": RENDERER_ID, "_render": True,
                                "Config": {"Image": body["Image"], "Entrypoint": body["Entrypoint"],
                                           "Cmd": body["Cmd"], "Env": body["Env"],
                                           "Labels": body["Labels"]},
                                "HostConfig": body["HostConfig"], "State": {"Running": False, "Status": "created"}}
        return {"Id": cid}

    def attach_stream(self, container_id):
        self.calls.append(("POST", f"/containers/{container_id}/attach"))
        container = self.containers[container_id]
        argv = container["Config"]["Cmd"]
        entry = container["Config"]["Entrypoint"]
        if entry == ["stat"]:
            return _Stream(_frame(1, self.env_owner + "\n"))
        if entry == ["sh"]:
            self.pin_bodies.append(container)
            if self.pin_status == 0:
                self.env_pin = argv[-1]
            container["_status"] = self.pin_status
            return _Stream(b"")
        if "--hash" in argv:
            out = f"{argv[-1]} {CONFIG_HASH}\n"
        else:
            # The renderer runs ``env -i PATH=… VAR=ref … docker`` (TASK-1476).
            env = dict(e.partition("=")[::2] for e in container["Config"]["Entrypoint"] if "=" in e)
            image = env.get(IMAGE_VARIABLE.strip("${}"), self.env_pin)
            out = json.dumps(self.compose).replace(IMAGE_VARIABLE, image)
        return _Stream(_frame(1, out) + (_frame(2, self.render_stderr) if self.render_stderr else b""))

    # ── Engine API ──────────────────────────────────────────────────────
    def request(self, method, path, *, body=None, headers=None, raw=False):
        self.calls.append((method, path))
        url = urlsplit(path)
        parts = [unquote(p) for p in url.path.strip("/").split("/")]
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if parts == ["containers", "json"] and method == "GET":
            return self._project_rows(query)
        if parts[0] == "images" and method == "GET":
            return copy.deepcopy(self._find_image(parts[1]))
        if parts[0] == "images" and parts[1] == "create":
            raise AssertionError("the worker must never pull; the app pulls in preflight")
        if parts[0] == "containers" and parts[1] == "create" and RENDER_LABEL in (body.get("Labels") or {}):
            return self._create_renderer(query["name"], body)
        if parts[0] == "containers" and parts[1] == "create":
            self.create_bodies.append(body)
            image = self._find_image(body["Image"])
            self._seq += 1
            new = {"Id": f"{self._seq:x}" * 64, "Name": f"/{query['name']}", "Image": image["Id"],
                   "Config": {"Image": body["Image"], "Labels": body["Labels"]},
                   "HostConfig": body["HostConfig"], "NetworkSettings": {"Networks": {
                       net: {"Aliases": list(ep.get("Aliases") or [])}
                       for net, ep in body["NetworkingConfig"]["EndpointsConfig"].items()}},
                   "State": {"Running": False, "Status": "created"}}
            self.containers[new["Id"]] = new
            return {"Id": new["Id"]}
        if parts[0] == "networks" and method == "POST":
            container = self._find_container(body["Container"])
            nets = container.setdefault("NetworkSettings", {}).setdefault("Networks", {})
            if parts[2] == "disconnect":
                nets.pop(parts[1])
            else:
                if self.connect_fails:
                    raise RuntimeError("Docker HTTP 500: connect failed")
                nets[parts[1]] = {"Aliases": list(body["EndpointConfig"]["Aliases"])}
                self.reattached.add(container["Id"])
            return None
        if parts[0] == "exec":
            if parts[2] == "start":
                reply = {"status": "healthy", "release": self._exec_target["_release"]}
                self._exec_code = 0
                if self._exec_container in self.reattached and self.reattached_replies:
                    self._exec_code, reply = self.reattached_replies.pop(0)
                payload = json.dumps(reply).encode()
                return struct.pack(">BxxxI", 1, len(payload)) + payload
            return {"ExitCode": self._exec_code}
        container = self._find_container(parts[1])
        action = parts[2] if len(parts) > 2 else ""
        if action == "json":
            return copy.deepcopy(container)
        if action == "exec":
            self._exec_target, self._exec_container = self.images[container["Image"]], container["Id"]
            return {"Id": "exec1"}
        if method == "DELETE":
            self.containers.pop(container["Id"], None)
            return None
        if container.get("_render"):
            if action == "start":
                container["State"] = {"Running": False, "Status": "exited"}
                return None
            if action == "wait":
                return {"StatusCode": container.get("_status", self.render_status)}
            raise AssertionError(f"unexpected renderer call {method} {path}")
        if action == "stop":
            container["State"] = {"Running": False, "Status": "exited"}
        elif action == "start":
            if container["Id"] == self.old_id and self.old_restart_fails and any(
                    p.endswith(f"{self.old_id}/stop?t=20") for _m, p in self.calls):
                raise RuntimeError("Docker HTTP 500: cannot start")
            health = self.images[container["Image"]]["_health"]
            # Readiness needs the database: a container on no network never goes healthy.
            nets = (container.get("NetworkSettings") or {}).get("Networks")
            if nets is not None and not nets:
                health = "unhealthy"
            self.started_networks[container["Id"]] = copy.deepcopy(nets)
            container["State"] = {"Running": True, "Status": "running", "Health": {"Status": health}}
        elif action == "rename":
            if any(c["Name"] == f"/{query['name']}" and c is not container for c in self.containers.values()):
                raise RuntimeError("Docker HTTP 409: name in use")
            container["Name"] = f"/{query['name']}"
        return None


def _deployer(api, tmp_path, *, snapshot=None):
    snapshot = snapshot or {"spec": SPEC, "release": _release()}
    return ImageDeployer(api, snapshot, JOB_ID, lock_root=tmp_path / "locks",
                         sleep=lambda _s: None, clock=iter(range(0, 10_000, 5)).__next__)


# ── worker: deploy ─────────────────────────────────────────────────────────

def test_deploy_success_swaps_by_digest_and_records_last_known_good(tmp_path):
    api = FakeDocker()
    record = json.loads(_deployer(api, tmp_path).run())
    live = api.by_name(NAME)
    assert live["Image"] == NEW_ID and live["Config"]["Image"] == f"{REPO}@{DIGEST}"
    assert api.old_id not in api.containers  # previous container cleaned up
    assert record["schema"] == DEPLOY_SCHEMA and record["phase"] == "done"
    assert record["previous"]["image_id"] == OLD_ID and record["deployed"]["image_id"] == NEW_ID
    assert record["health"]["release"]["sourceSha"] == SOURCE
    body = api.create_bodies[0]
    assert api.old_id[:12] not in body["NetworkingConfig"]["EndpointsConfig"]["bawthub_default"]["Aliases"]
    assert body["Labels"]["com.docker.compose.image"] == NEW_ID
    assert body["Labels"]["llm-bawt.ops.deployed-by"] == JOB_ID
    assert "org.opencontainers.image.title" not in body["Labels"]  # old image label not carried
    assert body["Env"] == ["NODE_ENV=production"]  # compose env kept, image env dropped
    # TASK-1518: Compose's own hash at the new ref, so a later `compose up` keeps it.
    assert body["Labels"]["com.docker.compose.config-hash"] == CONFIG_HASH
    assert parse_deployment(json.dumps(record)) == record
    assert not api.renderers_left()


# ── worker: deploy refuses on configuration drift (TASK-1518) ──────────────

def test_deploy_renders_the_target_compose_service_sealed_at_the_new_ref(tmp_path):
    api = FakeDocker()
    _deployer(api, tmp_path).run()
    # The JSON config, then Compose's config hash; then (TASK-3292) the .env
    # pin owner, the pin write and the pin's own render with nothing injected.
    assert len(api.render_bodies) == 5
    body = api.render_bodies[0]
    assert body["Image"] == RENDERER and body["Entrypoint"] == [
        "env", "-i", f"PATH={RENDER_PATH}", f"DOCKER_CONFIG={RENDER_DOCKER_CONFIG}",
        "LLM_BAWT_COMPOSE_GUARD=1", f"BAWTHUB_FRONTEND_IMAGE={REPO}@{DIGEST}", "docker"]
    assert body["Cmd"] == ["compose", "-p", "bawthub", "-f", COMPOSE_FILES[0], "-f", COMPOSE_FILES[1],
                           "config", "--format", "json", "frontend-prod"]
    assert api.render_bodies[1]["Cmd"][-3:] == ["config", "--hash", "frontend-prod"]
    assert body["Env"] == [] and body["NetworkDisabled"] is True  # the image's env never reaches Compose
    host = body["HostConfig"]
    assert host["Binds"] == [f"{PROJECT_DIR}:{PROJECT_DIR}:ro"] and host["NetworkMode"] == "none"
    assert host["ReadonlyRootfs"] and host["CapDrop"] == ["ALL"] and host["Privileged"] is False
    assert host["LogConfig"]["Type"] == "none"
    assert host["Tmpfs"] == {RENDER_DOCKER_CONFIG: "rw,noexec,nosuid,nodev,size=1048576"}
    assert not api.renderers_left()


@pytest.mark.parametrize("compose, names", [
    (compose_project(environment={"NODE_ENV": "production", "BAWTHUB_AUTH_SESSIONS": "on"}),
     ["env:+BAWTHUB_AUTH_SESSIONS"]),
    (compose_project(environment={"NODE_ENV": "development"}), ["env:~NODE_ENV"]),
    (compose_project(volumes=[]), [f"mount:-{TOKEN_TARGET}"]),
    (compose_project(networks={"default": None, "llm-bawt": None}), ["network:+bawthub_llm-bawt"]),
    (compose_project(restart="always"), ["restart:~"]),
    (compose_project(labels={"traefik.enable": "true"}), ["label:+traefik.enable"]),
])
def test_deploy_refuses_config_drift_with_names_only_before_touching_production(tmp_path, compose, names):
    api = FakeDocker(compose=compose)
    with pytest.raises(DeployFailed, match="config_drift") as caught:
        _deployer(api, tmp_path).run()
    assert caught.value.outcome_known and not api.side_effect_started and not api.create_bodies
    assert caught.value.detail["config_drift"] == names
    assert "development" not in str(caught.value) and "=on" not in str(caught.value)
    assert api.by_name(NAME)["Id"] == api.old_id and not api.renderers_left()


@pytest.mark.parametrize("api_kwargs, message", [
    ({"render_stderr": 'time="2026-10-26T00:00:00Z" level=warning msg="The \\"XAI_API_KEY\\" variable '
                       'is not set. Defaulting to a blank string."\n'}, "unset_compose_variable: XAI_API_KEY"),
    ({"render_stderr": "something else entirely\n"}, "renderer_warning"),
    ({"render_status": 1}, "renderer_failed"),
    ({"compose": compose_project(privileged=True)}, "unsupported_compose_key: privileged"),
    ({"compose": compose_project(image="ghcr.io/bawthub/frontend:latest")}, "compose_image_mismatch"),
    ({"compose": compose_project(pull_policy="always")}, "unsupported_pull_policy"),
])
def test_deploy_refuses_when_the_compose_service_cannot_be_checked(tmp_path, api_kwargs, message):
    api = FakeDocker(**api_kwargs)
    with pytest.raises(DeployFailed, match=message) as caught:
        _deployer(api, tmp_path).run()
    assert caught.value.outcome_known and not api.side_effect_started and not api.create_bodies
    assert not api.renderers_left()


def test_deploy_refuses_a_target_created_from_other_compose_files(tmp_path):
    api = FakeDocker()
    api.by_name(NAME)["Config"]["Labels"]["com.docker.compose.project.config_files"] = COMPOSE_FILES[0]
    with pytest.raises(DeployFailed, match="compose_source_invalid") as caught:
        _deployer(api, tmp_path).run()
    assert caught.value.outcome_known and not api.render_bodies and not api.create_bodies


def test_deploy_without_compose_config_fails_closed(tmp_path):
    api = FakeDocker()
    spec = {k: v for k, v in SPEC.items() if k != "compose_config"}
    with pytest.raises(DeployFailed, match="no compose_config") as caught:
        _deployer(api, tmp_path, snapshot={"spec": spec, "release": _release()}).run()
    assert caught.value.outcome_known and not api.render_bodies and not api.create_bodies


def test_deploy_health_failure_restores_previous_container(tmp_path):
    api = FakeDocker(new_health="unhealthy")
    with pytest.raises(DeployFailed) as caught:
        _deployer(api, tmp_path).run()
    assert caught.value.outcome_known is True
    assert caught.value.detail["restored"] is True and caught.value.detail["failed_phase"] == "health"
    live = api.by_name(NAME)
    assert live["Id"] == api.old_id and live["State"]["Running"]
    assert "e" * 64 not in api.containers


def test_deploy_restore_failure_is_uncertain(tmp_path):
    api = FakeDocker(new_health="unhealthy", old_restart_fails=True)
    with pytest.raises(DeployFailed) as caught:
        _deployer(api, tmp_path, snapshot={"spec": STOP_FIRST_SPEC, "release": _release()}).run()
    assert caught.value.outcome_known is False
    assert "RESTORE FAILED" in str(caught.value)


@pytest.mark.parametrize("api_kwargs, snapshot_release, message", [
    ({}, {"expected_current_image_id": "sha256:" + "9" * 64}, "changed since approval"),
    ({"new_labels": _labels(source="3" * 40)}, {}, "labels do not match"),
    ({"repo_digests": [f"ghcr.io/evil/frontend@{DIGEST}"]}, {}, "RepoDigest"),
])
def test_deploy_refuses_before_touching_production(tmp_path, api_kwargs, snapshot_release, message):
    api = FakeDocker(**api_kwargs)
    snapshot = {"spec": SPEC, "release": _release(**snapshot_release)}
    with pytest.raises(DeployFailed, match=message) as caught:
        _deployer(api, tmp_path, snapshot=snapshot).run()
    assert caught.value.outcome_known and not api.side_effect_started
    assert not api.create_bodies and api.by_name(NAME)["Id"] == api.old_id


def test_deploy_refuses_when_approved_image_absent_and_never_pulls(tmp_path):
    api = FakeDocker(local_new=False)
    with pytest.raises(DeployFailed, match="not on the daemon") as caught:
        _deployer(api, tmp_path).run()
    assert caught.value.outcome_known and not api.side_effect_started and not api.create_bodies
    assert not any("/images/create" in path for _m, path in api.calls)


def test_target_lock_excludes_concurrent_image_actions(tmp_path):
    api = FakeDocker()
    (tmp_path / "locks").mkdir()
    with (tmp_path / "locks" / f"{NAME}.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(DeployFailed, match="holds this target") as caught:
            _deployer(api, tmp_path).run()
    assert caught.value.outcome_known and not api.calls


def test_rollback_restores_recorded_image_without_pulling(tmp_path):
    api = FakeDocker(local_new=True)
    _deployer(api, tmp_path).run()
    # A rollback must stay possible under drift: it never renders or compares.
    api.compose, renders = compose_project(environment={"NODE_ENV": "x"}), len(api.render_bodies)
    snapshot = {"spec": {**SPEC, "action": "rollback_image"},
                "rollback": {"deploy_job_id": JOB_ID, "from_image_id": NEW_ID, "from_image_ref": f"{REPO}@{DIGEST}",
                             "to_image_id": OLD_ID, "to_image_ref": "bawthub-frontend-prod:latest",
                             "to_release": None}}
    record = json.loads(ImageDeployer(api, snapshot, "0" * 32, lock_root=tmp_path / "locks",
                                      sleep=lambda _s: None).run())
    assert record["action"] == "rollback" and record["rollback_of"] == JOB_ID
    assert api.by_name(NAME)["Image"] == OLD_ID
    # No drift render or hash; only the .env pin (TASK-3292): owner, write, resolve.
    extra = api.render_bodies[renders:]
    assert [b["Entrypoint"][0] for b in extra] == ["stat", "sh", "env"]
    assert not any("--hash" in b["Cmd"] for b in extra)
    assert api.env_pin == OLD_ID and record["pin"]["image_ref"] == OLD_ID


def test_clone_keeps_compose_overrides_that_differ_from_image():
    api = FakeDocker()
    old = api.by_name(NAME)
    old["Config"]["Cmd"] = ["node", "custom"]
    body = clone_create_body(old, api.images[OLD_ID], api._new, f"{REPO}@{DIGEST}", JOB_ID)
    assert body["Cmd"] == ["node", "custom"] and "Healthcheck" not in body


def test_clone_with_inherited_entrypoint_passes_the_new_image_cmd():
    # Docker ignores the image Cmd when create sets an Entrypoint, so a kept
    # entrypoint wrapper must carry the NEW image's Cmd or it runs nothing.
    api = FakeDocker()
    old = api.by_name(NAME)
    old["Config"]["Entrypoint"] = ["/bin/sh", "-c", 'exec /app/entry.sh "$@"', "--"]
    old["Config"]["Cmd"] = ["node", "old"]
    api.images[OLD_ID]["Config"]["Cmd"] = ["node", "old"]
    api._new["Config"]["Cmd"] = ["node", "server/index.ts"]
    body = clone_create_body(old, api.images[OLD_ID], api._new, f"{REPO}@{DIGEST}", JOB_ID)
    assert body["Entrypoint"] == old["Config"]["Entrypoint"]
    assert body["Cmd"] == ["node", "server/index.ts"]


def test_clone_keeps_compose_identity_even_when_old_image_was_compose_built():
    # `make rebuild-prod` images carry compose project/service labels too; they
    # must survive or every later deploy refuses the target's identity.
    api = FakeDocker()
    old = api.by_name(NAME)
    compose = {k: v for k, v in old["Config"]["Labels"].items() if k.startswith("com.docker.compose.")}
    api.images[OLD_ID]["Config"]["Labels"].update(compose)
    body = clone_create_body(old, api.images[OLD_ID], api._new, f"{REPO}@{DIGEST}", JOB_ID)
    assert body["Labels"]["com.docker.compose.project"] == SPEC["compose_project"]
    assert body["Labels"]["com.docker.compose.service"] == SPEC["compose_service"]


# ── worker.run receipt semantics ───────────────────────────────────────────

def _worker_request(tmp_path, snapshot):
    job_dir = tmp_path / "jobs" / JOB_ID
    job_dir.mkdir(parents=True)
    raw = json.dumps({"job_id": JOB_ID, "snapshot": snapshot}).encode()
    (job_dir / "request.json").write_bytes(raw)
    return job_dir / "request.json", hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("api_kwargs, state", [
    ({"local_new": False}, "failed"),  # approved image absent: known, nothing touched
    ({"local_new": True, "new_health": "unhealthy"}, "failed"),  # restored
    ({"local_new": True, "new_health": "unhealthy", "old_restart_fails": True}, "lost"),
])
def test_worker_maps_deploy_outcomes_to_receipts(tmp_path, api_kwargs, state):
    execution = {"start_delay_seconds": 0, "timeout_seconds": 60, "max_output_bytes": 65536}
    request, digest = _worker_request(tmp_path, {"spec": STOP_FIRST_SPEC, "release": _release(),
                                                 "resolved_args": ARGS, "execution": execution})
    api = FakeDocker(**api_kwargs)
    assert worker_run(request, digest, api_factory=lambda _t: api, sleep=lambda _s: None) == 1
    receipt = json.loads((request.parent / "receipt.json").read_text())
    assert receipt["state"] == state
    assert receipt["side_effect_unknown"] is (state == "lost")
    assert parse_deployment(receipt["output_tail"])["schema"] == DEPLOY_SCHEMA
    assert (tmp_path / "jobs" / ".target-locks").is_dir()


# ── overlap cutover (TASK-1535) ────────────────────────────────────────────

def _index(api, method, suffix):
    return next(i for i, (m, p) in enumerate(api.calls) if m == method and p.endswith(suffix))


def test_overlap_starts_new_unrouted_and_hands_over_aliases_before_stopping_old(tmp_path):
    api = FakeDocker()
    record = json.loads(_deployer(api, tmp_path).run())
    assert record["cutover"] == "overlap" and record["phase"] == "done"
    created = api.create_bodies[0]["NetworkingConfig"]["EndpointsConfig"]["bawthub_default"]
    assert created["Aliases"] == []  # nothing resolves to it while it starts
    new_id = record["deployed"]["container_id"]
    started, healthy_probe = _index(api, "POST", f"{new_id}/start"), _index(api, "POST", f"{new_id}/exec")
    connect = _index(api, "POST", "bawthub_default/connect")
    stop_old = _index(api, "POST", f"{api.old_id}/stop?t=20")
    assert started < healthy_probe < connect < stop_old
    live = api.by_name(NAME)
    assert live["Id"] == new_id and live["State"]["Running"]
    assert live["NetworkSettings"]["Networks"]["bawthub_default"]["Aliases"] == [NAME, "frontend-prod"]
    assert api.old_id not in api.containers


def test_overlap_health_failure_never_touches_the_old_container(tmp_path):
    api = FakeDocker(new_health="unhealthy")
    with pytest.raises(DeployFailed) as caught:
        _deployer(api, tmp_path).run()
    assert caught.value.outcome_known is True and caught.value.detail["failed_phase"] == "health"
    assert "kept serving" in str(caught.value)
    assert not [c for c in api.calls if api.old_id in c[1] and not c[1].endswith("/json")]
    assert not any("/networks/" in p for _m, p in api.calls)
    assert caught.value.detail["discarded"]["health"] == "unhealthy"
    assert [c["Id"] for c in api.containers.values() if not c.get("_render")] == [api.old_id]


def test_overlap_failed_handoff_restores_old_then_removes_new(tmp_path):
    api = FakeDocker()
    api.connect_fails = True
    with pytest.raises(DeployFailed) as caught:
        _deployer(api, tmp_path).run()
    assert caught.value.outcome_known is True and caught.value.detail["restored"] is True
    assert caught.value.detail["failed_phase"] == "handoff"
    live = api.by_name(NAME)
    assert live["Id"] == api.old_id and live["State"]["Running"]
    assert not any(p.endswith(f"{api.old_id}/stop?t=20") for _m, p in api.calls)
    assert [c["Id"] for c in api.containers.values() if not c.get("_render")] == [api.old_id]


# ── two networks (TASK-4888) ───────────────────────────────────────────────

def _two_network_docker():
    """The target on a second network that sorts first, so only NetworkMode can
    say which one the create call should name."""
    compose = compose_project(networks={"default": None, "atools": None})
    compose["networks"]["atools"] = {"name": "atools"}
    api = FakeDocker(compose=compose)
    old = api.containers[api.old_id]
    old["HostConfig"]["NetworkMode"] = "bawthub_default"
    old["NetworkSettings"]["Networks"] = {"atools": {"Aliases": [NAME, "frontend-prod"]},
                                          **old["NetworkSettings"]["Networks"]}
    return api


@pytest.mark.parametrize("spec", [SPEC, STOP_FIRST_SPEC], ids=["overlap", "stop_first"])
def test_a_second_network_is_attached_after_create_and_before_start(tmp_path, spec):
    """Docker before 25 refuses a create that names more than one network."""
    api = _two_network_docker()
    record = json.loads(_deployer(api, tmp_path, snapshot={"spec": spec, "release": _release()}).run())
    assert list(api.create_bodies[0]["NetworkingConfig"]["EndpointsConfig"]) == ["bawthub_default"]
    new_id = record["deployed"]["container_id"]
    assert _index(api, "POST", "atools/connect") < _index(api, "POST", f"{new_id}/start")
    live = api.by_name(NAME)
    assert live["Id"] == new_id
    assert {net: ep["Aliases"] for net, ep in live["NetworkSettings"]["Networks"].items()} == {
        "bawthub_default": [NAME, "frontend-prod"], "atools": [NAME, "frontend-prod"]}


@pytest.mark.parametrize("spec", [SPEC, STOP_FIRST_SPEC], ids=["overlap", "stop_first"])
def test_a_second_network_that_will_not_attach_changes_nothing(tmp_path, spec):
    api = _two_network_docker()
    api.connect_fails = True
    with pytest.raises(DeployFailed) as caught:
        _deployer(api, tmp_path, snapshot={"spec": spec, "release": _release()}).run()
    assert caught.value.outcome_known is True and "nothing changed" in str(caught.value)
    assert api.by_name(NAME)["Id"] == api.old_id and api.by_name(NAME)["State"]["Running"]
    assert [c["Id"] for c in api.containers.values() if not c.get("_render")] == [api.old_id]


DB_DOWN = (22, {"status": "degraded", "db": {"status": "error", "latencyMs": None,
                                             "message": "hunter", "pin": 4931},
                "release": {"version": "1.4.2", "sourceSha": SOURCE, "workflowRunId": "123456"}})


def test_overlap_retries_a_failed_health_reply_after_the_handoff(tmp_path):
    api = FakeDocker()
    api.reattached_replies = [DB_DOWN, DB_DOWN]
    record = json.loads(_deployer(api, tmp_path).run())
    assert record["phase"] == "done" and record["health_retries"] == 2
    assert "failed_health" not in record  # recovered: not evidence for anything later
    assert api.by_name(NAME)["Id"] == record["deployed"]["container_id"]


def test_overlap_health_that_never_recovers_restores_old_and_keeps_why(tmp_path):
    api = FakeDocker()
    api.reattached_replies = [DB_DOWN] * 100
    with pytest.raises(DeployFailed, match="exited 22") as caught:
        _deployer(api, tmp_path).run()
    detail = caught.value.detail
    assert caught.value.outcome_known is True and detail["failed_phase"] == "verify-handoff"
    assert 1 <= detail["health_retries"] < 10  # bounded
    assert detail["discarded"]["failed_health"] == {"exit_code": 22, "reply": {
        "status": "degraded", "db_status": "error"}}
    assert detail["discarded"]["status"] == "running" and detail["discarded"]["health"] == "healthy"
    assert "hunter" not in caught.value.output and "4931" not in caught.value.output
    assert api.by_name(NAME)["Id"] == api.old_id
    assert not any(p.endswith(f"{api.old_id}/stop?t=20") for _m, p in api.calls)


@pytest.mark.parametrize("code, status", [(0, "healthy"), (22, "degraded")])
def test_overlap_wrong_release_after_the_handoff_fails_at_once(tmp_path, code, status):
    api = FakeDocker()
    wrong = {"version": "hunter", "sourceSha": SOURCE, "workflowRunId": "123456"}
    api.reattached_replies = [(code, {"status": status, "release": wrong})]
    with pytest.raises(DeployFailed, match="running release") as caught:
        _deployer(api, tmp_path).run()
    assert "differs: version)" in str(caught.value) and "hunter" not in caught.value.output
    assert "health_retries" not in caught.value.detail and api.by_name(NAME)["Id"] == api.old_id


def test_overlap_unknown_health_status_is_never_quoted(tmp_path):
    api = FakeDocker()
    api.reattached_replies = [(0, {"status": "hunter", "db": {"status": 4931}})] * 100
    with pytest.raises(DeployFailed) as caught:
        _deployer(api, tmp_path).run()
    assert "health status unrecognized" in str(caught.value)
    assert caught.value.detail["discarded"]["failed_health"]["reply"] == {
        "status": "unrecognized", "db_status": "unrecognized"}
    assert "hunter" not in caught.value.output and "4931" not in caught.value.output


@pytest.mark.parametrize("failures, back", [(2, True), (100, False)])
def test_overlap_revert_asks_the_reattached_old_container_before_stopping_new(tmp_path, failures, back):
    api = FakeDocker()
    deployer = _deployer(api, tmp_path)
    swap = deployer._swap(api.by_name(NAME), api._find_image(OLD_ID), api._find_image(NEW_ID),
                          f"{REPO}@{DIGEST}", None)
    api.reattached_replies = [DB_DOWN] * failures
    if back:
        deployer._revert(swap)
        assert swap.new_id not in api.containers and deployer.detail["health_retries"] == 2
    else:
        with pytest.raises(StepError, match="exited 22"):
            deployer._revert(swap)
        assert api.containers[swap.new_id]["State"]["Running"]


def test_overlap_revert_of_a_committed_swap_starts_old_before_stopping_new(tmp_path):
    api = FakeDocker()
    deployer = _deployer(api, tmp_path)
    deployer.detail["phase"] = "test"
    old = api.by_name(NAME)
    old_image = api._find_image(OLD_ID)
    swap = deployer._swap(old, old_image, api._find_image(NEW_ID), f"{REPO}@{DIGEST}", None)
    api.calls.clear()
    deployer._revert(swap)
    # It warms up on its networks (outbound DB access) with no aliases.
    assert api.started_networks[api.old_id] == {"bawthub_default": {"Aliases": []}}
    disconnect = _index(api, "POST", "bawthub_default/disconnect")
    start_old = _index(api, "POST", f"{api.old_id}/start")
    reconnect = max(i for i, (m, p) in enumerate(api.calls) if m == "POST" and p.endswith("bawthub_default/connect"))
    assert disconnect < start_old < reconnect < _index(api, "POST", f"{swap.new_id}/stop?t=5")
    aliases = api.by_name(NAME)["NetworkSettings"]["Networks"]["bawthub_default"]["Aliases"]
    assert aliases == [NAME, "frontend-prod"]
    assert api.by_name(NAME)["Id"] == api.old_id and swap.new_id not in api.containers


@pytest.mark.parametrize("host, endpoint, blocker", [
    ({"PortBindings": {"3000/tcp": [{"HostPort": "3000"}]}}, {}, "publishes host ports"),
    ({"NetworkMode": "host"}, {}, "network mode host"),
    ({}, {"IPAMConfig": {"IPv4Address": "172.19.0.9"}}, "fixed network address"),
])
def test_overlap_refuses_targets_two_instances_cannot_share(tmp_path, host, endpoint, blocker):
    api = FakeDocker()
    old = api.containers[api.old_id]
    old["HostConfig"].update(host)
    old["NetworkSettings"]["Networks"]["bawthub_default"].update(endpoint)
    with pytest.raises(DeployFailed) as caught:
        _deployer(api, tmp_path).run()
    assert caught.value.outcome_known is True and blocker in str(caught.value)
    assert not api.create_bodies


def test_image_spec_rejects_an_unknown_cutover():
    with pytest.raises(ValueError, match="cutover"):
        validate_spec(json.dumps({**SPEC, "cutover": "rolling"}))
    assert validate_spec(json.dumps(STOP_FIRST_SPEC))["cutover"] == "stop_first"


# ── catalog seeds and spec validation ──────────────────────────────────────

def test_image_seeds_ship_disabled_with_fixed_targets():
    for slug in ("bawthub.deploy-prod-image", "bawthub.rollback-prod-image"):
        seed = SEED[slug]
        spec = validate_spec(seed["command_script"])
        assert seed["enabled"] is False and seed["max_concurrent"] == 1 and seed["max_output_bytes"] >= 65536
        assert spec["image_repository"] == REPO and spec["container_name"] == NAME
        assert json.loads(seed["args_schema_json"])["additionalProperties"] is False


def test_deploy_seed_requires_compose_config_and_rollback_does_not():
    assert SPEC["compose_config"] == json.loads(
        SEED["bawthub.rollback-prod-image"]["command_script"])["compose_config"]
    bare = {k: v for k, v in SPEC.items() if k != "compose_config"}
    with pytest.raises(ValueError, match="requires compose_config"):
        validate_spec(json.dumps(bare))
    assert validate_spec(json.dumps({**bare, "action": "rollback_image"}))["action"] == "rollback_image"


@pytest.mark.parametrize("mutate", [
    lambda s: s.pop("image_repository"),
    lambda s: s.update(image_repository="docker.io/evil/frontend"),
    lambda s: s.update(container_name_from_arg="container"),
    lambda s: s.update(health_timeout_seconds=5),
    lambda s: s["compose_config"].update(renderer_image="docker:27-cli"),
    lambda s: s["compose_config"].update(compose_files=["../etc/compose.yml"]),
    lambda s: s["compose_config"].update(extra="x"),
])
def test_image_spec_rejects_selector_or_registry_drift(mutate):
    spec = copy.deepcopy(SPEC)
    mutate(spec)
    with pytest.raises(ValueError):
        validate_spec(json.dumps(spec))


class _NotFound(Exception):
    status_code = 404


class _FakeImages:
    def __init__(self, present=False, pull_error=None):
        self.present, self.pull_error, self.pulls = present, pull_error, []

    def get(self, ref):
        if not self.present:
            raise _NotFound(ref)

    def pull(self, ref, auth_config=None):
        self.pulls.append((ref, auth_config))
        if self.pull_error:
            raise self.pull_error
        self.present = True


def _pull_executor(images, auth=lambda: {"username": "puller", "password": "s3cret"}):
    client = type("Client", (), {"images": images})()
    return DockerExecutor(client_factory=lambda: client, worker_image="sha256:" + "0" * 64,
                          receipt_volume="receipts", receipt_root="/receipts", pull_auth=auth)


def test_execution_settings_carry_no_credential_plumbing():
    executor = _pull_executor(_FakeImages())
    assert executor.execution_settings(SPEC) == executor.execution_settings() == {
        "worker_image": "sha256:" + "0" * 64, "receipt_volume": "receipts", "receipt_root": "/receipts"}


def _await_pull(executor, ref=f"{REPO}@{DIGEST}"):
    """The first preflight starts the download; the one after it has the outcome."""
    with pytest.raises(ReleaseImagePulling):
        executor.ensure_release_image(ref)
    concurrent.futures.wait([executor._pulls[ref]], timeout=10)
    executor.ensure_release_image(ref)


def test_a_slow_release_download_never_blocks_the_job_loop():
    images, release = _FakeImages(), threading.Event()
    pull = images.pull
    images.pull = lambda *args, **kwargs: (release.wait(10), pull(*args, **kwargs))
    executor = _pull_executor(images)
    for _ in range(3):  # Every pass returns at once and starts no second download.
        with pytest.raises(ReleaseImagePulling, match="downloading"):
            executor.ensure_release_image(f"{REPO}@{DIGEST}")
    release.set()
    concurrent.futures.wait([executor._pulls[f"{REPO}@{DIGEST}"]], timeout=10)
    executor.ensure_release_image(f"{REPO}@{DIGEST}")
    assert len(images.pulls) == 1


def test_preflight_pulls_absent_release_image_with_db_credential():
    images = _FakeImages()
    executor = _pull_executor(images)
    _await_pull(executor)
    assert images.pulls == [(f"{REPO}@{DIGEST}", {"username": "puller", "password": "s3cret"})]
    executor.ensure_release_image(f"{REPO}@{DIGEST}")  # idempotent: already local
    assert len(images.pulls) == 1


def test_preflight_pull_failures_are_prerequisite_errors_without_secrets():
    with pytest.raises(ExecutorError, match="connect the ghcr-pull"):
        _pull_executor(_FakeImages(), auth=lambda: None).ensure_release_image(f"{REPO}@{DIGEST}")
    with pytest.raises(ExecutorError, match="pull failed") as caught:
        _await_pull(_pull_executor(_FakeImages(pull_error=RuntimeError("denied"))))
    assert "s3cret" not in str(caught.value)


def test_preflight_only_pulls_for_deploy(monkeypatch):
    images = _FakeImages()
    executor = _pull_executor(images)
    monkeypatch.setattr(executor, "_check_settings", lambda _s: None)
    # The deploy's config-check prerequisites have their own tests (test_ops_config_reconcile).
    monkeypatch.setattr(executor, "ensure_renderer_image", lambda _s: None)
    monkeypatch.setattr(executor, "self_target", lambda _s: None)  # Not under test (TASK-1169 S4c).
    executor.client.ping = lambda: True
    executor.preflight({"spec": {**SPEC, "action": "rollback_image"}, "execution": {}})
    executor.preflight({"spec": {"action": "restart"}, "execution": {}})
    assert images.pulls == []
    with pytest.raises(ReleaseImagePulling):
        executor.preflight({"spec": SPEC, "execution": {}, "release": _release()})
    concurrent.futures.wait(executor._pulls.values(), timeout=10)
    assert [ref for ref, _a in images.pulls] == [f"{REPO}@{DIGEST}"]


# ── app side: approval-time binding ───────────────────────────────────────

class FakeExecutor(Executor):
    def __init__(self):
        self.current_image = OLD_ID
        self.config_checks: list[tuple[str, str | None]] = []
        self.config_error: ConfigCheckError | None = None

    def kind(self):
        return "docker"

    def target_compose_identity(self, spec, args):
        return ("test", "fake")  # not a GPU voice service (TASK-1171)

    def available(self):
        return True

    def inspect_target_image(self, spec):
        return self.current_image

    def config_check(self, spec, image_ref=None):
        self.config_checks.append((spec["action"], image_ref))
        if self.config_error:
            raise self.config_error

    def dispatch(self, **kwargs):
        return DispatchResult(host_unit_name="w", status_file_path="s", log_file_path="l")

    def reconcile(self, **kwargs):
        return ReconcileResult(state="accepted")


class FakeVerifier(ReleaseVerifier):
    def __init__(self, error=None):
        self.error = error

    def verify(self, spec, args):
        if self.error:
            raise ReleaseVerificationError(self.error)
        return {**args, "source_sha": SOURCE, "version": "1.4.2", "tag": "v1.4.2", "digest": DIGEST,
                "image_repository": REPO, "workflow_run_attempt": "1", "trigger_sha": TRIGGER,
                "image_ref": f"{REPO}@{DIGEST}", "workflow_run_url": "u"}


def _service(verifier=None, *, enable=True):
    store = ops_store()
    for slug in ("bawthub.deploy-prod-image", "bawthub.rollback-prod-image"):
        store.create_operation({**SEED[slug], "enabled": enable})
    executor = FakeExecutor()
    return OpsService(store, executor=executor, release_verifier=verifier or FakeVerifier()), store, executor


def _rehash(snapshot):
    body = {k: v for k, v in snapshot.items() if k != "snapshot_hash"}
    snapshot["snapshot_hash"] = hashlib.sha256(canonical_json(body).encode()).hexdigest()
    return snapshot


def test_disabled_seed_cannot_be_prepared():
    service, _store, _ex = _service(enable=False)
    with pytest.raises(OpsDispatchError) as caught:
        service.prepare_invocation("bawthub.deploy-prod-image", ARGS)
    assert caught.value.code == "operation_disabled"


def test_deploy_snapshot_binds_verified_release_and_current_image():
    service, _store, _ex = _service()
    snapshot = service.prepare_invocation("bawthub.deploy-prod-image", ARGS)
    assert snapshot["release"]["digest"] == DIGEST
    assert snapshot["release"]["expected_current_image_id"] == OLD_ID
    assert binding_matches_args(snapshot)


def test_deploy_approval_checks_config_at_the_release_ref_and_refuses_drift():
    service, _store, executor = _service()
    service.prepare_invocation("bawthub.deploy-prod-image", ARGS)
    assert executor.config_checks == [("deploy_image", f"{REPO}@{DIGEST}")]
    executor.config_error = ConfigCheckError("config_drift", "config_drift: (env:+BAWTHUB_AUTH_SESSIONS)")
    with pytest.raises(OpsDispatchError) as caught:
        service.prepare_invocation("bawthub.deploy-prod-image", ARGS)
    assert caught.value.code == "config_drift" and "env:+BAWTHUB_AUTH_SESSIONS" in str(caught.value)
    executor.config_error = ConfigCheckError("renderer_image_missing", "renderer_image_missing: old")
    with pytest.raises(OpsDispatchError) as caught:
        service.prepare_invocation("bawthub.deploy-prod-image", ARGS)
    assert caught.value.code == "renderer_image_missing"


def test_unverified_release_is_refused_before_approval():
    service, _store, _ex = _service(FakeVerifier("workflow run 123456 branch is 'evil'"))
    with pytest.raises(OpsDispatchError) as caught:
        service.prepare_invocation("bawthub.deploy-prod-image", ARGS)
    assert caught.value.code == "release_unverified"


@pytest.mark.parametrize("args", [
    {**ARGS, "digest": "sha256:" + "D" * 64},
    {"workflow_run_id": "12; rm -rf /"},
    {},
])
def test_malformed_deploy_args_never_reach_the_verifier(args):
    service, _store, _ex = _service(FakeVerifier("must not be called"))
    with pytest.raises(OpsDispatchError) as caught:
        service.prepare_invocation("bawthub.deploy-prod-image", args)
    assert caught.value.code == "args_invalid"


def test_forged_release_binding_in_snapshot_is_rejected():
    service, _store, _ex = _service()
    snapshot = service.prepare_invocation("bawthub.deploy-prod-image", ARGS)
    snapshot["release"]["digest"] = "sha256:" + "e" * 64
    with pytest.raises(OpsDispatchError) as caught:
        service.dispatch_job(operation_slug="bawthub.deploy-prod-image", args=ARGS,
                             approved_snapshot=_rehash(snapshot))
    assert caught.value.code == "snapshot_invalid"


def test_ordinary_snapshot_may_not_smuggle_a_release():
    assert binding_matches_args({"spec": {"action": "restart"}, "resolved_args": {}})
    assert not binding_matches_args({"spec": {"action": "restart"}, "resolved_args": {}, "release": {}})


def _succeeded_deploy(service, store):
    job = service.dispatch_job(operation_slug="bawthub.deploy-prod-image", args=ARGS, idempotency_key="deploy-1")
    record = {"schema": DEPLOY_SCHEMA, "action": "deploy", "phase": "done", "target": NAME,
              "previous": {"image_id": OLD_ID, "image_ref": "bawthub-frontend-prod:latest", "release": None},
              "deployed": {"image_id": NEW_ID, "image_ref": f"{REPO}@{DIGEST}", "release": None}}
    store.mark_terminal(job["id"], state="succeeded", exit_code=0, output_tail=json.dumps(record))
    return job["id"]


def test_rollback_binds_last_known_good_from_succeeded_deploy():
    service, store, executor = _service()
    deploy_id = _succeeded_deploy(service, store)
    assert store.get_job(deploy_id).to_api()["deployment"]["previous"]["image_id"] == OLD_ID
    executor.current_image = NEW_ID
    checks = len(executor.config_checks)
    executor.config_error = ConfigCheckError("config_drift", "config_drift: (env:~X)")
    snapshot = service.prepare_invocation("bawthub.rollback-prod-image", {"deploy_job_id": deploy_id})
    assert snapshot["rollback"]["to_image_id"] == OLD_ID and snapshot["rollback"]["from_image_id"] == NEW_ID
    assert len(executor.config_checks) == checks  # rollback never checks config


def test_rollback_refuses_when_target_moved_on_or_job_not_a_deploy():
    service, store, executor = _service()
    deploy_id = _succeeded_deploy(service, store)
    executor.current_image = "sha256:" + "7" * 64
    with pytest.raises(OpsDispatchError, match="no longer runs"):
        service.prepare_invocation("bawthub.rollback-prod-image", {"deploy_job_id": deploy_id})
    with pytest.raises(OpsDispatchError, match="SUCCEEDED deploy"):
        service.prepare_invocation("bawthub.rollback-prod-image", {"deploy_job_id": "0" * 32})


def test_ordinary_jobs_expose_no_deployment():
    from llm_bawt.ops.models import OpsJob
    for tail in ("Docker restart completed", '{"schema": "other"}', None):
        assert OpsJob(id="1" * 32, operation_slug="x", output_tail=tail).to_api()["deployment"] is None


# ── GitHubReleaseVerifier against a fake GitHub ─────────────────────────────

def _resp(status=200, body=b"", location=None):
    return httpx.Response(status, content=body, headers={"Location": location} if location else {})


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


class FakeGitHub:
    def __init__(self, *, run=None, receipt=None, tag_commit=SOURCE, annotated=True, artifact="release-receipt"):
        api = "https://api.github.com/repos/bawthub/bawthub"
        self.seen: list[tuple[str, str | None]] = []
        run = {"status": "completed", "conclusion": "success", "path": SPEC["workflow_path"] + "@refs/heads/main",
               "head_branch": "main", "event": "workflow_dispatch", "head_sha": TRIGGER,
               "repository": {"full_name": "bawthub/bawthub"}, "html_url": "https://run", **(run or {})}
        receipt = {"schema": "bawthub.release-receipt/v1", "status": "complete", "repository": "bawthub/bawthub",
                   "workflow_run_id": "123456", "workflow_run_attempt": "1", "base_sha": TRIGGER,
                   "source_sha": SOURCE, "version": "1.4.2", "tag": "v1.4.2", "digest": DIGEST,
                   "image_repository": REPO, **(receipt or {})}
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("release.json", json.dumps(receipt))
        tag_obj = {"type": "tag", "sha": "9" * 40} if annotated else {"type": "commit", "sha": tag_commit}
        self.routes = {
            f"{api}/actions/runs/123456": _resp(body=json.dumps(run).encode()),
            f"{api}/actions/runs/123456/artifacts?name={artifact}": _resp(body=json.dumps({"artifacts": [
                {"name": artifact, "expired": False, "archive_download_url": f"{api}/zip"}]}).encode()),
            f"{api}/zip": _resp(302, location="https://blob.example/signed"),
            "https://blob.example/signed": _resp(body=archive.getvalue()),
            f"{api}/git/ref/tags/v1.4.2": _resp(body=json.dumps({"object": tag_obj}).encode()),
            f"{api}/git/tags/{'9' * 40}": _resp(body=json.dumps({"object": {"type": "commit", "sha": tag_commit}}).encode()),
        }

    def __call__(self, request):
        url = str(request.url)
        self.seen.append((url, request.headers.get("Authorization")))
        resp = self.routes.get(url)
        if resp is None and "/artifacts?name=" in url:
            # Like GitHub: an unknown artifact name is an empty listing, not 404.
            return _resp(body=b'{"total_count": 0, "artifacts": []}')
        if resp is None:
            return _resp(404)
        return resp


def test_github_verifier_accepts_bound_release_and_strips_auth_on_redirect():
    gh = FakeGitHub()
    release = GitHubReleaseVerifier("tok", client=_client(gh)).verify(SPEC, ARGS)
    assert release["image_ref"] == f"{REPO}@{DIGEST}" and release["trigger_sha"] == TRIGGER
    auth = dict(gh.seen)
    assert auth["https://blob.example/signed"] is None
    assert auth["https://api.github.com/repos/bawthub/bawthub/actions/runs/123456"] == "Bearer tok"


@pytest.mark.parametrize("gh_kwargs, message", [
    ({"run": {"head_branch": "feature"}}, "branch"),
    ({"run": {"event": "push"}}, "event"),
    ({"run": {"conclusion": "failure"}}, "conclusion"),
    ({"run": {"path": ".github/workflows/other.yml"}}, "workflow path"),
    ({"receipt": {"digest": "latest"}}, "digest"),
    ({"receipt": {"image_repository": "ghcr.io/other/frontend"}}, "image_repository"),
    ({"receipt": {"status": "partial"}}, "status"),
    ({"receipt": {"base_sha": "4" * 40}}, "base_sha"),
    ({"tag_commit": "5" * 40}, "does not resolve"),
])
def test_github_verifier_rejects_mismatches(gh_kwargs, message):
    with pytest.raises(ReleaseVerificationError, match=message):
        GitHubReleaseVerifier("tok", client=_client(FakeGitHub(**gh_kwargs))).verify(SPEC, ARGS)


def test_github_verifier_reads_latest_attempt_receipt():
    # TASK-1030: re-run attempt 2 publishes release-receipt-2.
    gh = FakeGitHub(run={"run_attempt": 2}, artifact="release-receipt-2",
                    receipt={"workflow_run_attempt": "2"})
    release = GitHubReleaseVerifier("tok", client=_client(gh)).verify(SPEC, ARGS)
    assert release["workflow_run_attempt"] == "2"
    assert release["receipt_status"] == "complete"
    # The attempt-specific artifact was used; the legacy name never consulted.
    urls = [u for u, _ in gh.seen]
    assert any(u.endswith("artifacts?name=release-receipt-2") for u in urls)
    assert not any(u.endswith("artifacts?name=release-receipt") for u in urls)


def test_github_verifier_rejects_attempt_receipt_for_other_attempt():
    gh = FakeGitHub(run={"run_attempt": 2}, artifact="release-receipt-2",
                    receipt={"workflow_run_attempt": "1"})
    with pytest.raises(ReleaseVerificationError, match="workflow_run_attempt"):
        GitHubReleaseVerifier("tok", client=_client(gh)).verify(SPEC, ARGS)


def test_github_verifier_never_falls_back_to_an_earlier_attempt_artifact():
    # Attempt 2 has no receipt yet; attempt 1's artifact must not satisfy it.
    gh = FakeGitHub(run={"run_attempt": 2}, artifact="release-receipt-1",
                    receipt={"workflow_run_attempt": "1"})
    with pytest.raises(ReleaseVerificationError, match="release-receipt-2"):
        GitHubReleaseVerifier("tok", client=_client(gh)).verify(SPEC, ARGS)


def test_github_verifier_legacy_receipt_still_verifies_when_attempt_known():
    gh = FakeGitHub(run={"run_attempt": 1})
    release = GitHubReleaseVerifier("tok", client=_client(gh)).verify(SPEC, ARGS)
    assert release["receipt_status"] == "complete"


def test_github_verifier_fails_closed_without_token():
    with pytest.raises(ReleaseVerificationError, match="token not connected"):
        GitHubReleaseVerifier("", client=_client(FakeGitHub())).verify(SPEC, ARGS)


def test_compose_declared_value_equal_to_old_image_default_survives_new_default(tmp_path):
    # TASK-1518 r1 B2: the clone drops values the OLD image supplied; a value
    # Compose declares must stay explicit when the NEW image's default changes.
    api = FakeDocker(compose=compose_project(environment={"NODE_ENV": "production", "PATH": "/usr/bin"}))
    api._new["Config"]["Env"] = ["PATH=/newbin"]
    assert json.loads(_deployer(api, tmp_path).run())["phase"] == "done"
    assert "PATH=/usr/bin" in api.create_bodies[0]["Env"]


# ── TASK-3292: the deployed image becomes the .env pin ──────────────────


def test_deploy_persists_the_digest_as_the_env_pin_atomically(tmp_path):
    api = FakeDocker()
    api.env_pin = "ghcr.io/bawthub/frontend@sha256:" + "0" * 64  # a stale pin
    record = json.loads(_deployer(api, tmp_path).run())
    ref = f"{REPO}@{DIGEST}"
    assert api.env_pin == ref and record["pin"] == {"variable": "BAWTHUB_FRONTEND_IMAGE", "image_ref": ref}
    (writer,) = [b for b in api.render_bodies if b["Entrypoint"] == ["sh"]]
    assert writer["Cmd"][-2:] == ["BAWTHUB_FRONTEND_IMAGE", ref]
    assert "mv -f" in writer["Cmd"][1] and writer["HostConfig"]["Binds"] == [f"{PROJECT_DIR}:{PROJECT_DIR}:rw"]
    assert writer["HostConfig"]["NetworkMode"] == "none" and writer["HostConfig"]["CapDrop"] == ["ALL"]
    # Every other sealed run stays read-only.
    assert all(b["HostConfig"]["Binds"][0].endswith(":ro") for b in api.render_bodies if b is not writer)


def test_pin_write_runs_as_the_env_owner_and_refuses_root(tmp_path):
    api = FakeDocker()
    _deployer(api, tmp_path).run()
    assert api.containers  # deployed
    writer_users = [b.get("User") for b in api.render_bodies if b["Entrypoint"] == ["sh"]]
    assert writer_users == ["1000:1000"]
    api2 = FakeDocker()
    api2.env_owner = "0:0"
    with pytest.raises(DeployFailed, match="pin in .env was not updated") as caught:
        _deployer(api2, tmp_path).run()
    # The target is live and verified; a pin failure never restores it.
    assert caught.value.outcome_known and api2.by_name(NAME)["Image"] == NEW_ID
    assert not api2.pin_bodies


def test_failed_pin_write_fails_the_deploy_without_touching_the_target(tmp_path):
    api = FakeDocker()
    api.pin_status = 5
    with pytest.raises(DeployFailed, match=r"pin_write_failed.*before any compose recreate"):
        _deployer(api, tmp_path).run()
    assert api.by_name(NAME)["Image"] == NEW_ID and api.env_pin == ""


def test_deploy_fails_when_compose_still_resolves_another_image(tmp_path):
    api = FakeDocker()
    api.pin_status = 0
    real = api.attach_stream

    def stale_after_write(container_id):
        stream = real(container_id)
        if api.containers[container_id]["Config"]["Entrypoint"] == ["sh"]:
            api.env_pin = "ghcr.io/bawthub/frontend@sha256:" + "0" * 64  # e.g. a duplicate later line
        return stream
    api.attach_stream = stale_after_write
    with pytest.raises(DeployFailed, match="Compose still resolves BAWTHUB_FRONTEND_IMAGE"):
        _deployer(api, tmp_path).run()


def test_rollback_never_pins_a_mutable_tag(tmp_path):
    # review cmxp89ioh #2: a still-resolving mutable tag keeps the image ID.
    api = FakeDocker(local_new=True)
    _deployer(api, tmp_path).run()
    api.images[OLD_ID]["_refs"] = ["bawthub-frontend-prod:latest"]
    snapshot = {"spec": {**SPEC, "action": "rollback_image"},
                "rollback": {"deploy_job_id": JOB_ID, "from_image_id": NEW_ID, "from_image_ref": f"{REPO}@{DIGEST}",
                             "to_image_id": OLD_ID, "to_image_ref": "bawthub-frontend-prod:latest",
                             "to_release": None}}
    ImageDeployer(api, snapshot, "0" * 32, lock_root=tmp_path / "locks", sleep=lambda _s: None).run()
    assert api.env_pin == OLD_ID


def test_pin_script_is_private_and_unpredictable():
    from llm_bawt.ops.compose_render import _PIN_SCRIPT
    assert "umask 077" in _PIN_SCRIPT and "mktemp" in _PIN_SCRIPT and "trap" in _PIN_SCRIPT
    assert "$$" not in _PIN_SCRIPT


def test_pin_write_and_check_hold_the_project_lock(tmp_path):
    # review cmxp89ioh #1: services sharing one .env serialize their pin.
    api = FakeDocker()
    real = api.attach_stream
    held = []

    def probe(container_id):
        if api.containers[container_id]["Config"]["Entrypoint"] == ["sh"]:
            locks = list((tmp_path / "locks").glob("env-pin-*.lock"))
            with locks[0].open("a") as other:
                try:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held.append(False)
                except BlockingIOError:
                    held.append(True)
        return real(container_id)
    api.attach_stream = probe
    _deployer(api, tmp_path).run()
    assert held == [True]
