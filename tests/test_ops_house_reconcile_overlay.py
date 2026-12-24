"""TASK-2406: same-image reconcile of an agent house from the ops catalog.

A house's Compose label ends in a deployment overlay outside the checkout, its
service declares a read-only root filesystem, and recreating it must hold the
house against new assignments. Pure functions and SQLite, no Docker."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine

from llm_bawt.house_retirement import RESERVATIONS, HouseAssignmentRetiring, assert_assignable, reservations
from llm_bawt.ops.app_config_reconcile import approval_text, validate_label_compose_config
from llm_bawt.ops.compose_config import BUILT_PROFILE, apply_desired, canonical_hash, needs_read_only_worker, translate
from llm_bawt.ops.compose_render import (ComposeError, compose_source, overlay_files_valid, overlay_mounts,
                                         overlay_paths)
from llm_bawt.ops.house_guard import hold_id, house_targets, recreate_houses, release_houses, reserve_houses
from llm_bawt.ops.sealed_container import sealed_body
from llm_bawt.ops.source_state import SourceStateError, source_plan
from tests.test_ops_init_memory_profile import IMAGE, NAME, SERVICE, SPEC, _container, _drift, _rendered

PROJECT = "/srv/dev/llm-bawt"
ROOT = "/srv/dev/deployment/llm-bawt/houses"
HOUSE_FILE = f"{ROOT}/houses.compose.json"
ENV_FILE = f"{ROOT}/frontend.env"
BASE = [f"{PROJECT}/docker-compose.yml", f"{PROJECT}/docker-compose.dev.yml"]
PIN = "/srv/dev/.agent-work/artifacts/TASK-2405/caid/activation/to-h3.yml"
RENDERER = "docker@sha256:" + "a" * 64


def _config(**over):
    config = {"renderer_image": RENDERER, "overlay_root": ROOT,
              "overlay_files": ["houses.compose.json", "frontend.env"]}
    config.update(over)
    return {k: v for k, v in config.items() if v is not None}


def _spec(**over):
    return {"compose_config": _config(**over)}


def _labelled(files, working_dir=PROJECT):
    return {"Config": {"Labels": {"com.docker.compose.project.working_dir": working_dir,
                                  "com.docker.compose.project.config_files": ",".join(files)}}}


# ── read-only root filesystem on the built kind ─────────────────────────────

def _apply(old, desired):
    return apply_desired({"Labels": {}, "HostConfig": dict(old["HostConfig"])}, old, desired,
                         container_name=NAME, service=SERVICE, rendered_hash="h", image=IMAGE)


def test_undeclared_read_only_keeps_the_desired_configuration_and_its_hash():
    desired = translate(_rendered(), SPEC, "unused", BUILT_PROFILE)
    assert "read_only" not in desired and not needs_read_only_worker(desired)
    assert canonical_hash(desired) == canonical_hash(translate(_rendered(read_only=False), SPEC, "unused",
                                                               BUILT_PROFILE))
    assert _drift(_rendered(), _container()) == []
    assert _apply(_container(), desired)["HostConfig"]["ReadonlyRootfs"] is False


def test_declared_read_only_is_modelled_compared_and_applied():
    rendered = _rendered(read_only=True)
    desired = translate(rendered, SPEC, "unused", BUILT_PROFILE)
    assert desired["read_only"] is True and needs_read_only_worker(desired)
    assert _drift(rendered, _container()) == ["read_only:~"]
    assert _drift(rendered, _container(ReadonlyRootfs=True)) == []
    assert _apply(_container(), desired)["HostConfig"]["ReadonlyRootfs"] is True


def test_an_undeclared_read_only_container_is_drift_and_is_cleared():
    assert _drift(_rendered(), _container(ReadonlyRootfs=True)) == ["read_only:~"]
    assert needs_read_only_worker({}, ["read_only:~"])


# ── overlay declaration ──────────────────────────────────────────────────────

def test_overlay_paths_split_compose_and_env_files():
    assert overlay_paths(_config()) == ([HOUSE_FILE], [ENV_FILE])
    assert overlay_paths({"renderer_image": RENDERER}) == ([], [])
    validate_label_compose_config({"compose_config": _config()})


@pytest.mark.parametrize("over", [
    {"overlay_root": "/etc/houses"},                      # a trusted renderer path
    {"overlay_root": "/run/compose-secrets"},             # the secrets mount
    {"overlay_root": "/srv/../etc"},                      # not clean
    {"overlay_root": None},                               # files without a root
    {"overlay_files": None},                              # a root without files
    {"overlay_files": ["frontend.env"]},                  # no Compose file
    {"overlay_files": ["a.yml", "b.yml", "c.json"]},      # too many Compose files
    {"overlay_files": ["../x.yml"]},                      # not a plain name
    {"overlay_files": ["houses.compose.json", "houses.compose.json"]},
    {"overlay_files": ["secrets.txt", "houses.compose.json"]},
])
def test_an_invalid_overlay_declaration_is_refused(over):
    with pytest.raises(ValueError):
        validate_label_compose_config({"compose_config": _config(**over)})


def test_the_overlay_may_not_overlap_the_project():
    with pytest.raises(ValueError):
        overlay_mounts(_config(overlay_root=f"{PROJECT}/deploy"), PROJECT)
    assert overlay_mounts(_config(), PROJECT) == (HOUSE_FILE, ENV_FILE)


def test_adopt_files_without_an_overlay_only_detach_and_need_clean_paths():
    # TASK-2590: no overlay = a detach list, which must be in-project files
    # followed by outside ones; a lone outside file never renders.
    spec = {"compose_config": {"renderer_image": RENDERER, "adopt_files": [PIN]}}
    validate_label_compose_config(spec)
    with pytest.raises(ComposeError):
        compose_source(spec, _labelled([PIN]))
    with pytest.raises(ValueError):
        validate_label_compose_config({"compose_config": _config(adopt_files=["relative.yml"])})


# ── compose source: label tail and adoption ─────────────────────────────────

def test_a_label_ending_in_the_declared_overlay_renders_from_it():
    source = compose_source(_spec(), _labelled([*BASE, HOUSE_FILE]))
    assert source == {"project_dir": PROJECT, "compose_files": [*BASE, HOUSE_FILE]}
    assert overlay_files_valid(_config(), PROJECT, source["compose_files"])


@pytest.mark.parametrize("files", [
    [*BASE],                                   # overlay missing
    [*BASE, f"{ROOT}/other.compose.json"],     # another external file
    [*BASE, HOUSE_FILE, PIN],                  # an extra tail without adoption
    [HOUSE_FILE, *BASE],                       # overlay not at the end
    ["/elsewhere/docker-compose.yml", HOUSE_FILE],
])
def test_any_other_label_is_refused(files):
    with pytest.raises(ComposeError) as caught:
        compose_source(_spec(), _labelled(files))
    assert caught.value.code == "compose_source_invalid"


def test_the_exact_adopted_label_renders_from_the_catalog_list_without_the_pin():
    old = [*BASE, HOUSE_FILE, PIN]
    source = compose_source(_spec(adopt_files=old), _labelled(old))
    assert source["compose_files"] == [*BASE, HOUSE_FILE]
    with pytest.raises(ComposeError):
        compose_source(_spec(adopt_files=old), _labelled([*BASE, PIN, HOUSE_FILE]))


def test_a_sibling_checkout_rebases_only_the_project_files():
    other = "/srv/dev/llm-bawt-next"
    source = compose_source(_spec(), _labelled([*BASE, HOUSE_FILE]), other)
    assert source["compose_files"] == [f"{other}/docker-compose.yml", f"{other}/docker-compose.dev.yml", HOUSE_FILE]


def test_the_bound_source_must_keep_the_overlay_tail():
    assert not overlay_files_valid(_config(), PROJECT, [*BASE])
    assert not overlay_files_valid(_config(), PROJECT, [*BASE, HOUSE_FILE, ENV_FILE])
    assert overlay_files_valid({"renderer_image": RENDERER}, PROJECT, BASE)


def test_the_card_names_the_overlay_and_the_adopted_label():
    from llm_bawt.ops.app_config_reconcile import _overlay_text
    text = _overlay_text(_spec(adopt_files=[*BASE, HOUSE_FILE, PIN]))
    assert HOUSE_FILE in text and ENV_FILE in text and PIN in text and "never read" in text
    assert _overlay_text({"compose_config": {"renderer_image": RENDERER}}) == ""
    assert callable(approval_text)


# ── renderer container ──────────────────────────────────────────────────────

def test_overlay_files_are_single_read_only_binds_never_created():
    body = sealed_body("img", entrypoint=["env"], cmd=[], env=[], directory=PROJECT, labels={}, role="r",
                       ro_bind_files=(HOUSE_FILE, ENV_FILE))
    host = body["HostConfig"]
    assert host["Binds"] == [f"{PROJECT}:{PROJECT}:ro"]
    binds = [m for m in host["Mounts"] if m["Type"] == "bind"]
    assert [(m["Source"], m["Target"], m["ReadOnly"]) for m in binds] == [
        (HOUSE_FILE, HOUSE_FILE, True), (ENV_FILE, ENV_FILE, True)]
    assert host["NetworkMode"] == "none" and host["ReadonlyRootfs"] is True and host["CapDrop"] == ["ALL"]


def test_no_overlay_leaves_the_renderer_body_unchanged():
    body = sealed_body("img", entrypoint=["env"], cmd=[], env=[], directory=PROJECT, labels={}, role="r")
    assert "Mounts" not in body["HostConfig"]


# ── git source guard covers only in-project files ───────────────────────────

def _plan(compose_files, spec_over=None):
    spec = {"compose_config": _config(), "source_mounts": [], "data_mounts": [], "env_names": [],
            **(spec_over or {})}
    desired = {"mounts": {}, "env": {}}
    return source_plan(spec, {"project_dir": PROJECT, "compose_files": compose_files},
                       {"Mounts": []}, {"Config": {"Env": []}}, desired)


def test_the_overlay_is_not_git_checked_but_project_files_are():
    plan = _plan([*BASE, HOUSE_FILE])
    assert plan["compose_files"] == ["docker-compose.yml", "docker-compose.dev.yml"]


def test_an_undeclared_external_compose_file_is_refused():
    with pytest.raises(SourceStateError) as caught:
        _plan([*BASE, "/srv/dev/elsewhere/x.yml"])
    assert "source_compose_outside" in str(caught.value)


# ── the house runtime: fresh tmpfs, pnpm store, preview env ─────────────────

TMPFS = {"/tmp": "size=512m,mode=1777", "/home/bridge/.cache": "size=512m,exec",
         "/home/bridge/.config": "size=16m", "/home/bridge/.codex": "size=64m", "/home/bridge/.npm": "size=256m"}
HOUSE_ENV = {"PYTHONPYCACHEPREFIX": "/tmp/llm-bawt-pycache", "npm_config_store_dir": "/home/bridge/dev/.pnpm-store",
             "NODE_ENV": "production", "PORT": "3000", "VITE_IN_DOCKER": "1"}


def _house_plan(env=None, *, tmpfs=None, mounts=None, image_volumes=None, data=None, names=("PORT", "VITE_IN_DOCKER")):
    tmpfs = TMPFS if tmpfs is None else tmpfs
    spec = {"compose_config": _config(), "source_mounts": [], "env_names": list(names),
            "data_mounts": sorted(tmpfs) + list(mounts or {}) if data is None else data}
    desired = {"mounts": dict(mounts or {}), "env": dict(HOUSE_ENV if env is None else env), "tmpfs": dict(tmpfs)}
    image = {"Config": {"Env": [], "Volumes": dict.fromkeys(image_volumes or [], {})}}
    return source_plan(spec, {"project_dir": PROJECT, "compose_files": BASE}, {"Mounts": []}, image, desired)


def _refusals(**kw):
    with pytest.raises(SourceStateError) as caught:
        _house_plan(**kw)
    return str(caught.value)


def test_the_house_runtime_passes_with_its_tmpfs_listed_as_data():
    plan = _house_plan()
    assert plan["bytecode_ok"] is True
    assert set(TMPFS) <= set(plan["classification"]["data_mounts"])
    assert plan["classification"]["opaque_env"] == ["PORT", "VITE_IN_DOCKER"]


def test_an_unlisted_tmpfs_is_still_unclassified():
    assert "source_mount_unclassified" in _refusals(data=[])


@pytest.mark.parametrize("prefix", ["/tmp/llm-bawt-pycache", "/tmp"])
def test_a_bytecode_prefix_in_a_fresh_tmpfs_is_safe(prefix):
    assert _house_plan({**HOUSE_ENV, "PYTHONPYCACHEPREFIX": prefix})["bytecode_ok"] is True


@pytest.mark.parametrize("case", ["no-tmpfs", "bind-inside", "volume-at-tmp", "image-volume", "holds-tmpfs", "relative"])
def test_a_bytecode_prefix_refuses_unless_only_a_fresh_tmpfs_holds_it(case):
    bind = {"type": "bind", "source": f"{PROJECT}/x", "read_only": False}
    kw = {"no-tmpfs": {"tmpfs": {k: v for k, v in TMPFS.items() if k != "/tmp"}, "mounts": {"/tmp": bind}},
          "bind-inside": {"mounts": {"/tmp/llm-bawt-pycache/x": bind}},
          "volume-at-tmp": {"mounts": {"/tmp": {"type": "volume", "source": "v"}}},
          "image-volume": {"image_volumes": ["/tmp"]},
          "holds-tmpfs": {"env": {**HOUSE_ENV, "PYTHONPYCACHEPREFIX": "/home/bridge"}},
          "relative": {"env": {**HOUSE_ENV, "PYTHONPYCACHEPREFIX": "/tmp/../app/src"}}}[case]
    assert "source_bytecode_unsafe" in _refusals(**kw)


@pytest.mark.parametrize("name,value", [("npm_config_store_dir", "/home/bridge/dev/elsewhere"),
                                        ("NODE_ENV", "--require=/tmp/x.js"), ("NODE_ENV", "")])
def test_house_product_variables_take_only_their_fixed_values(name, value):
    assert "source_env_unsafe" in _refusals(env={**HOUSE_ENV, name: value})


@pytest.mark.parametrize("name", ["npm_config_script_shell", "node_env", "path"])
def test_other_lower_case_names_stay_unsafe(name):
    assert "source_env_unsafe" in _refusals(env={**HOUSE_ENV, name: "x"})


@pytest.mark.parametrize("names", [["NODE_ENV"], ["npm_config_store_dir"]])
def test_house_product_variables_cannot_be_listed_as_opaque(names):
    from llm_bawt.ops.source_state import validate_source_spec
    with pytest.raises(ValueError):
        validate_source_spec({"compose_config": _config(), "source_repository": "o/r", "source_branch": "main",
                              "source_mounts": ["/app/src"], "data_mounts": [], "env_names": names})


# ── house guard and reservation ─────────────────────────────────────────────

APP_SPEC = {"action": "reconcile_app_config", "container_name": "llm-bawt-house-h3",
            "compose_project": "llm-bawt", "compose_service": "house-h3"}


def test_a_house_reconcile_is_guarded_and_recreates_the_house():
    assert house_targets(APP_SPEC, {}) == ("h3",)
    assert recreate_houses(APP_SPEC, {}) == ("h3",)
    assert recreate_houses({**APP_SPEC, "action": "restart"}, {}) == ()
    assert recreate_houses({**APP_SPEC, "container_name": "llm-bawt-app", "compose_service": "app"}, {}) == ()


@pytest.fixture()
def engine():
    eng = create_engine("sqlite://")
    with eng.begin() as conn:
        RESERVATIONS.create(conn)
    return eng


def test_reserve_holds_a_free_house_and_blocks_assignment_until_released(engine):
    owner = hold_id("0" * 32)
    assert reserve_houses(engine, lambda h: [], ["h3"], owner) is None
    with engine.connect() as conn:
        assert reservations(conn) == {"h3": owner}
        with pytest.raises(HouseAssignmentRetiring):
            assert_assignable(conn, "h3", "vex")
        assert_assignable(conn, "h2", "vex")
    assert reserve_houses(engine, lambda h: [], ["h3"], owner) is None  # idempotent for the owner
    release_houses(engine, ["h3"], owner)
    with engine.connect() as conn:
        assert reservations(conn) == {}


def test_an_occupied_or_foreign_held_house_is_refused_and_nothing_is_reserved(engine):
    assert "occupied (assigned to vex)" in reserve_houses(engine, lambda h: ["assigned to vex"], ["h3"], "ops-a")
    with engine.connect() as conn:
        assert reservations(conn) == {}
    assert reserve_houses(engine, lambda h: [], ["h3"], "ops-a") is None
    assert "reserved by ops-a" in reserve_houses(engine, lambda h: [], ["h3"], "ops-b")
    release_houses(engine, ["h3"], "ops-b")  # another owner's hold is never touched
    with engine.connect() as conn:
        assert reservations(conn) == {"h3": "ops-a"}


# ── review cmwl71pwf: overlay inputs must be regular files ──────────────────

class _FakeSealed:
    def __init__(self, listed, status=0):
        self.listed, self.status, self.calls = listed, status, []

    def run(self, **kwargs):
        self.calls.append(kwargs)
        out = "".join(f"{p}\n" for p in self.listed).encode()
        return self.status, b"\x01\x00\x00\x00" + len(out).to_bytes(4, "big") + out


def _renderer():
    from llm_bawt.ops.compose_render import ComposeRenderer
    return ComposeRenderer(object(), {"compose_config": _config()}, tag="t1")


def test_regular_overlay_files_pass_the_type_check():
    sealed = _FakeSealed([HOUSE_FILE, ENV_FILE])
    _renderer()._check_overlay_files(sealed, {"project_dir": PROJECT}, (HOUSE_FILE, ENV_FILE))
    call = sealed.calls[0]
    assert call["entrypoint"] == ["find"] and call["ro_bind_files"] == (HOUSE_FILE, ENV_FILE)
    assert call["cmd"][-4:] == ["-maxdepth", "0", "-type", "f"]


@pytest.mark.parametrize("listed, status", [([HOUSE_FILE], 0), ([], 0), ([HOUSE_FILE, ENV_FILE], 1)])
def test_a_directory_or_unreadable_overlay_input_is_refused(listed, status):
    with pytest.raises(ComposeError) as caught:
        _renderer()._check_overlay_files(_FakeSealed(listed, status), {"project_dir": PROJECT},
                                         (HOUSE_FILE, ENV_FILE))
    assert caught.value.code == "compose_source_invalid"


# ── review cmwl71pwf: a missed release is retried by the pump ───────────────

def test_the_pump_settles_holds_of_known_outcome_jobs_only(engine):
    import json
    from types import SimpleNamespace
    from llm_bawt.ops.service import OpsService

    def snap(service):
        return json.dumps({"spec": {**APP_SPEC, "container_name": f"llm-bawt-house-{service}",
                                    "compose_service": f"house-{service}"}, "resolved_args": {}})

    jobs = {"a" * 32: ("succeeded", "h1"), "b" * 32: ("failed", "h2"), "c" * 32: ("lost", "h3"),
            "d" * 32: ("running", "h4")}
    for job_id, (_state, house) in jobs.items():
        assert reserve_houses(engine, lambda h: [], [house], hold_id(job_id)) is None
    service = OpsService.__new__(OpsService)
    service.store = SimpleNamespace(engine=engine, get_job=lambda i: SimpleNamespace(
        id=i, state=jobs[i][0], invocation_snapshot_json=snap(jobs[i][1])) if i in jobs else None)
    service._settle_house_holds()
    with engine.connect() as conn:
        assert reservations(conn) == {"h3": hold_id("c" * 32), "h4": hold_id("d" * 32)}
