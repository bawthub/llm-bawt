"""TASK-2128: the tenant installer's restart-row classifier."""

import json

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import create_engine

from llm_bawt.ops import OpsStore, tenant_catalog
from llm_bawt.ops.executor import validate_spec
from llm_bawt.ops.seeds import seed_all


def services(project):
    names = ["app", "agent-bridge", "frontend", "redis", "postgres", "pocket-tts", "house-h1", "house-h2"]
    return {s: f"{project}-{s}" for s in names}


def _store():
    store = object.__new__(OpsStore)
    store.events = None
    store.engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                                 poolclass=StaticPool)
    store._ensure_tables_exist()
    seed_all(store)
    return store


def test_plan_specs_are_valid_and_target_tenant_containers():
    planned = tenant_catalog.plan("t1", services("t1"))
    assert set(planned) == {
        "llm-bawt.restart-app", "llm-bawt.restart-bridge", "bawthub.restart-frontend",
        "llm-bawt.restart-redis", "llm-bawt.restart-aux", "llm-bawt.restart-house"}
    for fields in planned.values():
        validate_spec(fields["command_script"])
    assert json.loads(planned["llm-bawt.restart-app"]["command_script"])["container_name"] == "t1-app"
    house = json.loads(planned["llm-bawt.restart-house"]["command_script"])
    assert house["compose_project"] == "t1" and house["compose_service_from_arg"] == "house"
    aux = json.loads(planned["llm-bawt.restart-aux"]["args_schema_json"])
    assert aux["properties"]["service"]["enum"] == ["t1-pocket-tts"]


def test_absent_services_are_not_planned():
    assert set(tenant_catalog.plan("t1", {"app": "t1-app"})) == {"llm-bawt.restart-app"}


# "llm-bawt" makes the app and house targets identical to the seed's scripts.
@pytest.mark.parametrize("project", ["t1", "llm-bawt"])
def test_classify_enables_once_and_never_overrides_the_operator(project):
    store = _store()
    first = tenant_catalog.classify(store, project, services(project))
    assert len(first["classified"]) == 6 and not first["unchanged"]
    for slug in first["classified"]:
        row = store.get_operation_by_slug(slug)
        assert row.enabled and row.updated_by == tenant_catalog.ACTOR
    assert not store.get_operation_by_slug("llm-bawt.recreate-app").enabled

    for slug in ("llm-bawt.restart-app", "llm-bawt.restart-house"):
        store.update_operation(slug, {"enabled": False}, actor="operator")
    again = tenant_catalog.classify(store, project, services(project))
    assert again["classified"] == [] and len(again["unchanged"]) == 6
    for slug in ("llm-bawt.restart-app", "llm-bawt.restart-house"):
        assert not store.get_operation_by_slug(slug).enabled


def test_compare_and_set_refuses_a_row_changed_after_it_was_read():
    store = _store()
    row = store.get_operation_by_slug("llm-bawt.restart-redis")
    store.update_operation("llm-bawt.restart-redis", {"enabled": False}, actor="operator")
    assert store.update_operation("llm-bawt.restart-redis", {"enabled": True}, actor="x",
                                  expect_version=row.version) is None
    assert not store.get_operation_by_slug("llm-bawt.restart-redis").enabled


def test_soft_deleted_row_is_reported_missing():
    store = _store()
    store.soft_delete_operation("llm-bawt.restart-app", actor="operator")
    assert tenant_catalog.classify(store, "t1", {"app": "t1-app"})["missing"] == ["llm-bawt.restart-app"]


def test_main_seeds_a_fresh_catalog_before_classifying(monkeypatch, capsys):
    # A fresh tenant has no rows until first-run setup; the installer step must
    # still enable the restarts (found on the TASK-2128 fresh-VM run).
    store = object.__new__(OpsStore)
    store.events = None
    store.engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                                 poolclass=StaticPool)
    store._ensure_tables_exist()
    assert store.get_operation_by_slug("llm-bawt.restart-app") is None
    monkeypatch.setattr("llm_bawt.ops.store.OpsStore", lambda _config: store)
    monkeypatch.setattr("llm_bawt.utils.config.Config", lambda: None)
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps(services("t1"))))
    assert tenant_catalog.main(["--project", "t1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["classified"]) == 6 and not out["missing"]


def test_reconcile_rows_are_renamed_to_recreate_in_place():
    """TASK-3695: existing "reconcile-*-config" rows (and the plan's targets)
    become "recreate-*", keeping operator edits; reseeding adds no duplicate."""
    store = object.__new__(OpsStore)
    store.events = None
    store.engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                                 poolclass=StaticPool)
    store._ensure_tables_exist()
    seed_all(store)
    from sqlalchemy import text
    with store.engine.begin() as conn:
        for new, old in (("llm-bawt.recreate-app", "llm-bawt.reconcile-app-config"),
                         ("llm-bawt.recreate-app-crawl4ai-bridge", "llm-bawt.cutover-plan")):
            conn.execute(text("UPDATE ops_operations SET slug = :old WHERE slug = :new"), {"old": old, "new": new})
            conn.execute(text("UPDATE ops_operations SET command_script = replace(command_script, :n, :o)"),
                         {"n": f'"{new}"', "o": f'"{old}"'})
        conn.execute(text("UPDATE ops_operations SET title = 'Reconcile llm-bawt app configuration',"
                          " approval_prompt_prefix = 'Reconcile llm-bawt app configuration with the same image (x)',"
                          " timeout_seconds = 4321 WHERE slug = 'llm-bawt.reconcile-app-config'"))
    before = len(store.list_operations(include_disabled=True))
    seed_all(store)
    assert len(store.list_operations(include_disabled=True)) == before
    assert store.get_operation_by_slug("llm-bawt.reconcile-app-config") is None
    row = store.get_operation_by_slug("llm-bawt.recreate-app")
    assert row.timeout_seconds == 4321
    assert row.title == "Recreate llm-bawt app (same image, current config)"
    assert row.approval_prompt_prefix == "Recreate llm-bawt app with the same image (x)"
    plan = store.get_operation_by_slug("llm-bawt.recreate-app-crawl4ai-bridge")
    assert '"llm-bawt.recreate-app"' in plan.command_script
    assert "reconcile-app-config" not in plan.command_script


def test_already_renamed_install_gets_its_stale_sequence_schema_repaired():
    """TASK-3695: the first rename left old names in the sequence's allowed
    steps, so every recreate step was refused. No row has an old slug here."""
    from sqlalchemy import text
    store = _store()
    slug = "llm-bawt.operation-sequence"
    seeded = store.get_operation_by_slug(slug)
    stale = seeded.args_schema_json
    for service in ("app", "crawl4ai", "claude-code-bridge"):
        stale = stale.replace(f'"llm-bawt.recreate-{service}"', f'"llm-bawt.reconcile-{service}-config"')
    assert stale.count("reconcile-") == 3
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE ops_operations SET args_schema_json = :s, timeout_seconds = 4321"
                          " WHERE slug = :slug"), {"s": stale, "slug": slug})

    seed_all(store)

    row = store.get_operation_by_slug(slug)
    steps = json.loads(row.args_schema_json)["properties"]["steps"]
    assert steps["items"]["properties"]["operation"]["enum"] == json.loads(row.command_script)["operations"]
    assert row.args_schema_json == seeded.args_schema_json
    assert row.timeout_seconds == 4321
