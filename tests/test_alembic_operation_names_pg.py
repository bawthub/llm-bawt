"""TASK-3994: revision 0030 renames the recreate operations and deletes the service plan."""

from __future__ import annotations

import hashlib
import json

import pytest
from sqlalchemy import text

from tests.private_postgres import private_module_db, private_pg  # noqa: F401  (fixtures)
from tests.test_alembic_ops_store_pg import HEAD, make_db, new_process, stamp  # noqa: F401

pytest.importorskip("alembic")

from llm_bawt.ops.seeds import seed_all
from llm_bawt.ops.store import OpsStore
from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

APP, OLD_APP = "llm-bawt.recreate-app", "llm-bawt.reconcile-app-config"
SEQUENCE = "llm-bawt.operation-sequence"


@pytest.fixture
def store(make_db):  # noqa: F811
    """A seeded install that has every revision but this one."""
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    store = OpsStore(None, engine=engine)
    seed_all(store)
    stamp(engine, "0029_deliveries")
    return store


def upgrade(store) -> OpsStore:
    engine = new_process(store.engine)
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    return OpsStore(None, engine=engine)


def execute(store, sql, **params):
    with store.engine.begin() as conn:
        conn.execute(text(sql), params)


def plan_row(store, slug, *, enabled=False):
    """The deleted service plan as earlier releases stored it."""
    sibling = store.get_operation_by_slug(APP)
    data = {k: getattr(sibling, k) for k in ("title", "description", "executor_kind", "command_script",
                                             "args_schema_json", "args_defaults_json", "risk_level", "category")}
    store.create_operation({**data, "slug": slug}, actor="system-seed")
    execute(store, "UPDATE ops_operations SET enabled = :on, command_script = :script WHERE slug = :slug",
            on=enabled, slug=slug,
            script=json.dumps({"action": "reconcile_service_plan", "targets": [OLD_APP]}))


def history(store, slug):
    with store.engine.connect() as conn:
        return conn.execute(text("SELECT version, snapshot_json, actor FROM ops_operation_revisions"
                                 " WHERE operation_slug = :slug ORDER BY version"), {"slug": slug}).all()


def assert_consistent(store):
    for row in store.list_operations(include_disabled=True):
        assert row.script_hash == hashlib.sha256(row.command_script.encode()).hexdigest(), row.slug
        latest = json.loads(history(store, row.slug)[-1].snapshot_json)
        assert (latest["version"], latest["slug"], latest["command_script"], latest["script_hash"]) == (
            row.version, row.slug, row.command_script, row.script_hash)


def test_an_older_install_keeps_its_edits_under_the_new_names(store):
    plan_row(store, "llm-bawt.cutover-plan")
    execute(store, "UPDATE ops_operations SET slug = :old, timeout_seconds = 4321,"
                   " title = 'Reconcile llm-bawt app configuration',"
                   " approval_prompt_prefix = 'Reconcile llm-bawt app configuration with the same image (x)'"
                   " WHERE slug = :new", old=OLD_APP, new=APP)
    execute(store, "UPDATE ops_operation_revisions SET operation_slug = :old WHERE operation_slug = :new",
            old=OLD_APP, new=APP)
    for field in ("command_script", "args_schema_json"):
        execute(store, f"UPDATE ops_operations SET {field} = replace({field}, :new, :old) WHERE slug = :slug",
                old=f'"{OLD_APP}"', new=f'"{APP}"', slug=SEQUENCE)
    before = {row.slug: row.version for row in store.list_operations(include_disabled=True)}

    upgraded = upgrade(store)

    assert upgraded.get_operation_by_slug(OLD_APP) is None
    row = upgraded.get_operation_by_slug(APP)
    assert (row.timeout_seconds, row.version) == (4321, before[OLD_APP] + 1)
    assert row.title == "Recreate llm-bawt app (same image, current config)"
    assert row.approval_prompt_prefix == "Recreate llm-bawt app with the same image (x)"
    assert [entry.version for entry in history(upgraded, APP)] == [1, 2]
    sequence = upgraded.get_operation_by_slug(SEQUENCE)
    assert APP in json.loads(sequence.command_script)["operations"]
    assert "reconcile-" not in sequence.args_schema_json
    assert_consistent(upgraded)

    after = {row.slug: row.version for row in upgraded.list_operations(include_disabled=True)}
    untouched = set(before) - {OLD_APP, SEQUENCE, "llm-bawt.cutover-plan"}
    assert {slug: after[slug] for slug in untouched} == {slug: before[slug] for slug in untouched}
    seed_all(upgraded)
    assert {row.slug: row.version for row in upgraded.list_operations(include_disabled=True)} == after


@pytest.mark.parametrize("slug", ["llm-bawt.cutover-plan", "llm-bawt.recreate-app-crawl4ai-bridge"])
def test_the_service_plan_is_deleted_and_not_seeded_again(store, slug):
    plan_row(store, slug, enabled=True)
    upgraded = upgrade(store)
    seed_all(upgraded)
    listed = {row.slug for row in upgraded.list_operations(include_disabled=True)}
    assert not listed & {"llm-bawt.cutover-plan", "llm-bawt.recreate-app-crawl4ai-bridge"}
    row = upgraded.get_operation_by_slug(slug)
    assert not row.enabled and row.soft_deleted_at is not None
    latest = json.loads(history(upgraded, slug)[-1].snapshot_json)
    assert latest["enabled"] is False and latest["soft_deleted_at"]


def test_a_script_the_startup_rename_changed_gets_its_hash_back(store):
    execute(store, "UPDATE ops_operations SET script_hash = :stale WHERE slug = :slug", stale="0" * 64, slug=APP)
    upgraded = upgrade(store)
    assert upgraded.get_operation_by_slug(APP).version == 2
    assert_consistent(upgraded)


def test_an_operation_already_under_the_new_name_is_not_replaced(store):
    execute(store, "INSERT INTO ops_operations SELECT (jsonb_populate_record(o, jsonb_build_object("
                   "'id', 'old-row', 'slug', CAST(:old AS text)))).* FROM ops_operations o WHERE slug = :new",
            old=OLD_APP, new=APP)
    upgraded = upgrade(store)
    assert upgraded.get_operation_by_slug(APP).version == 1
    assert upgraded.get_operation_by_slug(OLD_APP).version == 1
