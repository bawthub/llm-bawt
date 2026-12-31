"""The name a bot's workspace files go by: kept through a rename, retired with its data (TASK-5002)."""
from __future__ import annotations

import asyncio
import importlib
from types import SimpleNamespace

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import text

from llm_bawt.agent_backends import workspace_files
from llm_bawt.agent_backends.workspace_files import gone, name_for
from llm_bawt.bot_purge_execute import execute_bot_purge
from llm_bawt.bot_purge_preview import preview_bot_purge
from tests.test_bot_renames_pg import _move, _name, _rename, _tidy, fresh  # noqa: F401
from tests.test_profile_route_gate_pg import _create, rig  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture(autouse=True)
def _names(rig):  # noqa: F811
    yield
    with rig.engine.begin() as conn:
        conn.execute(text("DELETE FROM bot_workspaces"))
        conn.execute(text("DELETE FROM deleted_workspaces"))


def _purge(engine, slug, delete_profile):
    digest = preview_bot_purge(engine, slug, delete_profile=delete_profile)["manifest_digest"]
    execute_bot_purge(engine, slug, manifest_digest=digest, delete_profile=delete_profile)


def _bot(rig):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    return slug


def _upgrade(engine, monkeypatch):
    """Run the migration on a database that has bots."""
    migration = importlib.import_module("migrations.versions.0076_bot_workspaces")
    monkeypatch.setattr(migration, "context", SimpleNamespace(is_offline_mode=lambda: False))
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        migration.upgrade()


def test_a_bot_keeps_its_name_through_a_rename(rig, fresh):  # noqa: F811
    slug = _bot(rig)
    name = name_for(rig.engine, slug)
    assert name_for(rig.engine, slug) == name != slug

    _rename(rig, slug, _name(fresh))
    _move(rig)
    assert name_for(rig.engine, fresh) == name and gone(rig.engine) == set()

    _purge(rig.engine, fresh, True)
    assert gone(rig.engine) == {name}


@pytest.mark.parametrize("delete_profile", [True, False])
def test_the_next_bot_under_an_id_gets_another_name(rig, delete_profile):  # noqa: F811
    slug, other = _bot(rig), _bot(rig)
    name, kept = name_for(rig.engine, slug), name_for(rig.engine, other)
    _purge(rig.engine, slug, delete_profile)
    assert gone(rig.engine) == {name}
    assert name_for(rig.engine, slug) not in (name, kept)
    assert name_for(rig.engine, other) == kept


def test_deleting_only_the_profile_keeps_the_files(rig):  # noqa: F811
    slug = _bot(rig)
    name = name_for(rig.engine, slug)
    assert rig.store.delete(slug)
    assert name_for(rig.engine, slug) == name and gone(rig.engine) == set()


def test_bots_from_before_the_table_keep_their_folders(rig, fresh, monkeypatch):  # noqa: F811
    slug, later = _bot(rig), rig.new_slug()
    with rig.engine.begin() as conn:
        conn.execute(text("DROP TABLE bot_workspaces, deleted_workspaces"))
    _upgrade(rig.engine, monkeypatch)
    _create(rig, later)
    _upgrade(rig.engine, monkeypatch)  # run again, it names nobody
    assert name_for(rig.engine, slug) == slug and name_for(rig.engine, later) != later

    # Renamed, then deleted: its old folder goes, and the next bot under either ID has its own.
    _rename(rig, slug, _name(fresh))
    _move(rig)
    assert name_for(rig.engine, fresh) == slug
    _purge(rig.engine, fresh, True)
    assert gone(rig.engine) == {slug}
    assert name_for(rig.engine, slug) != slug and name_for(rig.engine, fresh) not in (slug, fresh)


def test_a_list_that_was_not_sent_is_sent_later(rig, monkeypatch):  # noqa: F811
    sent = []

    def say(engine, config=None):
        sent.append(gone(engine))
        if len(sent) == 1:
            raise ConnectionError("Redis is down")

    health = SimpleNamespace(succeeded=lambda: None, failed=lambda exc: None)
    monkeypatch.setattr(workspace_files, "say", say)
    monkeypatch.setattr(workspace_files, "RETRY_SECONDS", 0.01)
    monkeypatch.setattr("llm_bawt.utils.background_loops.this_loop", lambda: health)
    service = SimpleNamespace(config=None, dispatcher=SimpleNamespace(store=SimpleNamespace(engine=rig.engine)))
    slug = _bot(rig)
    name = name_for(rig.engine, slug)

    async def until(count):
        async with asyncio.timeout(10):
            while len(sent) < count:
                await asyncio.sleep(0.01)

    async def scenario():
        running = asyncio.create_task(workspace_files.run_workspace_files(service))
        await until(2)  # refused once, then sent
        _purge(rig.engine, slug, True)
        workspace_files.say_again()
        await until(3)
        running.cancel()

    asyncio.run(scenario())
    workspace_files.say_again()  # the app is stopping: nothing to wake
    assert sent == [set(), set(), {name}]
