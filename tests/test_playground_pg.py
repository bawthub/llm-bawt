"""Playground store on PostgreSQL (TASK-2190/2195): mailbox and purge."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text, update

from llm_bawt.media.object_store import FsBlobBackend
from llm_bawt.playground.bell import BellCleaner
from llm_bawt.playground.service import Playground, Source
from llm_bawt.playground.store import PlaygroundStore, artifacts, public_view
from llm_bawt.utils.db import get_shared_engine
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def pg(tmp_path, monkeypatch):
    monkeypatch.setattr(BellCleaner, "run", lambda self: None)
    store = PlaygroundStore(get_shared_engine(require_test_db_config()))
    with store.engine.begin() as conn:
        conn.execute(text("DELETE FROM playground_artifacts"))
    yield Playground(store, FsBlobBackend(tmp_path))
    with store.engine.begin() as conn:
        conn.execute(text("DELETE FROM playground_artifacts"))


def _send(pg):
    return pg.send(user_id="u", bot_id="vex", title="t", note=None,
                   source=Source(kind="audio", mime="audio/wav", filename=None, data=b"RIFF"))


def test_mailbox_search_and_trash_purge_on_postgres(pg, tmp_path):
    first, second = _send(pg), _send(pg)
    _, token = pg.open(first["id"], "u")
    pg.open(first["id"], "u")
    assert pg.store.viewable(first["id"], "u", token) is not None  # an earlier window still reads it
    assert public_view(pg.store.get(first["id"], "u"))["status"] == "opened"
    assert (tmp_path / first["blob_key"]).exists()
    assert [r["id"] for r in pg.store.list("u", query="T")] == [second["id"], first["id"]]

    pg.store.set_state(second["id"], "u", "trash")
    with pg.store.engine.begin() as conn:
        conn.execute(update(artifacts).where(artifacts.c.id == second["id"]).values(
            trashed_at=datetime.now(timezone.utc) - timedelta(days=31)))
    assert pg.sweep(30)["purged"] == 1
    assert not (tmp_path / second["blob_key"]).exists()
    assert [row["id"] for row in pg.store.list("u", view="all", status="expired")] == [second["id"]]


def test_a_saved_picture_goes_with_its_revision_on_postgres(pg):
    row = _send(pg)
    pg.save_picture(row, "look", b"png", 1)
    assert pg.picture(row, "look") == (b"png", 1)
    pg.revise(row["id"], user_id="u", bot_id="vex", title="t", note=None,
              source=Source(kind="audio", mime="audio/wav", filename=None, data=b"RIFF2"))
    assert pg.picture(row, "look") is None
    pg.save_picture(row, "look", b"late", 0)
    assert pg.picture(row, "look") is None


def test_saves_from_two_devices_at_once_both_land_on_postgres(pg):
    row = _send(pg)
    with ThreadPoolExecutor(8) as pool:
        versions = list(pool.map(lambda n: pg.store.save(row["id"], "u", f"w{n}", [(1, {f"k{n}": str(n)})])[0], range(24)))
    assert sorted(versions) == list(range(1, 25))
    assert pg.store.saved(row["id"]) == (24, {f"k{n}": str(n) for n in range(24)})
