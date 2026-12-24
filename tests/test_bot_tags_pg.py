"""Bot tags against an isolated, networkless PostgreSQL DB (TASK-1329).

BOT_TAGS.md §10.1 (schema/migration), §10.7 (intermediate deploy through the
real upsert), §10.10 (purge race) and §10.11 (the
real ``sql_allowed`` query). Fixture bots only, one private DB per test.
"""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import IntegrityError, OperationalError

from llm_bawt.bot_access import BotAccessError
from tests.bot_policy_helpers import warm_policy_resolver
from llm_bawt.bot_access.policy import TrustedCaller
from llm_bawt.bot_tags import BehaviorTag, BotTags, sql_allowed
from llm_bawt.bot_tags.catalog import STARTER_ROLES
from llm_bawt.bot_tags.vocabulary import BEHAVIOR_TAGS, LEGACY_FLAG_ASSIGNER, MIGRATION_ASSIGNER
from llm_bawt.orphan_partitions import protected_storage_ids, read_protected_slugs
from llm_bawt.runtime_settings import BotProfileStore
from tests.bot_tag_fixtures import PRIVATE_MODES, bots_revision, insert_bot, make_private, tag
from tests.message_schema_fixture import create_ownership_activations
from tests.private_postgres import private_url

pytestmark = pytest.mark.integration

LEGACY = sorted(["private", "no_global_search"])


class Rig:
    def __init__(self, url):
        self.url = url
        self.engines = []
        self.engine = self.connect()
        with self.engine.begin() as conn:
            create_ownership_activations(conn)  # a new profile is marked there

    def connect(self):
        engine = create_engine(self.url)
        self.engines.append(engine)
        return engine

    def store(self, engine=None) -> BotProfileStore:
        """A real store on a NEW engine: each call is an app start."""
        store = BotProfileStore.__new__(BotProfileStore)
        store.config = None
        store.engine = engine or self.connect()
        with store.engine.begin() as conn:
            bots_revision().create_tables(conn)
        store._prepare()
        return store

    def tags(self, slug: str) -> list[str]:
        with self.engine.connect() as conn:
            return list(conn.execute(text(
                "SELECT tag_slug FROM bot_profile_tags WHERE bot_slug=:s ORDER BY tag_slug"
            ), {"s": slug}).scalars())

    def scalar(self, sql: str, **params):
        with self.engine.connect() as conn:
            return conn.execute(text(sql), params).scalar_one()


@pytest.fixture
def legacy_setup(monkeypatch, tmp_path):
    """Exercise a pre-catalog install even when a distribution ships stock Setup."""
    from llm_bawt.seeding import bot_presets

    monkeypatch.setattr(bot_presets, "GENERATED_CATALOG", tmp_path / "setup_catalog.json")


@pytest.fixture
def rig(private_pg, monkeypatch):
    name = f"bot_tags_{uuid.uuid4().hex[:12]}_test"
    monkeypatch.setenv("LLM_BAWT_POSTGRES_DATABASE", name)
    admin = create_engine(private_url(private_pg, "postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.exec_driver_sql(f'CREATE DATABASE "{name}"')
    rig = Rig(private_url(private_pg, name))
    try:
        yield rig
    finally:
        for engine in rig.engines:
            engine.dispose()
        with admin.connect() as conn:
            conn.exec_driver_sql(f'DROP DATABASE "{name}" WITH (FORCE)')
        admin.dispose()


def legacy_profiles(rig, **bots: bool):
    """A pre-TASK-1329 bot_profiles (no tag tables) holding ``bots``."""
    revision = bots_revision()
    with rig.engine.begin() as conn:
        conn.execute(text(revision.TABLES["bot_profiles"]))
        for index in revision.INDEXES["bot_profiles"].values():
            conn.execute(text(index))
        for slug, flag in bots.items():
            insert_bot(conn, slug.replace("_", "-"), include_in_global_search=flag)


# --- §10.1 schema and migration ---------------------------------------------


def test_the_migration_maps_false_to_private_and_quiet_and_true_to_nothing(rig):
    legacy_profiles(rig, fixture_public=True, fixture_private=False)
    rig.store()

    assert rig.tags("fixture-private") == LEGACY
    assert rig.tags("fixture-public") == []
    assert rig.scalar("SELECT count(DISTINCT assigned_by) FROM bot_profile_tags") == 1
    assert rig.scalar("SELECT min(assigned_by) FROM bot_profile_tags") == MIGRATION_ASSIGNER


def test_a_second_bootstrap_issues_no_tag_ddl_or_writes_and_an_untag_survives_it(rig):
    legacy_profiles(rig, fixture_private=False)
    rig.store()
    with rig.engine.begin() as conn:
        conn.exec_driver_sql("DELETE FROM bot_profile_tags WHERE bot_slug='fixture-private'")
        conn.exec_driver_sql("UPDATE bot_profiles SET include_in_global_search=true")
    seen = []
    engine = rig.connect()
    event.listen(engine, "before_cursor_execute", lambda c, cur, sql, *a: seen.append(sql))
    rig.store(engine)

    assert rig.tags("fixture-private") == []
    tag_writes = [s for s in seen if "bot_profile_tags" in s and
                  s.lstrip().upper().startswith(("CREATE", "INSERT", "DELETE", "ALTER"))]
    assert tag_writes == []
    assert not any(s.lstrip().upper().startswith("CREATE") and "bot_tag_catalog" in s for s in seen)


def test_catalog_constraints_refuse_a_referenced_delete_and_a_system_role(rig):
    legacy_profiles(rig, fixture_private=False)
    rig.store()
    with pytest.raises(IntegrityError, match="foreign key"):
        with rig.engine.begin() as conn:
            conn.exec_driver_sql("DELETE FROM bot_tag_catalog WHERE slug='private'")
    with pytest.raises(IntegrityError, match="check constraint"):
        with rig.engine.begin() as conn:
            conn.exec_driver_sql("INSERT INTO bot_tag_catalog (slug, name, kind, system) "
                                 "VALUES ('fixture_role', 'Fixture', 'role', true)")
    with pytest.raises(IntegrityError, match="check constraint"):
        with rig.engine.begin() as conn:
            conn.exec_driver_sql("INSERT INTO bot_profile_tags (bot_slug, tag_slug) "
                                 "VALUES ('Fixture-Upper', 'private')")


def test_seeds_are_idempotent_and_restore_behaviour_rows_from_code(rig, legacy_setup):
    rig.store()
    # A fresh catalog holds the behaviour tags plus the TASK-2127 starter roles.
    assert rig.scalar("SELECT array_agg(slug::text ORDER BY slug) FROM bot_tag_catalog") == sorted(
        [str(t.slug) for t in BEHAVIOR_TAGS] + [r[0] for r in STARTER_ROLES])
    with rig.engine.begin() as conn:
        conn.exec_driver_sql("UPDATE bot_tag_catalog SET name='Wrong', description='edited' "
                             "WHERE slug='private'")
        conn.exec_driver_sql("INSERT INTO bot_tag_catalog (slug, name, description, kind) "
                             "VALUES ('fixture_role', 'Operator role', 'operator text', 'role')")
        conn.exec_driver_sql("INSERT INTO bot_profile_tags (bot_slug, tag_slug, assigned_by) "
                             "VALUES ('fixture_bot', 'fixture_role', 'operator')")
    rig.store()

    assert rig.scalar("SELECT count(*) FROM bot_tag_catalog") == len(BEHAVIOR_TAGS) + len(STARTER_ROLES) + 1
    assert rig.scalar("SELECT name FROM bot_tag_catalog WHERE slug='private'") == "Private"
    # TASK-1362: the opt-in behaviour tag is seeded from code like the others.
    assert rig.scalar("SELECT kind FROM bot_tag_catalog WHERE slug='external' AND system") == "behavior"
    # Roles are operator data: a re-bootstrap leaves the row and its assignment alone.
    assert rig.scalar("SELECT name || '|' || description FROM bot_tag_catalog "
                      "WHERE slug='fixture_role'") == "Operator role|operator text"
    assert rig.scalar("SELECT assigned_by FROM bot_profile_tags "
                      "WHERE bot_slug='fixture_bot' AND tag_slug='fixture_role'") == "operator"


def test_a_schema_with_no_tag_tables_gets_its_own_despite_the_ones_in_public(rig):
    rig.store()
    with rig.engine.begin() as conn:
        conn.exec_driver_sql("INSERT INTO house_retirements VALUES ('h9', 'public-run')")
        conn.exec_driver_sql("CREATE SCHEMA tenant")
    engine = create_engine(rig.url, connect_args={"options": "-csearch_path=tenant,public"})
    rig.engines.append(engine)
    with engine.begin() as conn:
        conn.execute(text(bots_revision().TABLES["bot_profiles"]))
        insert_bot(conn, "fixture-private", include_in_global_search=False)

    rig.store(engine)

    with engine.connect() as conn:
        assert conn.exec_driver_sql("SHOW search_path").scalar() == "tenant,public"
        assert conn.exec_driver_sql("SELECT count(*) FROM tenant.house_retirements").scalar() == 0
        assert set(conn.exec_driver_sql(
            "SELECT tag_slug FROM tenant.bot_profile_tags WHERE bot_slug = 'fixture-private'"
        ).scalars()) == {str(t) for t in LEGACY}
    assert rig.tags("fixture-private") == []


# --- §10.7 the intermediate deploy (S1–S4, legacy writers only) -------------


def private_everywhere(rig, slug: str) -> bool:
    """Private in the resolver, the SQL fragment and the storage set, or in none."""
    access = warm_policy_resolver(rig.engine).resolve_sync(TrustedCaller("fixture-caller", "owner", "turn"))
    try:
        access.require_target(slug)
        readable = True
    except BotAccessError:
        readable = False
    searchable = slug in {p.bot_id for p in access.aggregate_scope().partitions}
    sql, params = sql_allowed("v.bot", [BehaviorTag.PRIVATE])
    with rig.engine.connect() as conn:
        allowed = conn.execute(text(f"SELECT count(*) FROM (VALUES (:slug)) v(bot) WHERE {sql}"),
                               {"slug": slug, **params}).scalar_one() == 1
        stored = slug in read_protected_slugs(conn)
    answers = {not readable, not searchable, not allowed, stored,
               BotTags(rig.engine).has(slug, BehaviorTag.PRIVATE)}
    assert len(answers) == 1, (slug, readable, searchable, allowed, stored)
    return answers.pop()


def upsert(store, slug, **fields):
    return store.upsert({"slug": slug, "name": slug, "system_prompt": "fixture", **fields})


def test_create_false_is_private_everywhere_and_true_is_public(rig):
    store = rig.store()
    upsert(store, "fixture-caller")
    upsert(store, "fixture-private", include_in_global_search=False)
    upsert(store, "fixture-public", include_in_global_search=True)

    assert rig.tags("fixture-private") == LEGACY
    assert private_everywhere(rig, "fixture-private")
    assert rig.tags("fixture-public") == [] and not private_everywhere(rig, "fixture-public")
    assert rig.scalar("SELECT min(assigned_by) FROM bot_profile_tags") == LEGACY_FLAG_ASSIGNER


def test_patching_the_legacy_flag_toggles_private_and_the_stored_column_reflects_it(rig):
    store = rig.store()
    upsert(store, "fixture-caller")
    upsert(store, "fixture-bot")
    upsert(store, "fixture-bot", include_in_global_search=False)
    assert rig.tags("fixture-bot") == LEGACY and private_everywhere(rig, "fixture-bot")

    upsert(store, "fixture-bot", include_in_global_search=True)
    assert rig.tags("fixture-bot") == [] and not private_everywhere(rig, "fixture-bot")
    # GET /v1/bots emits this stored column unchanged.
    assert store.get("fixture-bot").include_in_global_search is True


def test_a_migrated_private_bot_patched_true_becomes_readable(rig):
    legacy_profiles(rig, fixture_caller=True, fixture_private=False)
    store = rig.store()
    assert private_everywhere(rig, "fixture-private")

    upsert(store, "fixture-private", include_in_global_search=True)

    assert rig.tags("fixture-private") == [] and not private_everywhere(rig, "fixture-private")


def test_an_unchanged_re_save_never_touches_tags(rig):
    store = rig.store()
    upsert(store, "fixture-caller")
    upsert(store, "fixture-private", include_in_global_search=False)
    upsert(store, "fixture-quiet")
    with rig.engine.begin() as conn:
        tag(conn, "fixture-quiet", BehaviorTag.NO_GLOBAL_SEARCH)
        # A writer that bypassed the upsert: column false, only the quiet tag.
        conn.exec_driver_sql("UPDATE bot_profiles SET include_in_global_search=false "
                             "WHERE slug='fixture-quiet'")
    before = rig.scalar("SELECT array_agg(bot_slug || ':' || tag_slug || ':' || assigned_at::text "
                        "ORDER BY bot_slug, tag_slug) FROM bot_profile_tags")

    upsert(store, "fixture-private", include_in_global_search=False, description="re-save")
    upsert(store, "fixture-quiet", include_in_global_search=False, description="re-save")
    upsert(store, "fixture-private", description="partial")

    assert rig.scalar("SELECT array_agg(bot_slug || ':' || tag_slug || ':' || assigned_at::text "
                      "ORDER BY bot_slug, tag_slug) FROM bot_profile_tags") == before
    assert rig.tags("fixture-quiet") == ["no_global_search"]
    # The restrictive fallback still makes it private.
    assert private_everywhere(rig, "fixture-quiet")


@pytest.mark.parametrize("mode", ["column", "tag"])
def test_either_private_signal_alone_is_private_everywhere(rig, mode):
    store = rig.store()
    upsert(store, "fixture-caller")
    upsert(store, "fixture-bot")
    with rig.engine.begin() as conn:
        make_private(conn, "fixture-bot", mode)

    assert private_everywhere(rig, "fixture-bot")
    assert store.get("fixture-bot").include_in_global_search is (mode == "tag")


def test_a_re_created_profileless_private_slug_comes_back_private(rig):
    store = rig.store()
    upsert(store, "fixture-caller")
    upsert(store, "fixture-private", include_in_global_search=False)
    assert store.delete("fixture-private")
    with rig.engine.connect() as conn:
        assert "fixtureprivate" in protected_storage_ids(conn)

    upsert(store, "fixture-private", include_in_global_search=True)

    assert store.get("fixture-private").include_in_global_search is False
    assert rig.tags("fixture-private") == LEGACY and private_everywhere(rig, "fixture-private")


def changes_for(rig, slug: str) -> list:
    with rig.engine.connect() as conn:
        return list(conn.execute(text(
            "SELECT changed_by, change_note, changes FROM bot_profile_changes "
            "WHERE bot_slug=:s ORDER BY id"), {"s": slug}).all())


def test_a_profile_delete_drops_its_tags_but_keeps_privacy_for_retained_data(rig):
    """TASK-2044: no "no profile" leftovers, except load-bearing privacy tags."""
    store = rig.store()
    upsert(store, "fixture-public")
    upsert(store, "fixture-private", include_in_global_search=False)
    with rig.engine.begin() as conn:
        tag(conn, "fixture-public", BehaviorTag.INACTIVE)
        tag(conn, "fixture-private", BehaviorTag.INACTIVE)

    assert store.delete("fixture-public") and store.delete("fixture-private")

    assert rig.tags("fixture-public") == []
    assert rig.tags("fixture-private") == LEGACY
    with rig.engine.connect() as conn:
        assert "fixture-private" in read_protected_slugs(conn)
    by, note, changes = changes_for(rig, "fixture-public")[-1]
    assert (by, note) == ("profile-delete", "profile deleted")
    assert changes["tags"] == {"before": ["inactive"], "after": []}
    # A fresh create of the untagged slug is no longer refused.
    store.upsert({"slug": "fixture-public", "name": "x", "system_prompt": "fixture"}, create_only=True)
    assert rig.tags("fixture-public") == []


def test_a_purged_profile_delete_drops_every_tag(rig):
    store = rig.store()
    upsert(store, "fixture-private", include_in_global_search=False)
    with rig.engine.begin() as conn:
        tag(conn, "fixture-private", BehaviorTag.INACTIVE)

    assert store.delete("fixture-private", drop_privacy_tags=True)

    assert rig.tags("fixture-private") == []
    with rig.engine.connect() as conn:
        assert "fixture-private" not in read_protected_slugs(conn)


# --- §10.11 the real sql_allowed query --------------------------------------


@pytest.mark.parametrize("mode", PRIVATE_MODES)
@pytest.mark.parametrize("exclude", [[BehaviorTag.PRIVATE], [BehaviorTag.NO_GLOBAL_SEARCH]])
def test_sql_allowed_excludes_every_private_mode_and_admits_the_public_control(rig, mode, exclude):
    store = rig.store()
    for slug in ("fixture-public", "fixture-private"):
        upsert(store, slug)
    with rig.engine.begin() as conn:
        make_private(conn, "fixture-private", mode)
        conn.exec_driver_sql("CREATE TABLE fixture_rows (bot_id text)")
        conn.exec_driver_sql("INSERT INTO fixture_rows VALUES ('fixture-public'), ('Fixture-Private'), "
                             "('fixture-unknown')")
    sql, params = sql_allowed("r.bot_id", exclude, prefix="fx")
    with rig.engine.connect() as conn:
        admitted = conn.execute(text(f"SELECT r.bot_id FROM fixture_rows r WHERE {sql}"), params).scalars().all()

    assert admitted == ["fixture-public"]


def test_sql_allowed_leaves_out_the_same_unusable_bots_as_the_snapshot(rig):
    saved = ["fixture-public", "fixture-twin", "fixturetwin", "a" * 42, "b" * 42, "b" * 50, "c" * 43]
    legacy_profiles(rig, **{slug: slug != "fixturetwin" for slug in saved})
    rig.store()
    for tag_ in (BehaviorTag.PRIVATE, BehaviorTag.INACTIVE):
        sql, params = sql_allowed("r.slug", [tag_])
        with rig.engine.connect() as conn:
            admitted = set(conn.execute(text(f"SELECT r.slug FROM bot_profiles r WHERE {sql}"), params).scalars())
        admitted &= set(saved)
        assert admitted == {"fixture-public", "a" * 42}
        assert set(BotTags(rig.engine).snapshot().denied) == set(saved) - admitted


def test_sql_allowed_on_inactive_keeps_private_and_unknown_bots(rig):
    store = rig.store()
    for slug in ("fixture-public", "fixture-inactive"):
        upsert(store, slug)
    with rig.engine.begin() as conn:
        tag(conn, "fixture-inactive", BehaviorTag.INACTIVE)
        conn.exec_driver_sql("CREATE TABLE fixture_rows (bot_id text)")
        conn.exec_driver_sql("INSERT INTO fixture_rows VALUES ('fixture-public'), ('fixture-inactive'), "
                             "('fixture-unknown')")
    sql, params = sql_allowed("r.bot_id", [BehaviorTag.INACTIVE])
    with rig.engine.connect() as conn:
        admitted = conn.execute(text(f"SELECT r.bot_id FROM fixture_rows r WHERE {sql} ORDER BY 1"),
                                params).scalars().all()

    assert admitted == ["fixture-public", "fixture-unknown"]


def test_sql_allowed_with_no_tag_table_errors_instead_of_admitting(rig):
    with rig.engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE fixture_rows (bot_id text)")
        conn.exec_driver_sql("INSERT INTO fixture_rows VALUES ('fixture-public')")
    sql, params = sql_allowed("r.bot_id", [BehaviorTag.INACTIVE])
    with pytest.raises(Exception, match="bot_profile_tags"):
        with rig.engine.connect() as conn:
            conn.execute(text(f"SELECT r.bot_id FROM fixture_rows r WHERE {sql}"), params).all()


# --- §10.10 purge race --------------------------------------------------------


@pytest.fixture
def purge(rig, monkeypatch):
    from llm_bawt import runtime_settings
    from llm_bawt.utils import db

    store = rig.store()
    upsert(store, "fixture-public")
    with rig.engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE turn_logs (bot_id text)")
        conn.exec_driver_sql("INSERT INTO turn_logs VALUES ('fixture-public'), ('fixture-orphan'), "
                             "('fixture-gone')")
    monkeypatch.setattr(runtime_settings, "has_database_credentials", lambda config: True)
    monkeypatch.setattr(db, "get_shared_engine", lambda config: rig.engine)
    return lambda **kw: runtime_settings.purge_orphaned_shared_rows(object(), **kw)


def remaining(rig) -> list[str]:
    with rig.engine.connect() as conn:
        return conn.exec_driver_sql("SELECT bot_id FROM turn_logs ORDER BY bot_id").scalars().all()


def test_a_committed_private_assignment_keeps_its_profileless_rows(rig, purge):
    with rig.engine.begin() as conn:
        tag(conn, "fixture-gone", BehaviorTag.PRIVATE)

    result = purge()

    assert result["orphaned_bot_ids"] == ["fixture-orphan"]
    assert remaining(rig) == ["fixture-gone", "fixture-public"]


def test_the_purge_lock_blocks_a_concurrent_assignment_until_commit(rig, purge):
    attempted = False

    def observe(conn, cursor, sql, params, context, many):
        nonlocal attempted
        if not attempted and sql.startswith("SELECT slug FROM bot_profiles"):
            attempted = True

            def assign():
                with rig.engine.begin() as writer:
                    writer.exec_driver_sql("SET LOCAL lock_timeout = '200ms'")
                    tag(writer, "fixture-orphan", BehaviorTag.PRIVATE)

            with ThreadPoolExecutor(max_workers=1) as pool:
                with pytest.raises(OperationalError) as blocked:
                    pool.submit(assign).result(timeout=10)
                assert blocked.value.orig.pgcode == "55P03"

    event.listen(rig.engine, "before_cursor_execute", observe)
    try:
        purge()
    finally:
        event.remove(rig.engine, "before_cursor_execute", observe)
    assert attempted
    # The blocked assignment never committed, so both profile-less slugs go.
    assert remaining(rig) == ["fixture-public"]


def test_an_uncommitted_assignment_makes_the_purge_raise_and_delete_nothing(rig, purge):
    with rig.engine.connect() as holder:
        holder.begin()
        tag(holder, "fixture-orphan", BehaviorTag.PRIVATE)
        with pytest.raises(OperationalError) as conflict:
            purge()
        assert conflict.value.orig.pgcode == "55P03"
        holder.rollback()
    assert remaining(rig) == ["fixture-gone", "fixture-orphan", "fixture-public"]


def test_a_dry_run_takes_no_lock(rig, purge):
    with rig.engine.connect() as holder:
        holder.begin()
        tag(holder, "fixture-gone", BehaviorTag.PRIVATE)
        result = purge(dry_run=True)
        holder.rollback()
    assert set(result["orphaned_bot_ids"]) == {"fixture-gone", "fixture-orphan"}
    assert len(remaining(rig)) == 3


def test_starter_roles_are_insert_only_and_seeded_only_at_creation(rig, legacy_setup):
    rig.store()
    assert rig.scalar("SELECT prompt_key FROM bot_tag_catalog WHERE slug='coder'") == "role.coder"
    assert rig.scalar("SELECT capabilities::text FROM bot_tag_catalog WHERE slug='arbiter'") == \
        '["ship_check", "mediate"]'
    with rig.engine.begin() as conn:
        conn.exec_driver_sql("DELETE FROM bot_tag_catalog WHERE slug='reviewer'")
        conn.exec_driver_sql("UPDATE bot_tag_catalog SET description='mine' WHERE slug='coder'")
    rig.store()
    # Not recreated on a later bootstrap; the operator edit stays.
    assert rig.scalar("SELECT count(*) FROM bot_tag_catalog WHERE slug='reviewer'") == 0
    assert rig.scalar("SELECT description FROM bot_tag_catalog WHERE slug='coder'") == "mine"
    from llm_bawt.bot_tags.catalog import seed_starter_roles
    with rig.engine.begin() as conn:
        conn.exec_driver_sql("UPDATE bot_tag_catalog SET slug='checker', name='REVIEWER' "
                             "WHERE slug='coordinator'")
        # Name clash (case-insensitive) skips reviewer; existing rows are untouched.
        assert seed_starter_roles(conn) == []


def test_untouched_starter_roles_get_their_grants_and_edited_ones_do_not(rig, legacy_setup):
    # TASK-2898: setup once created starter roles with no capabilities.
    rig.store()
    from llm_bawt.bot_tags.catalog import backfill_starter_grants
    with rig.engine.begin() as conn:
        conn.exec_driver_sql("UPDATE bot_tag_catalog SET capabilities='[]'::jsonb, updated_at=created_at "
                             "WHERE slug IN ('coordinator', 'coder', 'reviewer')")
        conn.exec_driver_sql("UPDATE bot_tag_catalog SET description='mine' WHERE slug='coder'")
        conn.exec_driver_sql("UPDATE bot_tag_catalog SET updated_at=created_at + interval '1 minute' "
                             "WHERE slug='reviewer'")
        assert backfill_starter_grants(conn) == ["coordinator"]
        assert backfill_starter_grants(conn) == []
    assert rig.scalar("SELECT capabilities::text FROM bot_tag_catalog WHERE slug='coordinator'") == '["coordinate"]'
    assert rig.scalar("SELECT capabilities::text FROM bot_tag_catalog WHERE slug IN ('coder')") == "[]"
    assert rig.scalar("SELECT capabilities::text FROM bot_tag_catalog WHERE slug='reviewer'") == "[]"
