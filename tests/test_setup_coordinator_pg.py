"""When an install still needs its first coordinator (TASK-4069)."""
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.runtime_settings import BotProfileStore, RuntimeSettingsStore
from llm_bawt.seeding.setup_role_dependencies import install_missing_roles
from llm_bawt.service.routes.setup import _record_first_default_bot, _write_first_bot_settings
from llm_bawt.service.setup_coordinator import SetupCoordinators, read_coordinators

pytestmark = pytest.mark.integration


def test_only_an_install_without_coordinator_or_default_needs_one(private_app_pg):
    profiles, settings = BotProfileStore(private_app_pg), RuntimeSettingsStore(private_app_pg)

    def save(slug, tags):
        profiles.upsert({"slug": slug, "name": slug, "system_prompt": "Be helpful", "bot_type": "chat",
                         "tags": tags, "tags_assigned_by": "tester"})

    fresh = read_coordinators(private_app_pg)
    assert (fresh.required, fresh.bots) == (True, ())
    assert "coordinator" in fresh.roles and "coder" not in fresh.roles

    # A default that names no saved bot (preconfigured, or its bot is gone) doesn't end it.
    settings.set_value("global", "*", "default_bot", "ada")
    assert read_coordinators(private_app_pg).required

    # Neither does another bot alone; a default that is a saved bot (an existing install) does.
    settings.delete_value("global", "*", "default_bot")
    save("ada", [])
    assert read_coordinators(private_app_pg).required
    settings.set_value("global", "*", "default_bot", "ada")
    assert not read_coordinators(private_app_pg).required
    settings.delete_value("global", "*", "default_bot")

    # Any role with the capability makes a coordinator, whatever it is called.
    with profiles.engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO bot_tag_catalog (slug, name, description, kind, capabilities)
            VALUES ('captain', 'Captain', '', 'role', '["coordinate"]')
        """))
    save("bea", ["captain"])
    team = read_coordinators(private_app_pg)
    assert (team.required, team.bots) == (False, ("bea",)) and "captain" in team.roles


@pytest.mark.parametrize("env", [False, True])
def test_a_default_naming_no_bot_gives_way_to_the_first_bot(private_app_pg, env):
    """Both writers (custom bot, presets) replace it and keep one that names a bot."""
    profiles, settings = BotProfileStore(private_app_pg), RuntimeSettingsStore(private_app_pg)
    config = private_app_pg.model_copy(update={"DEFAULT_BOT": "gone"}) if env else private_app_pg

    def custom(slug):
        with profiles.engine.begin() as conn:
            _write_first_bot_settings(conn, config, slug, {})

    with profiles.engine.begin() as conn:
        conn.execute(text("DELETE FROM bot_profiles"))
    for slug in ("cleo", "dora"):
        profiles.upsert({"slug": slug, "name": slug, "system_prompt": "Be helpful", "bot_type": "chat"})
    for write in (custom, lambda slug: _record_first_default_bot(SimpleNamespace(config=config), slug)):
        settings.set_value("global", "*", "default_bot", "gone")
        assert read_coordinators(config).required
        write("cleo")
        assert settings.get_scope_settings("global", "*")["default_bot"] == "cleo"
        if not env:
            write("dora")
            assert settings.get_scope_settings("global", "*")["default_bot"] == "cleo"


def test_custom_bot_role_is_created_when_the_install_has_none(private_app_pg):
    profiles = BotProfileStore(private_app_pg)
    role, missing = SetupCoordinators(required=True).custom_bot_role()
    with profiles.engine.begin() as conn:
        conn.execute(text("DELETE FROM bot_tag_catalog WHERE slug = :role"), {"role": role})
        install_missing_roles(conn, missing)
    assert role in read_coordinators(private_app_pg).local_roles
