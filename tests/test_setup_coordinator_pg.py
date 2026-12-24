"""When an install still needs its first coordinator (TASK-4069)."""
import pytest
from sqlalchemy import text

from llm_bawt.runtime_settings import BotProfileStore, RuntimeSettingsStore
from llm_bawt.seeding.setup_role_dependencies import install_missing_roles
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

    # Another bot alone doesn't end it; a saved default (an existing install) does.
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


def test_custom_bot_role_is_created_when_the_install_has_none(private_app_pg):
    profiles = BotProfileStore(private_app_pg)
    role, missing = SetupCoordinators(required=True).custom_bot_role()
    with profiles.engine.begin() as conn:
        conn.execute(text("DELETE FROM bot_tag_catalog WHERE slug = :role"), {"role": role})
        install_missing_roles(conn, missing)
    assert role in read_coordinators(private_app_pg).local_roles
