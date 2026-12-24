"""Every new install starts with a coordinator (TASK-4069).

The coordinator is the bot whose role carries the ``coordinate`` capability; a
bot's name or role name never decides. An install still needs its first one
until it has a coordinator or a default bot, so an existing install is never
given one, while a setup that stopped half way still is. A default counts only
while it names a saved bot.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ..bot_tags.capabilities import COORDINATE
from ..bot_tags.catalog import STARTER_ROLES
from ..bot_tags.grants import capability_holders
from ..bot_tags.store import BotTagStore
from ..seeding.setup_role_dependencies import SetupRole
from ..utils.bot_identity import optional_default_bot_id
from .dependencies import get_bot_profile_store


@dataclass(frozen=True)
class SetupCoordinators:
    """This install's coordinators, and the roles that make a bot one."""

    #: True until the install has a coordinator or a default bot.
    required: bool = False
    bots: tuple[str, ...] = ()
    roles: frozenset[str] = field(default_factory=frozenset)
    #: The subset of ``roles`` already in this install's catalog.
    local_roles: frozenset[str] = field(default_factory=frozenset)

    def custom_bot_role(self) -> tuple[str, tuple[SetupRole, ...]]:
        """The role a custom first bot gets, and the role to create for it, if any."""
        starter = _starter_role()
        if self.local_roles and starter.slug not in self.local_roles:
            return min(self.local_roles), ()
        return starter.slug, () if self.local_roles else (starter,)


def _coordinating(capabilities: Mapping[str, tuple[str, ...]]) -> frozenset[str]:
    return frozenset(slug for slug, caps in capabilities.items() if COORDINATE in caps)


_STARTER = {slug: caps for slug, _name, _description, caps in STARTER_ROLES}


def read_coordinators(config) -> SetupCoordinators:
    profiles = get_bot_profile_store(config)
    engine = profiles.engine
    # A role's local definition wins; shipped starter roles count until created.
    local = BotTagStore(engine).capabilities_by_tag()
    saved = {profile.slug for profile in profiles.list_all()}
    with engine.connect() as conn:
        bots = tuple(b for b in capability_holders(conn, COORDINATE) if b in saved)
    return SetupCoordinators(
        required=not bots and optional_default_bot_id(config) not in saved, bots=bots,
        roles=_coordinating({**_STARTER, **local}), local_roles=_coordinating(local))


def _starter_role() -> SetupRole:
    return next(SetupRole(slug, name, description, None, f"role.{slug}")
                for slug, name, description, caps in STARTER_ROLES if COORDINATE in caps)
