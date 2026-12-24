"""Fail-closed positive policy, using synthetic identities only."""
from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock

import pytest

from llm_bawt.bot_access import BotAccessError, BotPolicyResolver, TrustedCaller
from llm_bawt.memory.postgresql import PARENT_TABLES, partition_name
from llm_bawt.utils.bot_partition import MAX_BOT_SLUG


ROWS = [
    {"slug": "public-fixture", "include_in_global_search": True},
    {"slug": "second_public", "include_in_global_search": True},
    {"slug": "private_fixture", "include_in_global_search": False},
    {"slug": "other_private", "include_in_global_search": False},
]


def resolver(rows=ROWS):
    engine = MagicMock()
    connection = engine.connect.return_value.__enter__.return_value
    connection.execute.return_value.mappings.return_value = rows
    policy = BotPolicyResolver(engine)
    try:
        compiled = policy._compile(rows, None)
        policy.snapshot.install(compiled, 1, float("inf"), policy.snapshot.generation())
    except BotAccessError:
        policy.snapshot.invalidate("snapshot_validation")
    return policy


def caller(bot="private_fixture", user="user_a", **kwargs):
    return TrustedCaller(bot, user, "service", **kwargs)


def test_protected_aggregate_is_public_union_strict_self():
    access = resolver().resolve_sync(caller())
    scope = access.aggregate_scope(require_user=True)
    assert [(p.bot_id, p.partition, p.authority) for p in scope.partitions] == [
        ("private_fixture", "private_fixture", "caller"),
        ("public-fixture", "publicfixture", "global"),
        ("second_public", "second_public", "global"),
    ]
    assert scope.public_authors == {"public-fixture", "second_public"}
    assert scope.user_id == "user_a"
    assert access.require_target("PRIVATE_FIXTURE") == "private_fixture"
    with pytest.raises(BotAccessError, match="^access_denied$"):
        access.require_target("other_private")
    assert len(access.aggregate_scope("private_fixture").partitions) == 1


@pytest.mark.parametrize("identity", [None, caller("public-fixture")])
def test_public_and_anonymous_never_reach_private(identity):
    access = resolver().resolve_sync(identity)
    assert {p.bot_id for p in access.aggregate_scope().partitions} == {
        "public-fixture", "second_public",
    }
    for target in ["private_fixture", "missing", "", None]:
        with pytest.raises(BotAccessError, match="^access_denied$"):
            access.require_target(target)
    assert access.require_target(" PUBLIC-FIXTURE ") == "public-fixture"


@pytest.mark.parametrize("identity", [None, caller(user=None)])
def test_provenance_requires_a_trusted_user(identity):
    with pytest.raises(BotAccessError, match="^caller_unavailable$"):
        resolver().resolve_sync(identity).aggregate_scope(require_user=True)


LIMIT = MAX_BOT_SLUG


@pytest.mark.parametrize("saved,denied", [
    # Over the limit by one: only that bot.
    ([("a" * LIMIT, True), ("b" * (LIMIT + 1), True)], {"b" * (LIMIT + 1)}),
    # A private bot sharing a storage name with a public one: both.
    ([("shared-name", True), ("sharedname", False)], {"shared-name", "sharedname"}),
    # PostgreSQL would cut the long one's table name down to the other's: both.
    ([("c" * LIMIT, False), ("c" * (LIMIT + 5), True)], {"c" * LIMIT, "c" * (LIMIT + 5)}),
])
def test_a_bad_saved_bot_is_denied_alone_and_never_exposed(saved, denied, caplog):
    from llm_bawt.bot_access.refresh import PolicyRefresher

    rows = ROWS + [{"slug": slug, "include_in_global_search": flag, "tags": ["external"]}
                   for slug, flag in saved]
    policy = resolver(rows)
    assert PolicyRefresher(policy.engine).refresh()
    # Everyone else keeps working, private bots stay private.
    healthy = {slug for slug, _ in saved} - denied
    for identity in (None, caller("public-fixture"), caller()):
        access = policy.resolve_sync(identity)
        scope = access.aggregate_scope()
        own = {identity.bot_id} if identity else set()
        assert {p.bot_id for p in scope.partitions} == {"public-fixture", "second_public"} | healthy | own
        assert scope.public_authors == {"public-fixture", "second_public"} | healthy
        assert not denied & (set(access.partitions) | access.searchable_bots | access.readable_bots)
        assert denied <= access.private_bots
        for bot in denied:
            for attempt in (access.require_target, access.aggregate_scope):
                with pytest.raises(BotAccessError, match="^access_denied$"):
                    attempt(bot)
            assert access.has_tag(bot, "private") and not access.has_tag(bot, "external")
    for bot in denied:
        with pytest.raises(BotAccessError, match="^caller_unavailable$"):
            policy.resolve_sync(caller(bot))
        assert any(repr(bot) in message and "storage name" in message for message in caplog.messages)


def test_the_limit_is_what_postgres_can_name():
    names = [partition_name(parent, "a" * LIMIT) for parent in PARENT_TABLES]
    assert max(map(len, names)) == 63


@pytest.mark.parametrize("rows", [[], ROWS * 65, ROWS + [ROWS[0]],
] +[[{"slug": "public-fixture", "include_in_global_search": value}]
     for value in [None, 0, 1, "false", "true", {}]]
  + [[{"slug": slug, "include_in_global_search": True}]
     for slug in [None, "", " PUBLIC ", "PUBLIC", "bad\x00slug"]])
def test_invalid_policy_never_becomes_a_public_default(rows):
    with pytest.raises(BotAccessError, match="^policy_unavailable$"):
        resolver(rows).resolve_sync()


@pytest.mark.parametrize("identity", [caller("missing"), caller(" PUBLIC "),
    caller(user=""), caller(expires_at=1), caller(expires_at=float("nan")),
    TrustedCaller("private_fixture", None, "turn"),
])
def test_unknown_malformed_or_expired_caller_fails(identity):
    with pytest.raises(BotAccessError, match="^caller_unavailable$"):
        resolver().resolve_sync(identity)


def test_policy_and_principal_are_immutable():
    access = resolver().resolve_sync(caller())
    with pytest.raises(TypeError):
        access.partitions["other_private"] = "publicfixture"
    with pytest.raises(FrozenInstanceError):
        access.caller.bot_id = "other_private"


@pytest.mark.asyncio
async def test_background_refresh_no_stale_fallback_and_database_error_is_sanitized():
    from llm_bawt.bot_access.refresh import PolicyRefresher

    policy = resolver()
    refresher = PolicyRefresher(policy.engine)
    assert refresher.refresh()
    first = await policy.resolve()
    assert first.require_target("public-fixture") == "public-fixture"
    conn = policy.engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.mappings.return_value = [
        dict(row, include_in_global_search=False) for row in ROWS
    ]
    assert refresher.refresh()
    second = await policy.resolve()
    with pytest.raises(BotAccessError, match="^access_denied$"):
        second.require_target("public-fixture")
    policy.engine.connect.side_effect = RuntimeError("sensitive backend detail")
    assert not refresher.refresh()
    with pytest.raises(BotAccessError, match="^policy_unavailable$") as failure:
        await policy.resolve()
    assert failure.value.__cause__ is None
    assert policy.engine.connect.call_count == 3
