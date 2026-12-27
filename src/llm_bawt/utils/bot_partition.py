"""Canonical legacy slug-to-partition mapping, without storage dependencies."""
import re
from collections import Counter
from collections.abc import Iterable

# PostgreSQL cuts identifiers at 63 bytes, and a bot's longest table name is
# ``forgotten_messages_p_<partition>``. A longer partition could be cut down to
# another bot's table, so this is the limit for every bot ID.
MAX_BOT_SLUG = 63 - len("forgotten_messages_p_")
# What Setup and bot presets accept for a new bot's ID.
NEW_BOT_SLUG_PATTERN = rf"^[a-z0-9][a-z0-9_-]{{1,{MAX_BOT_SLUG - 1}}}$"


def sanitize_table_name(bot_id: str) -> str:
    """Preserve the storage mapping; :func:`unusable_bot_slugs` finds collisions."""
    sanitized = re.sub(r'[^a-z0-9_]', '', bot_id.lower())
    if not sanitized:
        sanitized = "default"
    return sanitized


def unusable_bot_slugs(slugs: Iterable[str]) -> dict[str, str]:
    """Bots that have no storage name of their own, each with the reason.

    The one rule for both creating a bot and admitting a saved one to the
    access policy. Every bot in a collision is listed: there is no telling
    whose data the shared name holds. Names are compared as PostgreSQL cuts
    them, so an over-long bot also takes out the bot its table would alias.
    """
    partitions = {slug: sanitize_table_name(slug) for slug in slugs}
    owners = Counter(partition[:MAX_BOT_SLUG] for partition in partitions.values())
    problems: dict[str, str] = {}
    for slug, partition in partitions.items():
        if owners[partition[:MAX_BOT_SLUG]] > 1:
            problems[slug] = "its storage name is the same as another bot's"
        elif len(partition) > MAX_BOT_SLUG:
            problems[slug] = f"its storage name is over {MAX_BOT_SLUG} characters"
    return problems


class BotSlugRefused(ValueError):
    """A new bot can't have this ID; the message says what to change."""

    def __init__(self, message: str, status_code: int):
        self.status_code = status_code
        super().__init__(message)


def require_usable_new_slug(conn, slug: str, *, renaming: str | None = None) -> None:
    """Refuse a new bot the access policy would deny. Call under the storage lock.

    An ID another bot is about to be renamed to counts as used; ``renaming`` is
    the bot asking for ``slug`` as its own new ID.

    The message never names the other bot, which may be private.
    """
    from sqlalchemy import text

    if len(slug) > MAX_BOT_SLUG:
        raise BotSlugRefused(f"Bot ID is too long ({len(slug)} characters). "
                             f"Use at most {MAX_BOT_SLUG}.", 422)
    saved = list(conn.execute(text("SELECT slug FROM bot_profiles")).scalars())
    # Create answers for an exact match itself, as the bot already existing.
    others = [] if renaming is None else [bot for bot in saved if bot != renaming]
    if conn.dialect.name == "postgresql":
        others += conn.execute(text(
            "SELECT new_slug FROM bot_renames WHERE status = 'pending' AND old_slug IS DISTINCT FROM :bot "
            "UNION SELECT bawthub_slug FROM bot_renames "
            "WHERE bawthub_slug IS NOT NULL AND old_slug IS DISTINCT FROM :bot"),
            {"bot": renaming}).scalars()
    if slug in others or slug in unusable_bot_slugs([*saved, *others, slug]):
        raise BotSlugRefused(
            f"Bot ID '{slug}' is too close to another bot's: IDs must differ by more than "
            "hyphens and other punctuation. Choose a different ID.", 409)


def storage_id_sql(column: str) -> str:
    """SQL form of :func:`sanitize_table_name` for a trusted column reference."""
    return f"COALESCE(NULLIF(regexp_replace(lower({column}), '[^a-z0-9_]', '', 'g'), ''), 'default')"


def unusable_slugs_sql() -> str:
    """SQL form of :func:`unusable_bot_slugs`: the saved slugs it denies.

    Uncorrelated, so a query computes the set once however many rows it checks.
    """
    storage = storage_id_sql("slug")
    return f"""SELECT slug FROM (
            SELECT slug, length({storage}) AS size,
                   count(*) OVER (PARTITION BY left({storage}, {MAX_BOT_SLUG})) AS owners
            FROM bot_profiles) AS saved WHERE owners > 1 OR size > {MAX_BOT_SLUG}"""


def lock_bot_storage(conn, storage_id: str) -> None:
    """Serialize create/purge of any slugs that share a partition identity."""
    from sqlalchemy import text

    conn.execute(text("SELECT pg_advisory_xact_lock(hashtext('bot-storage'), hashtext(:id))"),
                 {"id": storage_id})
