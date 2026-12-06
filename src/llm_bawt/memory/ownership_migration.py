"""Explicit, one-bot history ownership activation for a maintenance window.

An activated bot's message reads (search and stats fallbacks) stay in the
caller's own sessions. Activation never infers an owner for existing bots and
takes writer-excluding table locks. Callers own the transaction.
"""
from __future__ import annotations

import json

from sqlalchemy import text

from llm_bawt.memory.message_store import FORGOTTEN_PARENT
from llm_bawt.utils.bot_partition import sanitize_table_name as _sanitize_table_name

ACTIVATIONS = "memory_ownership_activations"


def ensure_schema(conn) -> None:
    """Create the activation marker table; no data scan or backfill."""
    ensure_activation_schema(conn)


def ensure_activation_schema(conn) -> None:
    """Profile creation can precede provisioning the message parents."""
    conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS {ACTIVATIONS} (
            bot_id TEXT PRIMARY KEY,
            mode TEXT NOT NULL CHECK (mode IN ('new', 'inferred', 'attested', 'mark_only')),
            owner_user_id TEXT,
            actor_id TEXT NOT NULL,
            activated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            counts JSONB NOT NULL DEFAULT '{{}}'::jsonb
        )
    """))


def mark_new_bot(conn, bot_id: str) -> None:
    """Mark new profiles, never rediscovered/recreated historical identities.

    Seed/import may recreate a missing profile without the HTTP create checks.
    Keep those old rows unmarked; only explicit migration may interpret them.
    """
    from llm_bawt.bot_slug_aliases import storage_id_reserved
    from llm_bawt.utils.bot_partition import lock_bot_storage

    partition = _sanitize_table_name(bot_id)
    lock_bot_storage(conn, partition)
    if storage_id_reserved(conn, partition):
        raise ValueError("bot storage identity is reserved by a retired alias")
    for table, column in (("bot_profiles", "slug"), ("sessions", "bot_id"),
                          ("bot_profile_changes", "bot_slug")):
        if conn.execute(text("SELECT to_regclass(:table)"), {"table": table}).scalar():
            collision = conn.execute(text(f"""
                SELECT 1 FROM {table} WHERE {column}<>:bot AND
                    COALESCE(NULLIF(regexp_replace(lower({column}), '[^a-z0-9_]', '', 'g'), ''), 'default')=:partition
                LIMIT 1
            """), {"bot": bot_id, "partition": partition}).first()
            if collision:
                return  # A new alias/profile must not activate an old partition.
    for table, column, identity in (
        ("messages", "bot_id", partition),
        (FORGOTTEN_PARENT, "bot_id", partition),
        ("sessions", "bot_id", bot_id),
        ("bot_profile_changes", "bot_slug", bot_id),
    ):
        if conn.execute(text("SELECT to_regclass(:table)"), {"table": table}).scalar():
            if conn.execute(text(f"SELECT 1 FROM {table} WHERE {column}=:identity LIMIT 1"),
                            {"identity": identity}).first():
                return
    conn.execute(text(f"""
        INSERT INTO {ACTIVATIONS} (bot_id, mode, actor_id)
        VALUES (:bot, 'new', 'profile-create') ON CONFLICT (bot_id) DO NOTHING
    """), {"bot": partition})


def _identity(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or "*" in value:
        raise ValueError(f"{label} must be one explicit nonblank identity")
    return value


def activate(conn, bot_id: str, *, actor_id: str, attest_user: str | None = None,
             mark_only: bool = False, dry_run: bool = True) -> dict:
    """Inspect or activate one bot. Results contain counts/reasons, never content.

    Legacy or uncertain evidence refuses inference. Explicit mark-only mode
    activates even with uncertain evidence; it never silently replaces failed
    inference. Attestation records one human owner, cannot override another
    proven human owner and is mutually exclusive with mark-only.
    Refusal does not mutate any row. Success is idempotent, including after a
    second user joins: an existing marker is never interpreted again.
    """
    bot_id = _identity(bot_id, "bot_id")
    actor_id = _identity(actor_id, "actor_id")
    if mark_only and attest_user is not None:
        raise ValueError("mark-only and attestation are mutually exclusive")
    if attest_user is not None:
        attest_user = _identity(attest_user, "attest_user")
    partition = _sanitize_table_name(bot_id)
    params = {"bot": bot_id, "partition": partition}
    if conn.execute(text("SHOW transaction_isolation")).scalar_one() != "read committed":
        raise ValueError("activation requires READ COMMITTED for a fresh post-lock evidence snapshot")
    # LOCK without ONLY covers children, including forgotten messages. Holding
    # profiles also prevents an is_service reclassification during inference.
    conn.execute(text(f"""
        LOCK TABLE bot_profiles, entity_profiles, sessions, messages,
                   {FORGOTTEN_PARENT}, {ACTIVATIONS}
        IN SHARE ROW EXCLUSIVE MODE
    """))
    if not conn.execute(text("SELECT 1 FROM bot_profiles WHERE slug=:bot"), params).first():
        return {"status": "refused", "reason": "unknown_bot", "dry_run": dry_run}
    # A partition can outlive a deleted profile; check session identities as
    # well as current profiles before activating that partition.
    aliases = conn.execute(text("""
        SELECT count(*) FROM (
            SELECT slug AS bot FROM bot_profiles UNION SELECT bot_id AS bot FROM sessions
        ) identities WHERE bot<>:bot AND
          COALESCE(NULLIF(regexp_replace(lower(bot), '[^a-z0-9_]', '', 'g'), ''), 'default')=:partition
    """), params).scalar_one()
    if aliases:
        return {"status": "refused", "reason": "storage_identity_collision", "dry_run": dry_run}
    previous = conn.execute(text(f"""
        SELECT mode, counts FROM {ACTIVATIONS} WHERE bot_id=:partition
    """), params).mappings().first()
    if previous:
        return {"status": "already_active", "mode": previous["mode"],
                "counts": previous["counts"], "dry_run": dry_run}

    sessions = conn.execute(text("""
        SELECT s.id, s.user_id,
               COALESCE(s.session_metadata->>'legacy_backfill', 'false') = 'true' AS legacy,
               EXISTS (SELECT 1 FROM entity_profiles p WHERE lower(p.entity_type::text)='user'
                       AND p.entity_id=s.user_id AND NOT p.is_service) AS human,
               EXISTS (SELECT 1 FROM entity_profiles p WHERE lower(p.entity_type::text)='user'
                       AND p.entity_id=s.user_id AND p.is_service) AS service
        FROM sessions s WHERE s.bot_id=:bot
    """), params).mappings().all()
    humans = {s["user_id"] for s in sessions if s["human"] and not s["service"] and not s["legacy"]}
    evidence = conn.execute(text(f"""
        WITH all_messages AS (
            SELECT session_id, role, author_entity_type, author_entity_id
            FROM messages WHERE bot_id=:partition
            UNION ALL
            SELECT session_id, role, author_entity_type, author_entity_id
            FROM {FORGOTTEN_PARENT} WHERE bot_id=:partition
        )
        SELECT count(*) AS messages,
               count(*) FILTER (WHERE s.session_metadata->>'legacy_backfill'='true') AS legacy_messages,
               count(*) FILTER (WHERE s.id IS NULL OR s.bot_id<>:bot) AS unbound_messages,
               count(*) FILTER (WHERE m.role='user' AND
                   (m.author_entity_type IS DISTINCT FROM 'user' OR
                    m.author_entity_id IS DISTINCT FROM s.user_id)) AS unproven_authors
        FROM all_messages m LEFT JOIN sessions s ON s.id=m.session_id
    """), params).mappings().one()
    counts = {key: int(value) for key, value in evidence.items()}
    counts.update(sessions=len(sessions), human_owners=len(humans),
                  service_sessions=sum(bool(s["service"]) for s in sessions),
                  unknown_sessions=sum(not s["human"] and not s["service"] for s in sessions))
    owner = attest_user
    reason = None
    if attest_user is not None:
        human = conn.execute(text("""
            SELECT count(*) = 1 AND bool_and(NOT is_service)
            FROM entity_profiles WHERE lower(entity_type::text)='user' AND entity_id=:user
        """), {"user": attest_user}).scalar()
        if not human:
            reason = "attestation_requires_human_profile"
        elif humans - {attest_user}:
            reason = "other_human_owner"
    elif not mark_only:
        if counts["legacy_messages"]:
            reason = "legacy_evidence_requires_attestation"
        elif counts["service_sessions"] or counts["unknown_sessions"] or counts["unbound_messages"] or counts["unproven_authors"]:
            reason = "unproven_evidence_requires_attestation"
        elif not humans:
            reason = "no_human_evidence_requires_attestation"
        elif len(humans) == 1:
            owner = next(iter(humans))
    if reason:
        return {"status": "refused", "reason": reason, "counts": counts, "dry_run": dry_run}
    mode = "mark_only" if mark_only else ("attested" if attest_user else "inferred")
    if not dry_run:
        conn.execute(text(f"""
            INSERT INTO {ACTIVATIONS} (bot_id, mode, owner_user_id, actor_id, counts)
            VALUES (:partition, :mode, :owner, :actor, CAST(:counts AS jsonb))
        """), {**params, "mode": mode, "owner": owner, "actor": actor_id,
               "counts": json.dumps(counts)})
    return {"status": "would_activate" if dry_run else "activated",
            "mode": mode, "counts": counts, "dry_run": dry_run}


def status(conn) -> dict:
    """Report rollout coverage without dumping bot or user names."""
    return dict(conn.execute(text(f"""
        SELECT count(*) AS bots, count(*) FILTER (WHERE a.bot_id IS NULL) AS unmarked_bots
        FROM bot_profiles b LEFT JOIN {ACTIVATIONS} a
          ON a.bot_id=COALESCE(NULLIF(regexp_replace(lower(b.slug), '[^a-z0-9_]', '', 'g'), ''), 'default')
    """)).mappings().one())
