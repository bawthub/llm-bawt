"""Gate family: the holds on agent turns, who they cover and what was sent about them.

Owns system_gates, gate_members, gate_escalations and ops_resume_notices. A fresh
database gets them complete. On an existing one only what is missing is added, and
the six retired gate_members control-pump columns are dropped where they still exist.

Online only: it inspects the live catalog, so --sql cannot render it.

Revision ID: 0004_gates
Revises: 0003_working_memory
Create Date: 2026-11-19
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import inspect

from llm_bawt.utils.schema import drop_columns, ensure_columns, ensure_relations

revision = "0004_gates"
down_revision = "0003_working_memory"
branch_labels = None
depends_on = None

TABLES = {
    "system_gates": """
        CREATE TABLE system_gates (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            owner_kind VARCHAR(16) NOT NULL CHECK (owner_kind IN ('job','operator')),
            owner_id VARCHAR(128) NOT NULL,
            mode VARCHAR(8) NOT NULL CHECK (mode IN ('hold','deny')),
            scope JSONB NOT NULL,
            reason TEXT,
            allow_actors JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at TIMESTAMPTZ NOT NULL,
            released_at TIMESTAMPTZ
        )
    """,
    "gate_members": """
        CREATE TABLE gate_members (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            gate_id BIGINT NOT NULL REFERENCES system_gates(id),
            bot_id VARCHAR(128) NOT NULL,
            turn_id VARCHAR(128) NOT NULL,
            turn_status VARCHAR(32) NOT NULL,
            disposition VARCHAR(24) NOT NULL
              CHECK (disposition IN ('revoked_unstarted','accepted','running')),
            backend VARCHAR(64),
            agent_session_key VARCHAR(128),
            agent_request_id VARCHAR(128),
            producer_kind VARCHAR(16) NOT NULL DEFAULT 'ordinary',
            producer_id VARCHAR(128),
            producer_claim VARCHAR(128),
            control_state VARCHAR(16) NOT NULL DEFAULT 'pending'
              CHECK (control_state IN ('pending','steering','steered','unsupported',
                                       'not_needed','self','unconfirmed','cancelled')),
            control_error TEXT,
            ack_status VARCHAR(32),
            ack_note TEXT,
            acked_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (gate_id, turn_id)
        )
    """,
    # Every steer let past or pushed through a live gate: one row per
    # (gate, kind, subject) (``gate_steer_escalation``).
    "gate_escalations": """
        CREATE TABLE gate_escalations (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            gate_id BIGINT NOT NULL REFERENCES system_gates(id) ON DELETE CASCADE,
            bot_id VARCHAR(128) NOT NULL,
            kind VARCHAR(32) NOT NULL,
            subject VARCHAR(128) NOT NULL,
            actor VARCHAR(160) NOT NULL,
            turn_id VARCHAR(128),
            outcome TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (gate_id, kind, subject)
        )
    """,
    # What a quiesce job's end sent each bot it held. One row per (job, bot,
    # kind); ``kind='done'`` with bot ``*`` marks the job finished.
    "ops_resume_notices": """
        CREATE TABLE ops_resume_notices (
            job_id VARCHAR(64) NOT NULL,
            bot_id VARCHAR(128) NOT NULL,
            kind VARCHAR(16) NOT NULL CHECK (kind IN ('resume','escalation','done')),
            delivery_id VARCHAR(96),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (job_id, bot_id, kind)
        )
    """,
}

# Columns that came after each table's first release. They start NULL on existing
# rows; the default applies to new ones.
ADDED_COLUMNS = {
    "system_gates": {
        # "In the room" freeze (``GateSpec.admit_user``). NULL reads as false.
        "admit_user": ("BOOLEAN", "false"),
    },
    "gate_members": {
        # When control_state last changed; readers use COALESCE(control_changed_at, created_at).
        "control_changed_at": ("TIMESTAMPTZ", "now()"),
        # The exit evidence when the member's turn row is gone (``stamp_member_exit``).
        "execution_exit": ("JSONB", None),
        # The control-lane delivery that asks this member's pinned run.
        "control_delivery_id": ("VARCHAR(96)", None),
        # The pinned run's steer capabilities, copied with ``agent_request_id``.
        "agent_steer_caps": ("VARCHAR(64)", None),
    },
}

INDEXES = {
    "ix_system_gates_unreleased": "INDEX {} ON system_gates (expires_at) WHERE released_at IS NULL",
    "ix_system_gates_owner": "INDEX {} ON system_gates (owner_id)",
    "ix_gate_members_turn": "INDEX {} ON gate_members (turn_id)",
    "ix_gate_members_control_delivery":
        "INDEX {} ON gate_members (control_delivery_id) WHERE control_delivery_id IS NOT NULL",
}

# The old control pump's claim, lease and retry, replaced by the delivery
# dispatcher and ``control_delivery_id``.
RETIRED_MEMBER_COLUMNS = (
    "control_request_id",
    "control_claim_token",
    "control_lease_expires_at",
    "control_attempts",
    "control_next_attempt_at",
    "control_generation",
)


def create_tables(conn) -> None:
    ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        ensure_columns(conn, table, columns)
    ensure_relations(conn, {name: "CREATE " + target.format(name) for name, target in INDEXES.items()})


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0004_gates inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    create_tables(conn)
    drop_columns(conn, "gate_members", RETIRED_MEMBER_COLUMNS)
    # drop_columns skips when the table is busy. Nothing drops them later, so the
    # upgrade must not commit with any left: fail and roll back, the next start retries.
    left = {c["name"] for c in inspect(conn).get_columns("gate_members")} & set(RETIRED_MEMBER_COLUMNS)
    if left:
        raise RuntimeError(f"0004_gates: retired gate_members columns still present {sorted(left)}; retry the upgrade")


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
