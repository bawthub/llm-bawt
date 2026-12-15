"""Every ops model column must reach stamped databases through Alembic.

Databases stamped past 0002_ops_store skip the runtime ``_migrate_add_columns``
path, so a column added to ``OpsJob``/``OpsOperation`` after 0002 needs its own
revision (0008_test_run_pin, 0012_ops_job_progress). TASK-3262 shipped
``progress_json`` without one and every ops read failed after the restart.
This offline check reads source only, so it runs in the unit gate.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Columns that existed when 0002_ops_store first created these tables. Never
# extend these sets: a new column goes in a migration file instead.
AT_0002 = {
    "OpsOperation": {
        "approval_prompt_prefix", "approval_required", "args_defaults_json", "args_schema_json",
        "category", "command_script", "created_at", "created_by", "description", "enabled",
        "execution_mode", "execution_tag", "executor_kind", "id", "max_concurrent",
        "max_output_bytes", "notify_bell", "quiesce_enabled", "quiesce_scope_json",
        "quiesce_timeout_seconds", "risk_level", "run_as_user", "script_hash", "slug",
        "soft_deleted_at", "start_delay_seconds", "target_host", "timeout_seconds", "title",
        "updated_at", "updated_by", "version", "working_directory",
    },
    "OpsJob": {
        "approval_request_id", "args_json", "caller_actor", "caller_backend", "caller_bot_id",
        "caller_session_key", "caller_turn_id", "caller_user_id", "dispatched_at",
        "display_args_json", "error_text", "exit_code", "finished_at", "host_unit_name", "id",
        "idempotency_key", "invocation_snapshot_json", "last_reconcile_at", "log_file_path",
        "operation_script_hash", "operation_slug", "operation_version", "output_tail",
        "quiesce_deadline_at", "quiesce_driver_id", "quiesce_driver_lease_expires_at",
        "quiesce_fence_json", "quiesce_gate_id", "quiesce_json", "receipt_callback_delivery_id",
        "receipt_callback_json", "request_payload_json", "retry_count", "sequence_json",
        "started_at", "state", "status_file_path", "submitted_at", "worker_slot_at",
    },
}


def _model_columns() -> dict[str, set[str]]:
    tree = ast.parse((ROOT / "src/llm_bawt/ops/models.py").read_text())
    return {
        node.name: {s.target.id for s in node.body
                    if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in AT_0002
    }


def test_new_ops_columns_have_an_alembic_revision():
    later = "".join(
        p.read_text() for p in sorted((ROOT / "migrations/versions").glob("*.py"))
        if p.name > "0002_ops_store.py"
    )
    models = _model_columns()
    assert set(models) == set(AT_0002)
    missing = {
        name: sorted(c for c in cols - AT_0002[name] if c not in later)
        for name, cols in models.items()
    }
    assert not any(missing.values()), (
        f"ops model columns with no Alembic revision after 0002: {missing}; "
        "stamped databases will never get them"
    )
