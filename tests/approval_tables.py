"""The approval tables for tests whose database no migration has run on."""

from __future__ import annotations

from sqlmodel import SQLModel

from llm_bawt import system_events
from llm_bawt.approvals.models import (
    ToolApprovalDecision, ToolApprovalPolicy, ToolApprovalPolicyRevision, ToolApprovalRequest,
)
from llm_bawt.approvals.policy_store import ToolApprovalPolicyStore
from llm_bawt.utils.config import Config


def create_approval_tables(engine) -> None:
    SQLModel.metadata.create_all(engine, tables=[model.__table__ for model in (
        ToolApprovalPolicy, ToolApprovalRequest, ToolApprovalPolicyRevision, ToolApprovalDecision)])
    system_events._metadata.create_all(engine)  # the store records an event with each change


def unprepared_approval_store() -> ToolApprovalPolicyStore:
    """A store with no database; assign ``engine`` to give it one it does not prepare."""
    return ToolApprovalPolicyStore(Config(_env_file=None, POSTGRES_PASSWORD=""))


def approval_store(engine) -> ToolApprovalPolicyStore:
    create_approval_tables(engine)
    return ToolApprovalPolicyStore(None, engine=engine)
