"""Approval policy persistence and compilation (tables: revision 0024)."""

from __future__ import annotations
import json
import logging
from typing import Any
from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from .validation import validate_policy
from agent_bridge.approval import PolicyBundle, compute_etag
from sqlmodel import Session, select
from .models import (
    ApprovalStoreUnavailable,
    ToolApprovalDecision,
    ToolApprovalPolicy,
    ToolApprovalPolicyRevision,
    _new_id,
    _utcnow,
)
from ..utils.commit_wake import notify_in_transaction
from ..system_events import SystemEventEmitter
from ..utils.config import Config
from ..utils.database_store import DatabaseStore
from ..utils.schema import SchemaBootstrapGuard

from .mcp_store import McpApprovals
from .request_store import ApprovalRequests
from .defaults import (
    _DEFAULT_POLICIES,
    _STABLE_SHELL_DEFAULT_POLICIES,
    current_default_pattern,
)

# Fields a caller may set on create/update. Anything else is ignored.
_POLICY_WRITABLE = {
    "enabled",
    "backend_scope",
    "tool_name",
    "matcher_type",
    "pattern",
    "field",
    "action",
    "severity",
    "category",
    "approval_prompt",
    "order",
}


logger = logging.getLogger(__name__)


def _default_allow(action: str, policy_id: str | None, outcome: str | None = None) -> bool:
    """TASK-2418: an allow no rule matched is not audited. Matched rules
    (deny, require_approval, explicit allow) and grant uses still are."""
    return action == "allow" and not policy_id and outcome in (None, "allow")


class ToolApprovalPolicyStore(DatabaseStore):
    """Approval policies and the audit log; ``requests`` and ``mcp`` hold the requests."""

    store_label = "Tool approval policies"
    _schema_guard = SchemaBootstrapGuard()

    def __init__(self, config: Config, engine: Any = None):
        """``engine`` overrides credential-derived connection resolution.

        Used by the tenant seeder (and tests), which already owns a connected
        engine and must not re-resolve one from a partial config.
        """
        self.config = config
        self.events: SystemEventEmitter | None = None
        self.requests = ApprovalRequests(self)
        self.mcp = McpApprovals(self)
        self._open(config, engine)

    def _prepare(self) -> None:
        self.events = SystemEventEmitter(self.engine)
        self._upgrade_superseded_once()

    def _upgrade_superseded_once(self) -> None:
        # TASK-3021: seed_defaults only runs at first-run setup, so an existing
        # install needs the starter-rule upgrade applied when the app starts.
        # Once per engine per process; a failure never blocks approvals.
        if not self._schema_guard.run(self.engine, "tool-approval-default-upgrade", lambda conn: None):
            return
        try:
            upgraded = self.upgrade_superseded_defaults()
            if upgraded:
                logger.info("Upgraded %d untouched starter approval rule(s)", upgraded)
        except Exception:
            logger.exception("Starter approval rule upgrade failed; rules unchanged")

    # ---- policy CRUD -------------------------------------------------------

    def list_all(self) -> list[ToolApprovalPolicy]:
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval policy database unavailable")
        with Session(self.engine) as session:
            return list(
                session.exec(
                    select(ToolApprovalPolicy).order_by(
                        ToolApprovalPolicy.order_index, ToolApprovalPolicy.id
                    )
                ).all()
            )

    def get(self, policy_id: str) -> ToolApprovalPolicy | None:
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval policy database unavailable")
        with Session(self.engine) as session:
            return session.get(ToolApprovalPolicy, policy_id)

    def _clean(self, data: dict[str, Any]) -> dict[str, Any]:
        data = dict(data)
        if "order_index" in data:
            if "order" in data and data["order"] != data["order_index"]:
                raise ValueError("order and order_index disagree")
            data["order"] = data.pop("order_index")
        out = {k: v for k, v in data.items() if k in _POLICY_WRITABLE}
        return out

    def create(
        self, data: dict[str, Any], actor: str | None = None
    ) -> ToolApprovalPolicy:
        return self._create_with_id(_new_id(), data, actor=actor)

    def _create_with_id(
        self,
        policy_id: str,
        data: dict[str, Any],
        *,
        actor: str | None = None,
    ) -> ToolApprovalPolicy:
        """Create one policy with a caller-selected stable id.

        Public CRUD still generates opaque ids. Catalog defaults use this seam
        so each seed is independently insert-if-missing and never overwrites an
        operator-edited row on later startups.
        """
        if self.engine is None:
            raise RuntimeError("Tool approval policies DB unavailable")
        clean = validate_policy(self._clean(data))
        now = _utcnow()
        row = ToolApprovalPolicy(
            id=policy_id,
            enabled=bool(clean.get("enabled", True)),
            backend_scope=str(clean.get("backend_scope", "*") or "*"),
            tool_name=str(clean.get("tool_name", "*") or "*"),
            matcher_type=str(clean.get("matcher_type", "always")),
            pattern=str(clean.get("pattern", "") or ""),
            field=str(clean.get("field", "") or ""),
            action=str(clean.get("action", "require_approval")),
            severity=str(clean.get("severity", "medium")),
            category=clean.get("category"),
            approval_prompt=clean.get("approval_prompt"),
            order_index=int(clean.get("order", 100) or 0),
            version=1,
            created_at=now,
            updated_at=now,
            created_by=actor,
            updated_by=actor,
        )
        with Session(self.engine) as session:
            session.add(row)
            self._revision(session, row, "create", actor)
            session.commit()
            session.refresh(row)
            return row

    def update(
        self,
        policy_id: str,
        data: dict[str, Any],
        actor: str | None = None,
        *,
        expect: dict[str, Any] | None = None,
    ) -> ToolApprovalPolicy | None:
        """Update one policy; with ``expect``, only while the locked row still
        holds those column values (a compare-and-set for unattended writers)."""
        if self.engine is None:
            raise RuntimeError("Tool approval policies DB unavailable")
        clean = self._clean(data)
        with Session(self.engine) as session:
            row = session.exec(
                select(ToolApprovalPolicy)
                .where(ToolApprovalPolicy.id == policy_id)
                .with_for_update()
            ).first()
            if row is None:
                return None
            if expect and any(getattr(row, k) != v for k, v in expect.items()):
                return None
            self._revision(session, row, "baseline", row.updated_by)
            clean = validate_policy({**row.to_api(), **clean})
            if "enabled" in clean:
                row.enabled = bool(clean["enabled"])
            if "backend_scope" in clean:
                row.backend_scope = str(clean["backend_scope"] or "*")
            if "tool_name" in clean:
                row.tool_name = str(clean["tool_name"] or "*")
            if "matcher_type" in clean:
                row.matcher_type = str(clean["matcher_type"])
            if "pattern" in clean:
                row.pattern = str(clean["pattern"] or "")
            if "field" in clean:
                row.field = str(clean["field"] or "")
            if "action" in clean:
                row.action = str(clean["action"])
            if "severity" in clean:
                row.severity = str(clean["severity"])
            if "category" in clean:
                row.category = clean["category"]
            if "approval_prompt" in clean:
                row.approval_prompt = clean["approval_prompt"]
            if "order" in clean:
                row.order_index = int(clean["order"] or 0)
            row.version += 1
            row.updated_at = _utcnow()
            row.updated_by = actor
            self._revision(session, row, "update", actor)
            session.add(row)
            session.commit()
            session.refresh(row)
            return row

    def delete(self, policy_id: str) -> bool:
        if self.engine is None:
            raise RuntimeError("Tool approval policies DB unavailable")
        with Session(self.engine) as session:
            row = session.exec(
                select(ToolApprovalPolicy)
                .where(ToolApprovalPolicy.id == policy_id)
                .with_for_update()
            ).first()
            if row is None:
                return False
            self._revision(session, row, "baseline", row.updated_by)
            row.version += 1
            self._revision(session, row, "delete", None)
            session.delete(row)
            session.commit()
            return True

    # ---- bundle compilation ------------------------------------------------

    def compile_bundle(self) -> PolicyBundle:
        """Compile all rows into the versioned bundle a bridge consumes."""
        try:
            policies = [row.to_policy() for row in self.list_all()]
        except SQLAlchemyError as exc:
            raise ApprovalStoreUnavailable(
                "Approval policy database unavailable"
            ) from exc
        etag = compute_etag(1, policies)
        return PolicyBundle(version=1, etag=etag, policies=policies)

    # ---- seeding -----------------------------------------------------------

    def seed_defaults(self) -> int:
        """Insert missing starter policies without overwriting operator edits.

        The legacy Bash rules retain their original whole-table-empty bootstrap
        behavior to avoid duplicating random-id seeds in existing databases.
        Stable shell rules use stable ids and are inserted independently, so a
        newly introduced default appears on upgrade while an existing (possibly
        operator-edited or disabled) row is preserved byte-for-byte.
        """
        if self.engine is None:
            raise RuntimeError("Tool approval policies DB unavailable")
        seeded = 0
        with Session(self.engine) as session:
            has_revisions = session.exec(select(ToolApprovalPolicyRevision.id).limit(1)).first() is not None
        # Random-id legacy defaults must not resurrect a deliberately emptied
        # policy set. Pre-revision databases retain their one-time bootstrap.
        if not self.list_all() and not has_revisions:
            for default in _DEFAULT_POLICIES:
                self.create(default, actor="seed")
                seeded += 1
        for default in _STABLE_SHELL_DEFAULT_POLICIES:
            policy_id = str(default["id"])
            if self.get(policy_id) is not None or self.list_revisions(policy_id):
                continue
            payload = {key: value for key, value in default.items() if key != "id"}
            self._create_with_id(policy_id, payload, actor="seed")
            seeded += 1
        return seeded + self.upgrade_superseded_defaults()

    def upgrade_superseded_defaults(self) -> int:
        """Move untouched starter rows off a superseded default pattern."""
        if self.engine is None:
            return 0
        upgraded = 0
        # A starter row the seed wrote and nobody has touched since (same
        # superseded pattern, created and last updated by the seed) inherits the
        # current default. Anything an operator created or edited, even just
        # toggled, is their rule and stays as it is. The compare-and-set loses
        # cleanly to an edit that lands between the read and the write.
        for row in self.list_all():
            replacement = current_default_pattern(row.id, row.category, row.pattern)
            if (
                replacement
                and row.tool_name == "Bash"
                and row.matcher_type == "regex"
                and row.created_by == "seed"
                and row.updated_by == "seed"
            ):
                expect = {"pattern": row.pattern, "version": row.version, "updated_by": "seed"}
                if self.update(row.id, {"pattern": replacement}, actor="seed", expect=expect):
                    upgraded += 1
        return upgraded

    def _revision(self, session, row, change, actor):
        # Every policy create/update/delete records a revision here; the commit
        # notify lets open approval pages refresh (TASK-2109 state watcher).
        notify_in_transaction(session.connection())
        key = f"{row.id}:{row.version}"
        if session.get(ToolApprovalPolicyRevision, key) is None:
            session.add(
                ToolApprovalPolicyRevision(
                    id=key,
                    policy_id=row.id,
                    version=row.version,
                    change=change,
                    actor=actor,
                    snapshot_json=json.dumps(row.to_api(), sort_keys=True),
                )
            )

    def list_revisions(self, policy_id):
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval policy database unavailable")
        with Session(self.engine) as session:
            return list(
                session.exec(
                    select(ToolApprovalPolicyRevision)
                    .where(ToolApprovalPolicyRevision.policy_id == policy_id)
                    .order_by(ToolApprovalPolicyRevision.version.desc())
                ).all()
            )

    def page_revisions(self, policy_id, *, limit=50, offset=0):
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval policy database unavailable")
        limit, offset = min(max(limit, 1), 200), max(offset, 0)
        predicate = ToolApprovalPolicyRevision.policy_id == policy_id
        with Session(self.engine) as session:
            total = session.exec(
                select(func.count())
                .select_from(ToolApprovalPolicyRevision)
                .where(predicate)
            ).one()
            rows = list(
                session.exec(
                    select(ToolApprovalPolicyRevision)
                    .where(predicate)
                    .order_by(ToolApprovalPolicyRevision.version.desc())
                    .offset(offset)
                    .limit(limit)
                ).all()
            )
            return rows, total

    def record_bridge_decision(
        self, event, *, bot_id=None, user_id=None, session_id=None, turn_id=None
    ):
        """Commit a redacted run event, idempotent across replay of that event.

        No current-bundle lookup: record the version actually evaluated, whose
        immutable snapshot is available from the policy revision endpoint.
        Errors propagate to the app consumer's bounded best-effort retry loop.
        """
        from hashlib import sha256
        from agent_bridge.approval_audit import audit_subject

        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval policy database unavailable")
        meta = event.raw
        if meta.get("action") not in ("allow", "deny", "require_approval"):
            raise ValueError("Invalid bridge audit action")
        if _default_allow(meta["action"], meta.get("policy_id"), meta.get("outcome")):
            return
        key = sha256(
            f"bridge-decision:{event.run_id}:{event.event_id}".encode()
        ).hexdigest()
        with Session(self.engine) as session:
            if session.get(ToolApprovalDecision, key) is not None:
                return
            session.add(
                ToolApprovalDecision(
                    id=key,
                    created_at=event.timestamp,
                    backend=event.provider or "claude-code",
                    tool_name=event.tool_name or "",
                    action=meta["action"],
                    outcome=meta.get("outcome"),
                    severity=meta.get("severity") or "medium",
                    subject=audit_subject(meta.get("subject") or ""),
                    policy_id=meta.get("policy_id"),
                    policy_version=meta.get("policy_version"),
                    bundle_etag=meta.get("bundle_etag") or "",
                    invocation_hash=meta.get("invocation_hash") or "",
                    source="bridge",
                    bot_id=bot_id,
                    user_id=user_id,
                    turn_id=turn_id,
                    session_key=event.session_key,
                    session_id=session_id,
                    request_id=event.run_id,
                    tool_use_id=event.tool_use_id,
                )
            )
            session.commit()

    def record_decision(
        self,
        *,
        decision,
        bundle,
        backend,
        tool_name,
        invocation_hash,
        bot_id=None,
        user_id=None,
        turn_id=None,
        source="mcp",
    ):
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval policy database unavailable")
        from agent_bridge.approval_audit import audit_subject

        policy = decision.policy
        if _default_allow(decision.action.value, policy.id if policy else None):
            return
        row = ToolApprovalDecision(
            backend=backend,
            tool_name=tool_name,
            action=decision.action.value,
            severity=decision.severity.value,
            subject=audit_subject(decision.subject),
            policy_id=policy.id if policy else None,
            policy_version=policy.version if policy else None,
            policy_snapshot_json=json.dumps(policy.to_dict(), sort_keys=True)
            if policy
            else None,
            bundle_etag=bundle.etag,
            invocation_hash=invocation_hash,
            bot_id=bot_id,
            user_id=user_id,
            turn_id=turn_id,
            source=source,
        )
        with Session(self.engine) as session:
            session.add(row)
            session.commit()

    def list_decisions(self, *, limit=50, offset=0, user_id=None):
        """Newest first with the total; ``user_id`` keeps that person's."""
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval policy database unavailable")
        limit, offset = min(max(limit, 1), 200), max(offset, 0)
        theirs = [ToolApprovalDecision.user_id == user_id] if user_id is not None else []
        with Session(self.engine) as session:
            total = session.exec(
                select(func.count()).select_from(ToolApprovalDecision).where(*theirs)
            ).one()
            rows = list(
                session.exec(
                    select(ToolApprovalDecision)
                    .where(*theirs)
                    .order_by(
                        ToolApprovalDecision.created_at.desc(), ToolApprovalDecision.id
                    )
                    .offset(offset)
                    .limit(limit)
                ).all()
            )
            return rows, total
