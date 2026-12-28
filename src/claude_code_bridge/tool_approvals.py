"""The bridge's side of approval-gated tools (TASK-291, TASK-292).

The app owns the policies and the decisions. This holds what one bridge process
needs to apply them: the cached policy bundle, and one-shot grants for the calls
it gated itself.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import shlex
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

import httpx

from agent_bridge.approval import (
    ApprovalDecision,
    PolicyAction,
    PolicyBundle,
    evaluate as evaluate_policies,
)
from agent_bridge.bridge_prompts import bridge_prompt
from agent_bridge.events import AgentEventKind
from agent_bridge.shared_tls import shared_tls

logger = logging.getLogger("claude_code_bridge.bridge")


@dataclass
class _PendingApproval:
    """Process-local authority minted only when this bridge gates a real call."""

    grant_key: str
    origin_request_id: str
    expires_at: float
    state: str = "pending"
    grant_expires_at: float = 0.0
    continuation_request_id: str = ""
    # Hook cwd the exact grant key was computed under (TASK-2553). The SDK
    # persists ``cd`` within a turn, so the continuation must start here for
    # the identical re-issue to reproduce the same exact invocation key.
    cwd: str = ""


def hook_deny(reason: str) -> dict:
    """PreToolUse hook output that blocks a tool with a model-visible reason.

    The reason is surfaced to the model as the tool's failure text (verified
    live: the model reports the permissionDecisionReason as the block error).
    """
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def hook_denies(decision: dict | None) -> bool:
    output = (decision or {}).get("hookSpecificOutput") or {}
    return output.get("permissionDecision") == "deny"


class ToolApprovals:
    """Policies and one-shot grants for the tools this bridge runs."""

    def __init__(
        self, *, backend_name: str, app_api_url: str, cwd: str, publish_event: Callable[..., None],
    ) -> None:
        self._backend_name = backend_name
        self._app_api_url = app_api_url
        self._cwd = cwd
        self._publish_event = publish_event
        self.bundle: PolicyBundle | None = None
        self.fetched_at: float = 0.0
        self.ttl: float = float(os.getenv("CLAUDE_CODE_APPROVAL_BUNDLE_TTL", "15"))
        # When the app is unreachable, fail OPEN by default (allow tools) so a
        # transient app blip never halts every agent. Set 1/true to fail CLOSED
        # (deny every tool, gated or not, while the policy fetch is failing).
        self.fail_closed: bool = os.getenv(
            "CLAUDE_CODE_APPROVAL_FAIL_CLOSED", ""
        ).strip().lower() in ("1", "true", "yes")
        # Whether the last bundle fetch reached the app; only fail-closed asks.
        self.fetch_ok: bool = True
        # (session key, approval request id) -> the call gated under it.
        self._requests: dict[tuple[str, str], _PendingApproval] = {}
        self.reload_task: asyncio.Task | None = None

    def listen_for_reloads(self, redis_url: str) -> None:
        """Drop the cached bundle whenever an admin edits a policy (TASK-291)."""
        if self.reload_task is None or self.reload_task.done():
            self.reload_task = asyncio.create_task(self._listen_for_reloads(redis_url))

    async def get_bundle(self) -> PolicyBundle:
        """Return the approval-policy bundle, TTL-cached, fetched from the app.

        Conditional on the cached etag so an unchanged bundle costs one cheap
        round-trip and no re-parse. On any fetch error the cached bundle is
        kept; if there's no cache yet, an empty bundle is returned (no policies
        → default-allow), which is the fail-open posture.
        """
        now = time.monotonic()
        fresh = (
            self.fetched_at > 0
            and (now - self.fetched_at) < self.ttl
        )
        if fresh and self.bundle is not None:
            return self.bundle
        if fresh and not self.fetch_ok:
            # Cold-cache failure: honor the backoff instead of retrying every call.
            return PolicyBundle(version=1, etag="", policies=[])
        if not self._app_api_url:
            self.bundle = self.bundle or PolicyBundle(version=1, etag="", policies=[])
            self.fetched_at = now
            return self.bundle
        try:
            params = {}
            if self.bundle is not None and self.bundle.etag:
                params["etag"] = self.bundle.etag
            async with httpx.AsyncClient(verify=shared_tls(), timeout=5) as client:
                resp = await client.get(
                    f"{self._app_api_url}/v1/tool-approval-policies/bundle", params=params
                )
                resp.raise_for_status()
                data = resp.json()
            self.fetched_at = now
            self.fetch_ok = True
            if data.get("unchanged"):
                return self.bundle  # type: ignore[return-value]
            self.bundle = PolicyBundle.from_dict(data)
            logger.debug(
                "Fetched approval bundle: etag=%s policies=%d",
                self.bundle.etag, len(self.bundle.policies),
            )
            return self.bundle
        except Exception as e:  # noqa: BLE001
            # Keep the last-known bundle; only warn occasionally to avoid spam.
            logger.warning("Approval bundle fetch failed (%s); using cached/empty", e)
            self.fetched_at = now  # back off until next TTL
            self.fetch_ok = False
            return self.bundle or PolicyBundle(version=1, etag="", policies=[])

    def _live_requests(self) -> dict[tuple[str, str], _PendingApproval]:
        """Requests this process gated and may still grant; a restart loses them safely."""
        now = time.monotonic()
        for key, record in list(self._requests.items()):
            if record.expires_at <= now:
                del self._requests[key]
        return self._requests

    def remember(
        self, grant_key: str, session_key: str, approval_request_id: str,
        origin_request_id: str, cwd: str | None = None,
    ) -> None:
        if not all((grant_key, session_key, approval_request_id, origin_request_id)):
            return
        records = self._live_requests()
        key = (session_key, approval_request_id)
        # Never overwrite granted/consumed records on a duplicate hook/event.
        # Bounded memory; saturation denies new grants rather than evicting live
        # replay protection. Expired requests require a freshly gated tool call.
        if key not in records and len(records) < 10000:
            records[key] = _PendingApproval(
                grant_key, origin_request_id, time.monotonic() + 86400,
                cwd=cwd or "",
            )

    def grant(
        self, grant_key: str, ttl_seconds: float, *,
        session_key: str = "", request_id: str = "",
    ) -> bool:
        """Activate the exact original approval request, once, in its session.

        ``request_id`` is the approval/tool-use ID, NOT the continuation turn's
        agent request ID (the existing Redis producer contract). Duplicate
        deliveries never extend expiry or resurrect a consumed grant. Missing
        context, unsolicited grants, and pre-upgrade requests fail closed.
        """
        if not all((grant_key, session_key, request_id)) or not math.isfinite(ttl_seconds):
            return False
        if ttl_seconds <= 0:
            return False
        record = self._live_requests().get((session_key, request_id))
        if record is None or record.state != "pending" or record.grant_key != grant_key:
            return False
        # Same durable identity as approvals.request_store._continuation_id and
        # approval_continuations._continuation_identity. The grant transport
        # carries the approval ID, not an arbitrary future turn's request ID.
        record.continuation_request_id = (
            "req_delivery_approval_approval-cont-"
            + sha256(request_id.encode()).hexdigest()[:32]
        )
        record.state = "granted"
        record.grant_expires_at = min(
            record.expires_at, time.monotonic() + min(ttl_seconds, 600.0),
        )
        logger.info("Approval grant stored: %s session=%s request=%s", grant_key[:12], session_key, request_id)
        return True

    def _consume_relocated(
        self, tool_name: str, tool_input: dict, cwd: str | None, *,
        session_key: str, request_id: str,
    ) -> dict | None:
        """Run an exact Bash re-issue in its approved cwd (TASK-2553).

        The SDK persists ``cd`` within a turn, but the approval continuation
        starts at the bridge base cwd (its resume transcript is keyed by that
        launch cwd), so an identical re-issue can arrive from another folder.
        When the tool input is byte-identical and only the hook cwd differs,
        re-evaluate the policy at the grant's recorded cwd; if that reproduces
        the exact granted key, consume the single grant and return the input
        rewritten to ``cd -- <approved cwd> && <command>``. Nothing else
        changes: other tools, other inputs, other turns and sessions still miss.
        """

        command = tool_input.get("command") if tool_name == "Bash" else None
        if not (isinstance(command, str) and session_key and request_id):
            return None
        now = time.monotonic()
        for (session, _), record in self._live_requests().items():
            if not (session == session_key and record.state == "granted"
                    and record.grant_expires_at > now
                    and record.continuation_request_id == request_id
                    and record.cwd and record.cwd != cwd):
                continue
            if not os.path.isdir(record.cwd):
                # Approved folder is gone: keep the grant, gate as usual.
                return None
            decision = self.decide(tool_name, tool_input, cwd=record.cwd)
            if (decision.action is PolicyAction.REQUIRE_APPROVAL
                    and decision.grant_key == record.grant_key
                    and self.consume(
                        record.grant_key, session_key=session_key, request_id=request_id)):
                # Own line + exit: a failed cd must stop every following line,
                # not just the first `&&` operand of a multiline command.
                return {**tool_input, "command":
                        f"cd -- {shlex.quote(record.cwd)} || exit 1\n{command}"}
        return None

    def consume(
        self, grant_key: str, *, session_key: str = "", request_id: str = "",
    ) -> bool:
        """Consume a grant only in its server-owned continuation request.

        Same session and invocation alone do not authorize an unrelated turn.
        The deterministic continuation ID binds consumption to the approved
        request; client-owned arbitrary turn IDs fail closed until their
        producer supplies this same binding. No global/subject-only fallback.
        """
        if not all((grant_key, session_key, request_id)):
            return False
        now = time.monotonic()
        for (session, _), record in self._live_requests().items():
            if (session == session_key and record.grant_key == grant_key
                    and record.state == "granted" and record.grant_expires_at > now
                    and record.origin_request_id != request_id
                    and record.continuation_request_id == request_id):
                record.state = "consumed"
                return True
        return False

    def decide(
        self, tool_name: str, tool_input: dict, *, cwd: str | None = None,
    ) -> ApprovalDecision:
        """Evaluate matching separately from exact input/cwd authorization."""
        bundle = self.bundle or PolicyBundle(version=1, etag="", policies=[])
        try:
            return evaluate_policies(
                bundle.policies, self._backend_name, tool_name, tool_input,
                cwd=cwd if cwd is not None else self._cwd, exact_invocation=True,
            )
        except (TypeError, ValueError, RecursionError):
            # Do not let an unhashable/non-JSON invocation fall through the
            # generic hook-error default allow or acquire a lossy identity.
            return ApprovalDecision(
                action=PolicyAction.DENY, subject="Invalid tool invocation identity",
            )

    def _emit_decision(
        self, decision, tool_name, tool_use_id, request_id, session_key,
        seq_holder, *, outcome=None,
    ) -> None:
        """Existing Redis event transport only; never wait for app HTTP/DB.

        Best-effort emission, not a durable receipt. App commits received events.
        No arguments, command text, cwd, or capability enters this audit payload.
        """
        from agent_bridge.approval_audit import decision_metadata
        try:
            seq_holder[0] += 1
            self._publish_event(
                request_id, session_key, seq_holder[0],
                kind=AgentEventKind.APPROVAL_DECISION,
                tool_name=tool_name, tool_use_id=tool_use_id,
                extra_raw=decision_metadata(decision, self.bundle, outcome=outcome),
            )
        except Exception:
            logger.warning("Bridge decision audit emission failed request=%s tool_use=%s",
                           request_id, tool_use_id)

    def _emit_required(
        self,
        decision: ApprovalDecision,
        tool_name: str,
        tool_input: dict,
        tool_use_id: str,
        request_id: str,
        session_key: str,
        seq_holder: list[int],
        cwd: str | None = None,
    ) -> None:
        """Publish an APPROVAL_REQUIRED event for a gated tool (TASK-292).

        Single source of truth for the approval-request event payload, used by
        the PreToolUse hook gate (evaluate). Best-effort: a publish failure is logged,
        never raised — the caller still ends the turn with the pending-ack.
        """
        self.remember(
            decision.grant_key, session_key, tool_use_id, request_id,
            cwd=cwd if cwd is not None else self._cwd,
        )
        try:
            seq_holder[0] += 1
            self._publish_event(
                request_id, session_key, seq_holder[0],
                kind=AgentEventKind.APPROVAL_REQUIRED,
                tool_name=tool_name,
                tool_arguments=tool_input if isinstance(tool_input, dict) else {},
                tool_use_id=tool_use_id,
                extra_raw={
                    "policy_id": getattr(decision.policy, "id", None),
                    "severity": decision.severity.value,
                    "category": getattr(decision.policy, "category", None),
                    "subject": decision.subject,
                    "label": decision.label,
                    "prompt": decision.prompt,
                    "grant_key": decision.grant_key,
                    "action": decision.action.value,
                },
            )
        except Exception:
            logger.exception(
                "Failed to publish APPROVAL_REQUIRED for tool_use_id=%s", tool_use_id,
            )

        logger.info(
            "Tool gated (approval required): %s tool_use_id=%s policy=%s — turn ends",
            tool_name, tool_use_id, getattr(decision.policy, "id", "?"),
        )

    def _emit_preapproved(
        self,
        decision: ApprovalDecision,
        tool_name: str,
        tool_use_id: str,
        request_id: str,
        session_key: str,
        seq_holder: list[int],
    ) -> None:
        """Publish a TOOL_PREAPPROVED event for a re-attempt that consumed a grant.

        Single source of truth for the pre-approved marker (TASK-305), emitted
        by the PreToolUse hook gate. The bridge is the
        only place that knows a tool ran because a one-shot grant was consumed —
        the client must not re-derive it. Best-effort: a publish failure is
        logged, never raised — the tool still runs.
        """
        self._emit_decision(
            decision, tool_name, tool_use_id, request_id, session_key,
            seq_holder, outcome="grant_allowed",
        )
        if not tool_use_id:
            return
        try:
            seq_holder[0] += 1
            self._publish_event(
                request_id, session_key, seq_holder[0],
                kind=AgentEventKind.TOOL_PREAPPROVED,
                tool_name=tool_name,
                tool_use_id=tool_use_id,
                extra_raw={
                    "policy_id": getattr(decision.policy, "id", None),
                    "severity": decision.severity.value,
                    "grant_key": decision.grant_key,
                },
            )
        except Exception:
            logger.exception(
                "Failed to publish TOOL_PREAPPROVED for tool_use_id=%s", tool_use_id,
            )

    async def evaluate(
        self,
        tool_name: str,
        tool_input: dict,
        tool_use_id: str,
        request_id: str,
        session_key: str,
        seq_holder: list[int],
        *,
        cwd: str | None = None,
    ) -> dict:
        """Approval gate as a PreToolUse hook decision (TASK-292).

        The live gate under permission_mode="bypassPermissions": the SDK only
        consults PreToolUse hooks (never can_use_tool) for regular tools in that
        mode, so this is the only policy gate. Returns a hook JSON output dict:

          ALLOW            → {} (no decision; tool proceeds normally)
          DENY             → "deny" + block reason
          REQUIRE_APPROVAL → consume a live one-shot grant → {} (allow); else
                             emit APPROVAL_REQUIRED and "deny" with the
                             pending-ack reason so the turn ends cleanly and the
                             user's decision arrives as a continuation turn
                             (same model as TASK-269).
        """
        await self.get_bundle()

        # Fail-closed: app unreachable AND operator chose safety → deny all.
        if self.fail_closed and not self.fetch_ok:
            logger.warning(
                "Approval fail-closed: policies unreachable, denying %s", tool_name
            )
            self._emit_decision(
                ApprovalDecision(action=PolicyAction.DENY, subject=""),
                tool_name, tool_use_id, request_id, session_key, seq_holder,
                outcome="policy_unavailable",
            )
            return hook_deny(
                bridge_prompt("bridge.policy_unavailable")
            )

        decision = self.decide(tool_name, tool_input, cwd=cwd)
        self._emit_decision(
            decision, tool_name, tool_use_id,
            request_id, session_key, seq_holder,
        )

        if decision.action is PolicyAction.ALLOW:
            return {}

        if decision.action is PolicyAction.DENY:
            # Never the subject: the turn may be private (TASK-4030).
            logger.info(
                "Tool DENIED by policy %s: %s request=%s",
                getattr(decision.policy, "id", "?"), tool_name, request_id,
            )
            return hook_deny(
                bridge_prompt("bridge.policy_blocked", action=decision.subject[:200])
            )

        # ---- require_approval ----
        if self.consume(
            decision.grant_key, session_key=session_key, request_id=request_id,
        ):
            logger.info(
                "Tool ALLOWED by prior approval grant: %s request=%s",
                tool_name, request_id,
            )
            # TASK-305: mark this re-attempt as pre-approved (gold/lock card).
            self._emit_preapproved(
                decision, tool_name, (tool_use_id or "").strip(),
                request_id, session_key, seq_holder,
            )
            return {}

        relocated = self._consume_relocated(
            tool_name, tool_input, cwd, session_key=session_key, request_id=request_id,
        )
        if relocated is not None:
            logger.info(
                "Tool ALLOWED by prior approval grant in its approved cwd: %s request=%s",
                tool_name, request_id,
            )
            self._emit_preapproved(
                decision, tool_name, (tool_use_id or "").strip(),
                request_id, session_key, seq_holder,
            )
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "updatedInput": relocated,
                }
            }

        tool_use_id = (tool_use_id or "").strip()
        if not tool_use_id:
            # No id → app can't key a persistent request; defer cleanly anyway.
            logger.warning(
                "Approval-gated %s with no tool_use_id — deferring without persistence",
                tool_name,
            )
            return hook_deny(bridge_prompt("bridge.approval_pending"))

        # The request is saved under this id. A repeat of a call id gated earlier
        # must not land on that request, which may be decided already: only a
        # duplicate hook in the same turn, still undecided, is the same request.
        approval_id = tool_use_id
        earlier = self._live_requests().get((session_key, tool_use_id))
        if earlier is not None and not (
                earlier.state == "pending" and earlier.origin_request_id == request_id):
            approval_id = f"approval_{uuid.uuid4().hex}"
            logger.warning("Tool call id %s was gated before; new approval request %s",
                           tool_use_id, approval_id)
        self._emit_required(
            decision, tool_name, tool_input, approval_id,
            request_id, session_key, seq_holder, cwd=cwd,
        )
        return hook_deny(f"{bridge_prompt('bridge.approval_pending')} "
                         f"{bridge_prompt('bridge.approval_withdraw', request_id=approval_id)}")

    async def _listen_for_reloads(self, redis_url: str) -> None:
        """Drop the cached bundle on an approval:policies:reload broadcast.

        Best-effort: any failure is logged and retried; it never crashes the
        bridge. Lets an admin edit take effect without waiting out the TTL.
        """
        import redis.asyncio as aioredis

        while True:
            client = None
            pubsub = None
            try:
                # socket_timeout=None: pubsub.listen() is a long-lived blocking
                # read; redis-py 8.0's default 5s socket timeout would fire on
                # every idle interval and spin this loop. Bound only the connect.
                # (Mirrors _command_listener's XREADGROUP handling.)
                client = aioredis.from_url(
                    redis_url,
                    decode_responses=True,
                    socket_timeout=None,
                    socket_connect_timeout=5,
                    health_check_interval=30,
                )
                pubsub = client.pubsub()
                await pubsub.subscribe("approval:policies:reload")
                logger.info("Approval reload listener subscribed")
                async for msg in pubsub.listen():
                    if msg.get("type") != "message":
                        continue
                    self.fetched_at = 0.0  # force refetch next call
                    logger.info("Approval bundle cache invalidated by reload broadcast")
            except asyncio.CancelledError:
                # Clean shutdown — release the pubsub connection.
                if pubsub is not None:
                    try:
                        await pubsub.aclose()
                    except Exception:
                        pass
                if client is not None:
                    try:
                        await client.aclose()
                    except Exception:
                        pass
                raise
            except Exception:
                logger.warning("Approval reload listener error; retrying in 5s", exc_info=True)
                # Close the failed client so retries don't leak connections.
                if pubsub is not None:
                    try:
                        await pubsub.aclose()
                    except Exception:
                        pass
                if client is not None:
                    try:
                        await client.aclose()
                    except Exception:
                        pass
                await asyncio.sleep(5)
