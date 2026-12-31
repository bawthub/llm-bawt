"""Tool-result contract golden (TASK-3398).

Each case runs a real MCP tool's shaping code on seeded inputs, through a
``CatalogFastMCP`` server (the same mcp 2.x content conversion and compaction
the live server applies), then stores the result in both forms a tool card
reads it from:

- ``chat``: the chat-completions path's stored text, built by the real
  ``BawtHubMcpClient._result_parts`` join (blocks joined by newlines).
- ``agent``: what the agent bridge stores, the structured content when the
  tool has it, else the text blocks.

Only the data readers below the tool are faked. The committed golden
``tests/fixtures/tool_result_golden.json`` is copied to BawtHub's
``frontend/src/app/chat/toolResults/backendGolden.json``, where a test feeds
every entry to its registered card and fails on the raw fallback. A shape
change here fails this test until the golden is regenerated:

    LLM_BAWT_UPDATE_TOOL_GOLDEN=1 make test-target NODES=tests/test_tool_result_golden.py

then copy the file into BawtHub in the same change set.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from mcp import Client

import llm_bawt.mcp_server.server as _server  # registers tools; import first
from llm_bawt.bot_access import BotPolicyResolver
from llm_bawt.integrations.bawthub_mcp.client import BawtHubMcpClient
from llm_bawt.delivery.store import submission_result
from llm_bawt.delivery.record import DeliveryRecord
from llm_bawt.mcp_server import (
    bot_access_deliveries, bot_discovery_tools, house_tools, inter_bot_tools, media_generation_tools, project_tools,
    self_model_tools, self_tools, step_tools, task_review_tools, task_tools,
)
from llm_bawt.mcp_server import bot_grant_tools as _grant_tools
from llm_bawt.mcp_server import monitor_tools as _monitor_tools
from llm_bawt.mcp_server import notify_tools as _notify_tools
from llm_bawt.mcp_server import recall_tools as _recall_tools
from llm_bawt.mcp_server import attachment_tools as _attachment_tools
from llm_bawt.mcp_server import home_audio_tools as _audio_tools
from llm_bawt.mcp_server import look_at_tools as _look_at_tools
from llm_bawt.mcp_server import media_tools as _media_tools
from llm_bawt.mcp_server import initiative_tools as _initiative_tools
from llm_bawt.mcp_server import ops_tools as _ops_tools
from llm_bawt.mcp_server import profile_tools as _profile_tools
from llm_bawt.mcp_server import session_tools as _session_tools
from llm_bawt.mcp_server import search_tools as _search_tools
from llm_bawt.mcp_server import secret_tools as _secret_tools
from llm_bawt.mcp_server import schedule_tools as _schedule_tools
from llm_bawt.mcp_server.server import mcp
from llm_bawt.mcp_server.tool_access import Access
from llm_bawt.mcp_server.catalog import CatalogFastMCP
from tests.media_library import Library, STOCK
from tests.store_tables import create_store_tables
from tests.storage_stub import storage_stub, unconnected_storage

GOLDEN = Path(__file__).parent / "fixtures" / "tool_result_golden.json"


def _profile(slug: str) -> SimpleNamespace:
    return SimpleNamespace(slug=slug, name=slug.title(), bot_type=None, description="Sample bot.",
                           default_model="sample-model", agent_backend="claude-code")


TAGS = {"sample-coder": ["coder"], "sample-reviewer": ["reviewer"]}


class _Resolver:
    """Seeded bot policy: two public bots."""

    async def resolve(self, caller=None):
        rows = [{"slug": s, "include_in_global_search": True, "tags": t, "catalog": ["coder", "inactive", "no_global_search", "private", "reviewer"]}
                for s, t in sorted(TAGS.items())]
        return BotPolicyResolver._compile(rows, caller)


def _seed_bots(monkeypatch: pytest.MonkeyPatch) -> None:
    tags = TAGS

    async def read_locations(profiles):
        return {p.slug: {"runtime": "claude-code-bridge", "house": None, "house_live": None} for p in profiles}

    def live_states(profiles):
        busy = {"kind": "executing", "turn_id": "turn-1", "started_at": "2026-01-01T10:00:00+00:00",
                "task": {"task_ref": "TASK-11", "title": "Sample card", "source": "association"}}
        return {p.slug: {"turn": busy if p.slug == "sample-coder" else {"kind": "idle"},
                         "last_turn": {"ended_at": "2026-01-01T09:00:00+00:00", "task": None},
                         "queued_deliveries": {"count": 1 if p.slug == "sample-coder" else 0},
                         "gated": False, "pending_approvals": 0, "session": None} for p in profiles}

    route = {"endpoint_id": 7, "model": "sample-model@sample-path", "provider": "vendor-a",
             "quota": "unknown", "quota_checked_at": None}
    monkeypatch.setattr(bot_discovery_tools, "_discovery_caller", lambda: (None, None))
    monkeypatch.setattr(bot_discovery_tools, "_policy_resolver", _Resolver)
    monkeypatch.setattr(bot_discovery_tools, "_role_capabilities",
                        lambda: {"coder": ("implement",), "reviewer": ("review",)})
    monkeypatch.setattr(bot_discovery_tools, "_profile_rows", lambda: [_profile(s) for s in sorted(tags)])
    monkeypatch.setattr(bot_discovery_tools, "_route_facts",
                        lambda profiles, caller, turn: ({p.slug: dict(route) for p in profiles}, None))
    monkeypatch.setattr(bot_discovery_tools, "_live_states", live_states)
    monkeypatch.setattr(bot_discovery_tools, "_steerable", lambda profiles: {p.slug: True for p in profiles})
    monkeypatch.setattr(bot_discovery_tools, "_last_errors", lambda slugs: {})
    monkeypatch.setattr("llm_bawt.bot_location.read_locations", read_locations)

    async def no_titles(states):
        return None

    monkeypatch.setattr(bot_discovery_tools, "_add_task_titles", no_titles)


TASK_ROW = {"id": "task-cuid-11", "shortId": "TASK-11", "title": "Sample card", "status": "IN_PROGRESS",
            "priority": "MEDIUM", "agentBotId": "sample-coder", "updatedAt": "2026-01-01T10:00:00Z",
            "project": {"id": "project-1", "name": "Sample project"}}


def _seed_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_get(path: str, params: dict | None = None) -> Any:
        return {"tasks": [TASK_ROW], "total": 1}

    monkeypatch.setattr(task_tools, "_api_get", fake_get)


BOARD_ROW = {"id": "task-cuid-11", "shortId": "TASK-11", "title": "Sample card", "status": "WAITING",
             "priority": "MEDIUM", "agentBotId": "sample-coder", "focusRank": None, "archivedAt": None,
             "updatedAt": "2026-01-01T10:00:00Z", "blockedReason": None, "waitingOn": "RELEASE",
             "waitingReason": "Ships with the next release.", "waitingSince": "2026-01-01T09:00:00Z"}

TASK_DETAIL = {
    **TASK_ROW, "description": "Sample description.", "response": "Sample response.", "outcome": None,
    "blockedReason": None, "createdAt": "2026-01-01T08:00:00Z", "planned": False, "modelId": None,
    "steps": [{"id": "step-1", "title": "Write the change", "status": "COMPLETED", "type": "EDIT_FILE",
               "output": "Done."}],
    "dependsOn": [], "dependedOnBy": [], "checkLinks": [], "imageUrls": [],
}

# BawtHub's TaskReview row (frontend/server/routes/task-reviews.ts).
REVIEWS = {"reviews": [{"id": "review-1", "taskId": "task-cuid-11", "actorType": "bot", "actorId": "sample-reviewer",
                        "stage": "IMPLEMENTATION", "verdict": "APPROVE", "body": "Looks right.",
                        "targetRevision": None, "source": "DIRECT", "round": 1, "findings": [],
                        "createdAt": "2026-01-01T09:30:00Z"}], "total": 1, "nextCursor": None}

PROJECT = {"id": "project-1", "name": "Sample project", "description": "Sample project.",
           "contextPrompt": "Work carefully."}


def _seed_task_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """GET routes the task-reading tools call: board, task, reviews, project."""

    async def fake_get(path: str, params: dict | None = None) -> Any:
        if path == "/activity":
            return {"activities": [{
                "id": "event-1", "type": "task.updated", "actorType": "bot", "actorId": "sample-coder",
                "createdAt": "2026-01-01T10:00:00Z", "task": {"shortId": "TASK-11"},
                "project": {"name": "Sample"}, "meta": {"changes": {"description": "changed"}},
            }], "total": 2, "nextCursor": "event-1"}
        if path == "/board":
            return {"view": "kanban", "updated": "7d", "q": "", "filters": {}, "rows": "active",
                    "now": "2026-01-01T10:00:00Z",
                    "lanes": [{"id": "doing", "label": "Doing", "windowed": False, "shown": 1, "older": 0,
                               "active": True, "rows": [dict(BOARD_ROW)]},
                              {"id": "done", "label": "Done", "windowed": True, "shown": 3, "older": 2,
                               "active": False, "rowsOmitted": True, "rows": []}]}
        if path.endswith("/reviews"):
            return REVIEWS
        if path.startswith("/tasks/"):
            return TASK_DETAIL
        if path.startswith("/projects/"):
            return PROJECT
        raise AssertionError(f"unseeded GET {path}")

    monkeypatch.setattr(task_tools, "_api_get", fake_get)
    monkeypatch.setattr(project_tools, "_api_get", fake_get)
    monkeypatch.setattr(task_review_tools, "_api_get", fake_get)
    monkeypatch.setattr(step_tools, "_api_get", fake_get)


PROJECT_ROW = {"id": "project-1", "name": "Sample project", "agentBotId": "sample-coder", "description": "Sample project.",
               "updatedAt": "2026-01-01T10:00:00Z", "_count": {"tasks": 3}}


def _seed_task_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Task, step and project writes: BawtHub echoes the saved rows."""
    _seed_task_reads(monkeypatch)
    base_get = task_tools._api_get

    async def fake_get(path: str, params: dict | None = None) -> Any:
        return [PROJECT_ROW] if path == "/projects" else await base_get(path, params)

    async def fake_patch(path: str, json: Any = None, headers: Any = None, **_: Any) -> Any:
        return {**TASK_DETAIL, **(json or {})}

    async def fake_post(path: str, json: Any = None, headers: Any = None, **_: Any) -> Any:
        return [{"id": f"step-{i + 2}", "taskId": "task-cuid-11", "orderIndex": i + 1, "status": "PENDING", "type": "PLAN", **step}
                for i, step in enumerate(json)]

    async def fake_create(path: str, json: Any = None, headers: Any = None, **_: Any) -> Any:
        # POST /tasks: the full created card plus the assignment handoff (TASK-2898).
        return {**TASK_DETAIL, **(json or {}), "id": "task-cuid-12", "shortId": "TASK-12", "status": "IN_PROGRESS",
                "handoff": {"state": "delivered", "botId": "sample-coder", "deliveryId": "delivery-1"}}

    monkeypatch.setattr(task_tools, "_api_patch", fake_patch)
    monkeypatch.setattr(task_tools, "_api_post", fake_create)
    monkeypatch.setattr(step_tools, "_api_post", fake_post)
    monkeypatch.setattr(project_tools, "_api_get", fake_get)


def _delivery(**overrides: Any) -> DeliveryRecord:
    at = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    row = {"id": "delivery-1", "sender_bot_id": "sample-coder", "target_bot_id": "sample-reviewer",
           "message": "TASK-11: please review the change.", "user_message_id": "message-1", "turn_id": "turn-2",
           "status": "QUEUED", "attempt_count": 0, "max_attempts": 3, "idempotency_key": None,
           "project_id": None, "task_id": "TASK-11", "message_kind": None, "metadata_json": {},
           "payload_json": {"reply_mode": "async"}, "created_at": at, "updated_at": at, "available_at": at,
           "delivery_mode": "auto", "session_policy": "continue", "overflow_recovery_count": 0, "revision": 1}
    return DeliveryRecord.from_mapping({**row, **overrides})


class _DeliveryRoutes:
    """The app's delivery routes, answered from real ``DeliveryRecord`` views."""

    def __init__(self, *_: Any, **__: Any) -> None:
        pass

    async def __aenter__(self) -> "_DeliveryRoutes":
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    @staticmethod
    def _response(body: Any) -> SimpleNamespace:
        return SimpleNamespace(status_code=200, json=lambda: body, raise_for_status=lambda: None)

    async def post(self, url: str, json: Any = None, **_: Any) -> SimpleNamespace:
        assert url.endswith("/v1/inter-bot-deliveries"), url
        _, receipt = submission_result(_delivery(), duplicate=False, target_exists=True, requested_delivery="auto")
        return self._response(receipt)

class _DeliveryStore:
    """Bot-scoped reads go straight to the delivery store, not the app route."""

    engine = object()

    def __init__(self, *_: Any, **__: Any) -> None:
        pass

    def get(self, delivery_id: str, **_: Any) -> DeliveryRecord:
        return _delivery(status="DELIVERED", target_turn_id="turn-3", response_chars=420)

    def list(self, **_: Any) -> list[DeliveryRecord]:
        return [_delivery(status="DELIVERED", delivered_at=datetime(2026, 1, 1, 10, 5, tzinfo=timezone.utc),
                          target_turn_id="turn-3"),
                _delivery(id="delivery-2", status="FAILED", attempt_count=3, last_error="target bot is inactive")]


def _seed_deliveries(monkeypatch: pytest.MonkeyPatch) -> None:
    async def none(*_: Any, **__: Any) -> None:
        return None

    monkeypatch.setattr(inter_bot_tools, "_target_refusal", none)
    monkeypatch.setattr(inter_bot_tools, "_waited_reply_origin", none)
    monkeypatch.setattr(inter_bot_tools.httpx, "AsyncClient", _DeliveryRoutes)
    monkeypatch.setattr(bot_access_deliveries, "InterBotDeliveryStore", _DeliveryStore)


def _message_row(i: int, role: str) -> dict[str, Any]:
    """One row as PostgreSQL ``get_message_by_id`` selects it (postgresql_messages.py)."""
    author = ("bot", "sample-coder") if role == "assistant" else ("user", "sample-user")
    return {"id": f"0000000{i}-0000-4000-8000-000000000000", "role": role,
            "content": f"Sample message {i} about the widget.", "timestamp": 1767261600.0 + i * 60,
            "session_id": "session-1", "created_at": f"2026-01-01 10:0{i}:00+00:00",
            "author_entity_type": author[0], "author_entity_id": author[1], "summary_metadata": None}


class _MessageBackend:
    """The per-bot SQL backend; MemoryStorage's hydration above it is real."""

    def get_message_by_id(self, message_id: str, before: int = 0, after: int = 0, *,
                          user_id: str | None = None) -> dict:
        return {"message": _message_row(2, "assistant"), "before": [_message_row(1, "user")][:before],
                "after": [_message_row(3, "user")][:after]}

    def preview_recent_messages(self, count: int, *, user_id: str, session_id: str | None = None) -> list[dict]:
        # _preview_owned's projection.
        return [{k: _message_row(i, r)[k] for k in ("id", "role", "content", "timestamp")}
                for i, r in ((1, "user"), (2, "assistant"))][:count]


def _seed_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_session_tools, "resolve_user_id", lambda user: "sample-user")
    from unittest.mock import AsyncMock
    from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager

    row = SimpleNamespace(id="session-1", bot_id="sample-coder", user_id="operator",
                          started_at=datetime(2026, 1, 1, 10, tzinfo=timezone.utc), ended_at=None,
                          archived_at=None, status="active", session_metadata={})
    from llm_bawt.mcp_server.bot_access import ToolBotAccess

    def owner(self, session_id):
        assert session_id == row.id
        return row.bot_id, row.user_id

    monkeypatch.setattr(ToolBotAccess, "_session_owner", owner)
    session = PostgreSQLShortTermManager._row_to_session_dict(row)
    archived = PostgreSQLShortTermManager._row_to_session_dict(SimpleNamespace(**{
        **vars(row), "id": "session-0", "status": "archived",
        "started_at": datetime(2026, 1, 1, 8, tzinfo=timezone.utc), "ended_at": row.started_at,
        "archived_at": row.started_at,
    }))
    storage = storage_stub(list_sessions=AsyncMock(return_value=[session, archived]),
                              get_session=AsyncMock(return_value=session),
                              get_active_session=AsyncMock(return_value=session))
    monkeypatch.setattr(_session_tools, "get_storage", lambda: storage)


async def _no_dreams(rows, *_, **__):
    return rows


def _seed_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_bawt.entity_presentation import EntityPresentationResolver
    from llm_bawt.mcp_server import server

    storage = unconnected_storage(object())
    monkeypatch.setattr(storage, "get_backend", lambda bot_id, **_: _MessageBackend())
    monkeypatch.setattr(storage.admin, "with_dreams", _no_dreams)
    monkeypatch.setattr(EntityPresentationResolver, "_profiles", lambda self, ids: {
        ("user", "sample-user"): {"display_name": "Sample User", "color": "#336699", "avatar": None, "avatar_render": None}})
    monkeypatch.setattr(EntityPresentationResolver, "_bots", lambda self, ids: {
        "sample-coder": {"name": "Sample Coder", "color": "#996633", "avatar": None, "avatar_render": None}})
    monkeypatch.setattr(server, "get_storage", lambda: storage)
    monkeypatch.setattr(server, "history_caller_user", lambda bot_id, user_id: "sample-user")


def _schedule_row(body: dict[str, Any]) -> dict[str, Any]:
    """The prompt-schedule route's reply: the real ``schedule_view`` of the saved row."""
    from llm_bawt.service.scheduled_prompts.management import schedule_view

    job = SimpleNamespace(id="schedule-1", bot_id=body["bot_id"], enabled=True,
                          next_run_at=datetime(2026, 1, 1, 10, 30, tzinfo=timezone.utc))
    schedule = SimpleNamespace(
        target_mode="specific", timing_json=body["timing"], owner_user_id="sample-user",
        creator_bot_id="sample-coder", for_user=body.get("for_user", False), ring=body.get("ring", False), requested_model=None, candidate_bot_ids=None, lifecycle="active",
        revision=1, created_at="2026-01-01T10:00:00+00:00", updated_at="2026-01-01T10:00:00+00:00",
        **{k: body.get(k) for k in ("name", "description", "prompt", "task_id", "task_owner_bot_id",
                                    "clear_context", "augment_memory", "missed_policy", "misfire_grace_seconds")})
    from fastapi.encoders import jsonable_encoder

    return jsonable_encoder(schedule_view(job, schedule))


def _seed_schedules(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_bawt.bot_access.service import ServicePrincipal
    from llm_bawt.mcp_server import schedule_tools

    saved: list[dict[str, Any]] = []

    async def fake_request(method: str, path: str, user: str, body: dict | None = None,
                           params: dict | None = None, *, headers: dict | None = None) -> SimpleNamespace:
        if method == "POST":
            saved.append(_schedule_row(body))
            reply: Any = saved[-1]
        elif params and "wakeup_bot_id" in params:
            once = {"kind": "once", "once_at": "2026-01-01T10:30:00+00:00", "timezone": "UTC"}
            reply = {"schedules": [_schedule_row({"bot_id": "sample-coder", "timing": once,
                                                  "name": "wakeup:sample-coder:0123456789abcdef:TASK-11",
                                                  "description": "task_id=TASK-11", "task_id": "TASK-11",
                                                  "prompt": "[Scheduled wake-up from sample-coder, TASK-11]\n\nCheck CI."})],
                     "total_count": 1}
        else:
            return SimpleNamespace(status_code=404, json=lambda: {"detail": "Schedule not found"}, text="")
        return SimpleNamespace(status_code=200, json=lambda: reply, text="")

    async def task_owner(task: str) -> str:
        return "sample-coder"

    async def short_task_id(ref: str | None) -> str | None:
        return ref

    monkeypatch.setattr(schedule_tools, "_request", fake_request)
    async def can_alert(config: Any, user: str) -> bool:
        return True

    monkeypatch.setattr("llm_bawt.integrations.notify.can_alert", can_alert)
    monkeypatch.setattr(schedule_tools, "signed_caller",
                        lambda: SimpleNamespace(bot_id="sample-coder", user_id="sample-user"))
    monkeypatch.setattr(schedule_tools, "_target_refusal", lambda target, caller: None)
    monkeypatch.setattr(schedule_tools, "_user_zone", lambda user: "America/New_York")
    monkeypatch.setattr(schedule_tools, "task_owner", task_owner)
    monkeypatch.setattr(schedule_tools, "short_task_id", short_task_id)
    monkeypatch.setattr(schedule_tools, "_now", lambda: datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc))
    monkeypatch.setattr(ServicePrincipal, "mint", lambda self, purpose, invocation: "proof")


def _approval_row(request_id: str, **over: Any) -> SimpleNamespace:
    snapshot = {"operation": {"slug": "sample.restart-widget", "title": "Restart widget", "risk_level": "medium"},
                "resolved_args": {"target": "a", "token": "s3cret-value"},
                "schema": {"type": "object", "properties": {"target": {"type": "string"},
                                                            "token": {"type": "string", "x-sensitive": True}}}}
    base = dict(id=request_id, bot_id="sample-coder", created_at=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
                severity="medium", operations_snapshot_json=json.dumps(snapshot), status="pending",
                resolved_by=None, resolved_by_bot=None, resolution_message=None, execution_state=None,
                resolved_at=None)
    return SimpleNamespace(**{**base, **over})


def _seed_approvals(monkeypatch: pytest.MonkeyPatch) -> None:
    """The app route's own projections (card, detail, result) over a seeded row."""
    from fastapi.encoders import jsonable_encoder
    from llm_bawt.mcp_server import bot_grant_tools
    from llm_bawt.service.ops_approval_card import ops_approval_card
    from llm_bawt.service.routes import ops_approvals as route

    pending = _approval_row("apr-1")
    approved = _approval_row("apr-2", status="approved", resolved_by="sample-reviewer",
                             resolved_by_bot="sample-reviewer", resolution_message="Safe to restart now.",
                             execution_state="queued", resolved_at=datetime(2026, 1, 1, 10, 5, tzinfo=timezone.utc))
    withdrawn = _approval_row("apr-3", status="withdrawn", resolution_message="No longer needed.")

    def reply(path: str) -> Any:
        if path == "/v1/ops-approvals":
            return route.OpsApprovalList(data=[ops_approval_card(pending)])
        if path.endswith("/resolve"):
            return route._result(approved, {"awaiting_admission": True})
        if path.endswith("/withdraw"):
            return route._result(withdrawn)
        return route.approver_detail(approved, ops_approval_card(approved), approver="sample-reviewer")

    async def fake_request(method: str, path: str, body: dict | None, capability: str) -> SimpleNamespace:
        payload = jsonable_encoder(reply(path))
        return SimpleNamespace(status_code=200, json=lambda: payload, text="")

    monkeypatch.setattr(bot_grant_tools, "_request", fake_request)
    monkeypatch.setattr(bot_grant_tools, "current_task_turn_capability", lambda: "proof")


def _seed_notify(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real Notifier and audit store (SQLite) sending to a web-push device and
    one Home Assistant service; the bell read mirrors BawtHub's
    GET /internal/notifications row projection."""
    import tempfile

    import httpx
    from llm_bawt.integrations import notify, notify_web_push
    from llm_bawt.integrations.ha_credentials import HACredentials
    from llm_bawt.integrations.notify_store import NotifyStore
    from llm_bawt.mcp_server import bot_access_identity, notify_tools
    from tests.sqlite_support import fast_sqlite_engine

    store = NotifyStore(create_store_tables(fast_sqlite_engine(Path(tempfile.mkdtemp()) / "notify.db")))
    config = SimpleNamespace(PUBLIC_ORIGIN="https://app.example.test")

    class Settings:
        def __init__(self, config: Any) -> None:
            pass

        def get_scope_settings(self, scope_type: str, scope_id: str) -> dict:
            return {"notify": {"ha_services": ["mobile_app_sample"]}}

    async def web_push(body: dict):
        return notify_web_push.WebPushReply("sent")

    items = [{"time": "2026-01-01T10:05:00.000Z", "kind": "push", "severity": "info", "bot": "sample-coder",
              "title": "sample-coder", "body": "Build finished\nThe sample build passed.",
              "link": "/tasks/TASK-11", "read": False},
             {"time": "2026-01-01T10:00:00.000Z", "kind": "alert", "severity": "error", "bot": None,
              "title": "Disk almost full", "body": "Disk at 93%.", "link": None, "status": "firing", "read": True}]

    def app(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/internal/notifications":
            return httpx.Response(200, json={"items": items})
        return httpx.Response(200, json={"ok": True})

    from llm_bawt.integrations import notify_store
    monkeypatch.setattr(notify_store, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="push-1")))
    monkeypatch.setattr(notify, "RuntimeSettingsStore", Settings)
    monkeypatch.setattr(notify, "resolve_ha_credentials",
                        lambda config: HACredentials("http://ha.example.test:8123", "sample-token"))
    monkeypatch.setattr(notify, "sender_name", lambda bot_id: bot_id)
    monkeypatch.setattr(notify_web_push, "send_web_push", web_push)
    monkeypatch.setattr(bot_access_identity, "trusted_caller",
                        lambda: SimpleNamespace(bot_id="sample-coder", user_id="sample-user"))
    monkeypatch.setattr(notify_tools, "BotTags", lambda: SimpleNamespace(snapshot=lambda: SimpleNamespace(
        available=True, known_bots=frozenset({"sample-coder"}), private_bots=frozenset())))
    monkeypatch.setattr(notify_tools, "Config", lambda: config)
    monkeypatch.setattr(notify_tools, "_store", lambda config: store)
    monkeypatch.setattr(notify_tools, "_http", lambda: httpx.AsyncClient(transport=httpx.MockTransport(app)))
    monkeypatch.setattr(notify_tools, "_bell_http", lambda: httpx.AsyncClient(
        base_url="http://bell.example.test", transport=httpx.MockTransport(app)))


def _seed_monitors(monkeypatch: pytest.MonkeyPatch) -> None:
    """BawtHub's health-check API, answering in its route shapes
    (toDefinition rows, HealthCheckResult verdicts), behind the real tools."""
    import httpx
    from llm_bawt.mcp_server import monitor_tools

    check = {"id": "chk-1", "slug": "sample.disk", "name": "Sample disk", "group": "Storage", "kind": "http",
             "target": "http://disk.example.test/health", "config": {"intervalSeconds": 60}, "enabled": True,
             "critical": False, "position": 0}
    verdict = {"id": "chk-1", "slug": "sample.disk", "name": "Sample disk", "group": "Storage", "kind": "http",
               "critical": False, "status": "degraded", "reason": "Disk at 93%", "latencyMs": 41,
               "since": "2026-01-01T09:40:00.000Z"}

    def app(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/system/health":
            return httpx.Response(200, json={"status": "degraded", "checkedAt": "2026-01-01T10:00:00.000Z",
                                             "checks": [verdict]})
        if request.method == "GET":
            return httpx.Response(200, json={"checks": [check]})
        body = json.loads(request.content)
        row = {**check, **body} if request.method == "PATCH" else {**check, "id": "chk-2", "config": {}, **body, "position": 1}
        return httpx.Response(201 if request.method == "POST" else 200, json={"check": row})

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)

    client = httpx.AsyncClient(base_url="http://app.example.test", transport=httpx.MockTransport(app))
    monkeypatch.setattr(monitor_tools, "get_client", lambda: client)
    monkeypatch.setattr(monitor_tools, "datetime", Clock)


# TASK-2874 retired the MCP entry point. Historical cards still display the
# routing API's receipt; only the adapter is registered in the test server.
async def _legacy_route() -> dict:
    from llm_bawt.service.message_routing import MessageRouter

    record = _delivery()
    store = SimpleNamespace(engine=object(), get=lambda delivery_id, connection=None: record)
    router = MessageRouter(SimpleNamespace(dispatcher=SimpleNamespace(store=store)))
    receipt = router._receipt({
        "id": "route-1", "actor_entity_type": "bot", "actor_entity_id": record.sender_bot_id,
        "selected_bot_id": record.target_bot_id, "model_endpoint_id": 7, "model_ref": "sample-model",
        "session_policy": "continue", "scope": "personal", "delivery_id": record.id,
        "state": "queued", "reason": "Available reviewer", "ranking_json": [],
    })
    # Final MCP conversion before removal in 3173415b.
    return {**receipt, "dispatched": bool(receipt.get("delivery_id"))}


# TASK-2069 retired self_recap; its result was model text in this wrapper
# (self_tools.py before 039c2ee4). Only the recap text was generated.
async def _legacy_recap() -> dict:
    return {"recap": "**1. MISSION**\nReview the sample change.", "stored": True, "summary_id": 41,
            "window_hours": 6, "messages_analyzed": 3, "model": "sample-model", "truncated": False}


def _seed_fwd(monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_tail(monkeypatch)
    _seed_deliveries(monkeypatch)


# TASK-2874 retired self_fwd (3173415b). Its real tail and send still exist;
# this is the removed wrapper's assembly between them.
async def _legacy_fwd() -> dict:
    sender, target = "sample-reviewer", "sample-coder"
    tail, total = await self_tools._tail_bubbles(sender, 2)
    transcript, used, truncated = self_tools._format_bubbles(tail)
    block = (f"=== FORWARDED CONTEXT from '{sender}' (last {used} messages) ===\n"
             f"{transcript}\n=== END FORWARDED CONTEXT ===")
    sent = await inter_bot_tools.send_message_to_bot(
        target_bot_id=target, message=block, sender_bot_id=sender, force=False, wait_for_reply=False)
    return {"success": bool(sent.get("success")), "sender": sender, "target": target, "forwarded": used,
            "total_available": total, "truncated": truncated, "wait_for_reply": False, "send_result": sent}


def _seed_initiative(monkeypatch: pytest.MonkeyPatch) -> None:
    # Match the two GET routes in BawtHub's task-initiatives.ts.
    class Routes(_DeliveryRoutes):
        async def get(self, path, **kwargs):
            if path == "/internal/tasks/TASK-11/initiative/events":
                return self._response({"events": []})
            assert path == "/internal/tasks/TASK-11/initiative"
            return self._response({"state": {"generation": 3, "objective": "Review the sample widget"}})

    monkeypatch.setattr(_initiative_tools, "service_auth", lambda: None)
    monkeypatch.setattr(_initiative_tools.httpx, "AsyncClient", Routes)


def _seed_health(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inter_bot_tools, "resolve_user_id", lambda user: "sample-user")
    from unittest.mock import MagicMock
    from llm_bawt import agent_context

    engine = MagicMock()
    conn = engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.mappings.return_value.first.return_value = {
        "id": "session-1", "session_metadata": {"context_stats": {
            "turn_id": "turn-1", "created_at": "2026-01-01T10:00:00+00:00",
            "ended_at": "2026-01-01T10:01:00+00:00",
            "usage": {"resident_tokens": 80000, "context_window": 100000},
        }},
    }
    monkeypatch.setattr(agent_context, "get_shared_engine", lambda config: engine)

    class Routes(_DeliveryRoutes):
        async def get(self, url, *, params, **kwargs):
            assert url.endswith("/v1/agent-context/health")
            return self._response(agent_context.AgentContextStore(None).health(
                bot_id=params["bot_id"], user_id="operator", backend="claude-code", configured_ceiling=100000,
            ))

    monkeypatch.setattr(inter_bot_tools.httpx, "AsyncClient", Routes)


def _seed_image(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock, MagicMock
    from llm_bawt.mcp_server import media_generation_tools as tools
    from llm_bawt.media.generation_service import GeneratedImage

    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
    generated = GeneratedImage(data=png, result=SimpleNamespace(revised_prompt="A small sample square."),
                               provider="grok", model="sample-image")
    store = MagicMock()
    store.upload.return_value = SimpleNamespace(id="ma_01SAMPLE0000000000000000AA")
    monkeypatch.setattr(tools, "resolve_user_id", lambda user: "sample-user")
    monkeypatch.setattr(tools, "get_media_store", lambda: store)
    monkeypatch.setattr(tools._generation_service, "generate_image", AsyncMock(return_value=generated))
    monkeypatch.setattr(tools._generation_service, "library", lambda: Library(*STOCK))


def _seed_house(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock
    from llm_bawt.houses import retirement as house_retirement, tenancy as house_tenancy

    store = MagicMock()
    store.get.return_value = SimpleNamespace(slug="sample-reviewer", bot_type="agent", agent_backend="claude-code",
                                            house=None, house_pinned=False)
    pool = {"sample-a": "claude-code", "sample-b": "claude-code"}
    state = house_tenancy.HouseState(pool=pool, leases={key: {value: "epoch-1"} for key, value in pool.items()})
    monkeypatch.setattr(house_tenancy, "_tenants", lambda conn: {"sample-b": [("sample-coder", False)]})
    monkeypatch.setattr(house_retirement, "reservations", lambda conn: {})

    async def request(method, path, body, capability):
        assert (method, path, body) == ("GET", "/v1/houses/self", None)
        listing = house_tenancy.list_houses(store, "sample-reviewer", lambda: state, private_bots=frozenset())
        return SimpleNamespace(status_code=200, json=lambda: listing)

    monkeypatch.setattr(_grant_tools, "current_task_turn_capability", lambda: "proof")
    monkeypatch.setattr(_grant_tools, "_request", request)


def _seed_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    profile = {"harness": "codex", "agent_backend": "codex", "endpoint_id": 1, "default_model": "sample-a"}
    options = [
        {"id": 1, "model_key": "sample-a", "access_path_key": "sample", "default_context_window": 64000},
        {"id": 2, "model_key": "sample-b", "access_path_key": "sample", "context_window_override": 128000},
    ]
    monkeypatch.setattr(self_model_tools, "_trusted_caller", lambda: SimpleNamespace(bot_id="sample-reviewer"))
    monkeypatch.setattr(self_model_tools, "read_profile", AsyncMock(return_value=profile))
    monkeypatch.setattr(self_model_tools, "_list_endpoints", AsyncMock(return_value=options))
    monkeypatch.setattr(self_model_tools, "write_profile", AsyncMock(return_value={
        **profile, "endpoint_id": 2, "default_model": "sample-b",
    }))
    monkeypatch.setattr(self_model_tools, "_enqueue_continue", AsyncMock(side_effect=AssertionError))


def _seed_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    profile = {"name": "Sample Reviewer", "bot_type": "chat", "system_prompt": "Review changes.",
               "updated_at": "2026-01-01T10:00:00Z"}

    class Routes(_DeliveryRoutes):
        async def request(self, method, url, json=None, **kwargs):
            assert url.endswith("/v1/bots/sample-reviewer/profile")
            if method == "GET":
                return self._response(profile)
            assert json.pop("expected_fields") == {"system_prompt": "Review changes."}
            return self._response({**profile, **json, "updated_at": "2026-01-01T10:01:00Z"})

    monkeypatch.setattr(httpx, "AsyncClient", Routes)

    from llm_bawt.mcp_server.content_provenance import ToolContentProvenance

    # This synthetic edit has no live turn or provenance database.
    async def admit(self, name, arguments, *, preflight=False):
        assert name == "self_system_prompt"
        return None

    monkeypatch.setattr(ToolContentProvenance, "check", admit)


def _seed_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    async def get_messages(*, bot_id, raw, user_id, limit, roles):
        assert (bot_id, raw, user_id) == ("sample-reviewer", True, "sample-user")
        assert roles == ("user", "assistant")
        return [
            {"role": "user", "content": "Start review.", "timestamp": 1767261540},
            {"role": "user", "content": "Any findings?", "timestamp": 1767261600},
            {"role": "assistant", "content": "No findings.", "timestamp": 1767261660},
        ][-limit:]

    async def count_messages(bot_id, *, user_id, roles):
        return 3

    monkeypatch.setattr(self_tools, "history_caller_user", lambda bot, user: "sample-user")
    monkeypatch.setattr(self_tools, "get_storage", lambda: storage_stub(
        get_messages=get_messages, count_messages=count_messages,
        with_dreams=_no_dreams))


def _seed_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_bawt.service.routes import agent_context as route
    from llm_bawt.service.session_lifecycle import api

    async def submit(intent):
        assert intent.continuity is api.Continuity.CLEAN
        return SimpleNamespace(outcome=api.Outcome.COMPLETED, old_session_id="session-1",
                               new_session_id="session-2", receipt_message_id="receipt-1",
                               delivery_id="delivery-1", turn_id="turn-1")

    class Routes(_DeliveryRoutes):
        async def post(self, url, json=None, **kwargs):
            assert url.endswith("/v1/agent-context/reset")
            return self._response(await route.reset_agent_context(route.ContextResetRequest(**json)))

    monkeypatch.setattr(route, "_resolve", lambda bot, user: (None, SimpleNamespace(slug=bot), user, None, None))
    monkeypatch.setattr(api, "NewSessionLifecycle", lambda service: SimpleNamespace(submit=submit))
    monkeypatch.setattr(inter_bot_tools.httpx, "AsyncClient", Routes)


def _seed_compact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inter_bot_tools, "resolve_user_id", lambda user: "sample-user")

    class Routes(_DeliveryRoutes):
        async def get(self, url, **kwargs):
            assert url.endswith("/v1/agent-context/health")
            return self._response({"capabilities": {"compact": True}})

        async def post(self, url, json=None, **kwargs):
            assert url.endswith("/v1/inter-bot-deliveries")
            assert json["message"] == "/compact"
            assert json["prefer_steer"] is False
            mode = "when_idle"
            row = _delivery(message="/compact", task_id=None, delivery_mode=mode,
                            message_kind="CONTEXT_MAINTENANCE", metadata_json={"context_action": "compact"})
            _, receipt = submission_result(row, duplicate=False, target_exists=True, requested_delivery=mode)
            return self._response(receipt)

    _seed_deliveries(monkeypatch)
    monkeypatch.setattr(inter_bot_tools.httpx, "AsyncClient", Routes)


def _seed_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    turn = SimpleNamespace(bot_id="sample", turn_id="turn-1")
    monkeypatch.setattr(_ops_tools, "current_task_turn_context", lambda: turn)
    monkeypatch.setattr(_ops_tools, "_record_quiesce_ack", lambda bot, turn_id, status, note: "gate-1")


def _seed_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    attrs = [
        SimpleNamespace(category="fact", key="timezone", value="UTC", confidence=1.0),
        SimpleNamespace(category="preference", key="theme", value="blue", confidence=0.9),
    ]
    manager = Mock()
    manager.get_profile.return_value = True
    manager.get_all_attributes.return_value = attrs
    manager.get_attribute.return_value = attrs[0]
    monkeypatch.setattr(_profile_tools, "_get_profile_manager", lambda: manager)
    monkeypatch.setattr(_profile_tools, "_viewer", lambda: "sample")


def _seed_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock, MagicMock
    from llm_bawt.mcp_server.content_provenance import ToolContentProvenance

    # The synthetic lookup has no live turn or provenance database.
    async def admit(self, name, arguments, *, preflight=False):
        assert name in {"media_lookup", "media_add", "media_queue", "media_history",
                        "media_pipeline_status", "media_library_stats"}
        return None

    monkeypatch.setattr(ToolContentProvenance, "check", admit)

    def client(row):
        factory = MagicMock()
        factory.return_value.__aenter__.return_value.lookup = AsyncMock(return_value=[row])
        return factory

    monkeypatch.setattr(_media_tools, "sonarr_client", client({
        "id": 17, "title": "Blue Relay", "year": 2022, "tvdbId": 4123,
        "monitored": True, "seasons": [{"seasonNumber": 1}], "status": "continuing",
    }))
    monkeypatch.setattr(_media_tools, "radarr_client", client({
        "title": "Blue Relay", "year": 2025, "tmdbId": 5162, "runtime": 95, "status": "released",
    }))


def _seed_media_add(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    _seed_lookup(monkeypatch)
    movies = _media_tools.radarr_client.return_value.__aenter__.return_value
    movies.list_quality_profiles = AsyncMock(return_value=[{"id": 2, "name": "HD"}])
    movies.list_root_folders = AsyncMock(return_value=[{"path": "/sample/movies", "freeSpace": 10000000000}])
    movies.add_movie = AsyncMock(return_value={"id": 31, "title": "Blue Relay", "year": 2025, "monitored": True})


def _seed_media_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock, MagicMock

    _seed_lookup(monkeypatch)
    series = _media_tools.sonarr_client.return_value.__aenter__.return_value
    movies = _media_tools.radarr_client.return_value.__aenter__.return_value
    title = "Blue Relay S01E02"
    series.list_series = AsyncMock(return_value=[{"id": 17, "title": "Blue Relay", "monitored": True}])
    series.queue = AsyncMock(return_value={"totalRecords": 1, "records": [{
        "title": title, "seriesId": 17, "status": "downloading", "size": 8000000, "sizeleft": 2000000,
    }]})
    series.history = AsyncMock(return_value={"records": [{
        "sourceTitle": title, "seriesId": 17, "episodeId": 42, "eventType": "grabbed", "date": "2025-01-01T10:00:00Z",
    }]})
    movies.list_movies = AsyncMock(return_value=[{"title": "Sample Film", "hasFile": True, "monitored": True}])
    movies.queue = AsyncMock(return_value={"totalRecords": 0, "records": []})
    movies.history = AsyncMock(return_value={"records": []})
    for service in (series, movies):
        service.missing = AsyncMock(return_value={"totalRecords": 0})

    sab = MagicMock()
    sab.return_value.__aenter__.return_value.queue = AsyncMock(return_value={
        "paused": False, "speed": "1 MB/s", "diskspace1": "85.2", "noofslots": 1,
        "slots": [{"filename": title, "status": "Downloading", "percentage": "75"}],
    })
    monkeypatch.setattr(_media_tools, "sabnzbd_client", sab)


def _seed_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _audio_tools.HomeAudioSettings(
        targets=("media_player.study",), tts_url="https://tts.example.test/"
    )

    async def states(self, method, path):
        assert (method, path) == ("GET", "states")
        return [
            {"entity_id": "media_player.study", "state": "idle", "attributes": {"friendly_name": "Study"}},
            {"entity_id": "media_player.hall", "state": "off"},
        ]

    monkeypatch.setattr(_audio_tools.HomeAudioSettings, "load", lambda config: settings)
    monkeypatch.setattr(_audio_tools.HomeAudioClient, "_ha", states)


def _seed_look_at(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {
        "items": [{"id": "la-1", "text": "Review the new theme", "link": "/tasks?task=TASK-1",
                   "setBy": "sample", "setAt": "2026-10-20T09:00:00.000Z", "dismissedAt": None}],
        "dismissed": [{"id": "la-0", "text": "Try the voice preview", "link": None, "setBy": "sample",
                       "setAt": "2026-10-19T09:00:00.000Z", "dismissedAt": "2026-10-19T10:00:00.000Z"}],
    }

    class _Http:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_: Any) -> None:
            return None

        async def get(self, path: str, params: dict | None = None) -> Any:
            assert path == _look_at_tools.LOOK_AT_PATH
            return SimpleNamespace(is_success=True, json=lambda: body)

    monkeypatch.setattr(_look_at_tools, "_caller", lambda bot_id: SimpleNamespace(user_id="operator"))
    monkeypatch.setattr(_look_at_tools, "_http", lambda: _Http())


def _seed_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_bawt import media
    from tests.test_home_audio import wav

    settings = _audio_tools.HomeAudioSettings(media_base_url="https://media.example.test")
    monkeypatch.setenv("LLM_BAWT_PUBLIC_ORIGIN", "https://app.example.test")

    async def render(self, text, voice):
        return wav()

    store = SimpleNamespace(upload=lambda **kwargs: SimpleNamespace(id="ma_samplespeech"))
    monkeypatch.setattr(media, "get_media_store", lambda: store)
    monkeypatch.setattr(_audio_tools, "resolve_user_id", lambda user: "operator")
    monkeypatch.setattr(_audio_tools.HomeAudioSettings, "load", lambda config: settings)
    monkeypatch.setattr(_audio_tools.HomeAudioClient, "render", render)


def _seed_attachment(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64

    async def load(ref, part, limit):
        return base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")

    monkeypatch.setattr(_attachment_tools, "_load", load)


def _seed_web(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_bawt.mcp_server.content_provenance import ToolContentProvenance
    from llm_bawt.search import multi
    from llm_bawt.search.base import SearchProvider, SearchResult

    class Client:
        def find(self, query, **_):
            return [SearchResult(title="Widget guide", url="https://example.test/guide",
                                 snippet="Installing a widget", score=0.9, source=SearchProvider.BRAVE)]

    # This synthetic query has no live turn or provenance database.
    async def admit(self, name, arguments, *, preflight=False):
        assert name == "web_search"
        return None

    monkeypatch.setattr(ToolContentProvenance, "check", admit)
    monkeypatch.setattr(multi, "get_search_client", lambda config, *args, **kwargs: Client())
    monkeypatch.setattr(multi, "source_providers", lambda config, source: [SearchProvider.BRAVE])
    monkeypatch.setattr("llm_bawt.search.tool.refusal", lambda *args, **kwargs: None)


def _seed_recall(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real RecallService over fixed message evidence and a canned
    synthesis; only the database scope, sources and model are faked."""
    from llm_bawt.recall import service as recall_service
    from llm_bawt.recall.contracts import Evidence, RecallScope, SourceProvider, Synthesizer
    from llm_bawt.prompts.synced_defaults import shipped_body

    DEFAULT_RECALL_SYSTEM_PROMPT = shipped_body("recall.synthesis.system")
    from llm_bawt.mcp_server import recall_tools

    scope = RecallScope("sample-coder", "sample-user", "session-1", allowed_bot_ids=frozenset({"sample-coder"}))
    quote = "We chose the blue relay theme because it reads better on phones."

    class Messages(SourceProvider):
        source = "messages"

        async def search(self, query: str, scope: Any, task_ids: tuple[str, ...]) -> list[Any]:
            return [Evidence("messages", "msg-1", "sample-coder", "sample-user", quote,
                             at="2026-01-01T09:00:00Z", speaker="assistant", source_bot="sample-coder")]

    class Model(Synthesizer):
        def system_prompt(self, bot_id: str) -> str:
            return DEFAULT_RECALL_SYSTEM_PROMPT

        async def synthesize(self, system: str, query: str, evidence: list[Any], output_tokens: int) -> str:
            return json.dumps({"findings": [{"source": "messages", "id": "msg-1", "quote": quote}]})

    class Database:
        async def scope(self, context: Any) -> Any:
            return scope

    class Handles(recall_service.HandleStore):
        @staticmethod
        def new_key() -> str:
            return "sample-handle"

    clock = SimpleNamespace(monotonic=lambda: 1000.0)  # elapsed_ms pinned to 0
    monkeypatch.setattr(recall_service, "time", clock)
    monkeypatch.setattr(recall_tools, "time", clock)
    service = recall_service.RecallService([Messages()], Model(), handles=Handles())
    monkeypatch.setattr(recall_tools, "current_task_turn_context", lambda: SimpleNamespace())
    monkeypatch.setattr(recall_tools, "_runtime", lambda: (Database(), service))


# (tool name, real tool function, arguments, seeder)
def _seed_secret_show(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_secret_tools, "trusted_caller", lambda: SimpleNamespace(kind="turn"))
    monkeypatch.setattr(_secret_tools, "_stored", lambda name: (True, "2026-01-01T11:00:00+00:00"))


CASES: list[tuple[str, Callable[..., Any], dict[str, Any], Callable[[pytest.MonkeyPatch], None]]] = [
    ("bots_list_available", bot_discovery_tools.list_available_bots, {}, _seed_bots),
    ("tasks_list", task_tools.list_tasks, {"q": "sample"}, _seed_tasks),
    ("tasks_board", task_tools.tasks_board, {"q": "sample"}, _seed_task_reads),
    ("tasks_get", task_tools.get_task, {"task_id": "TASK-11"}, _seed_task_reads),
    ("tasks_get", task_tools.get_task, {"task_id": "TASK-11", "path": "/task/description"}, _seed_task_reads),
    ("activity_get", project_tools.get_activity, {"task_id": "TASK-11", "limit": 1}, _seed_task_reads),
    ("tasks_get_context", project_tools.get_task_context, {"task_id": "TASK-11"}, _seed_task_reads),
    # A long description, as real cards carry (TASK-3398: a live one showed raw).
    ("tasks_create", task_tools.create_task,
     {"title": "Sample bug card", "agent_bot_id": "sample-coder", "priority": "HIGH",
      "description": "Operator, Jan 1 (typed): \"the sample view is broken\".\n\n" + "Steps to reproduce and evidence. " * 90},
     _seed_task_writes),
    ("tasks_update", task_tools.update_task, {"task_id": "TASK-11", "status": "REVIEW", "response": "Ready."},
     _seed_task_writes),
    ("tasks_reviews_list", task_review_tools.list_task_reviews, {"task_id": "TASK-11"}, _seed_task_reads),
    ("steps_add", step_tools.add_steps, {"task_id": "TASK-11", "steps": [{"title": "Check the change"}]},
     _seed_task_writes),
    ("projects_list", project_tools.list_projects, {}, _seed_task_writes),
    ("initiative_state", _initiative_tools.initiative_state, {"action": "get", "task_id": "TASK-11"}, _seed_initiative),
    ("bots_route_message", _legacy_route, {}, lambda monkeypatch: None),
    ("agent_context_health", inter_bot_tools.agent_context_health, {"bot_id": "sample-reviewer"}, _seed_health),
    ("generate_image", media_generation_tools.generate_image, {"prompt": "A small square."}, _seed_image),
    ("self_house", house_tools.self_house, {"action": "list"}, _seed_house),
    ("self_model", self_model_tools.self_model, {"bot_id": "sample-reviewer"}, _seed_model),
    ("self_model", self_model_tools.self_model,
     {"bot_id": "sample-reviewer", "action": "switch", "endpoint_id": 2}, _seed_model),
    ("self_system_prompt", self_tools.self_system_prompt, {"bot_id": "sample-reviewer"}, _seed_prompt),
    ("self_system_prompt", self_tools.self_system_prompt,
     {"bot_id": "sample-reviewer", "action": "edit", "new_prompt": "Review changes.\nReport findings."}, _seed_prompt),
    ("self_tail", self_tools.self_tail, {"bot_id": "sample-reviewer", "count": 2}, _seed_tail),
    ("self_recap", _legacy_recap, {}, lambda monkeypatch: None),
    ("self_fwd", _legacy_fwd, {}, _seed_fwd),
    ("agent_context_reset", inter_bot_tools.agent_context_reset,
     {"bot_id": "sample-reviewer", "user_id": "sample-user", "session_policy": "reset_without_history"}, _seed_reset),
    ("agent_context_compact", inter_bot_tools.agent_context_compact,
     {"bot_id": "sample-reviewer", "sender_bot_id": "sample-coder", "idempotency_key": "compact-1"}, _seed_compact),
    ("bots_send_message", inter_bot_tools.send_message_to_bot,
     {"target_bot_id": "sample-reviewer", "message": "TASK-11: please review the change.",
      "sender_bot_id": "sample-coder", "task_id": "TASK-11"}, _seed_deliveries),
    ("bots_deliveries_list", inter_bot_tools.list_deliveries, {"task_id": "TASK-11"}, _seed_deliveries),
    ("bots_delivery_get", inter_bot_tools.get_delivery, {"delivery_id": "delivery-1"}, _seed_deliveries),
    ("sessions_list", _session_tools.list_sessions, {"bot_id": "sample-coder"}, _seed_sessions),
    ("sessions_get", _session_tools.get_session, {"bot_id": "sample-coder", "session_id": "session-1"}, _seed_sessions),
    ("sessions_get_active", _session_tools.get_active_session, {"bot_id": "sample-coder"}, _seed_sessions),
    ("messages_get_by_id", _server.get_message_by_id,
     {"bot_id": "sample-coder", "message_id": "00000002", "before": 1, "after": 1}, _seed_messages),
    ("messages_preview_recent", _server.preview_recent_messages, {"bot_id": "sample-coder", "count": 2},
     _seed_messages),
    ("schedule_wakeup", _schedule_tools.schedule_wakeup,
     {"message": "Check CI.", "for_user": False, "in_minutes": 30, "task_id": "TASK-11", "idempotency_key": "ci-check"}, _seed_schedules),
    ("schedule_wakeup", _schedule_tools.schedule_wakeup, {"action": "list"}, _seed_schedules),
    ("ops_approvals_list", _grant_tools.ops_approvals_list, {}, _seed_approvals),
    ("ops_approvals_get", _grant_tools.ops_approvals_get, {"request_id": "apr-2"}, _seed_approvals),
    ("ops_approval_resolve", _grant_tools.ops_approval_resolve,
     {"request_id": "apr-2", "decision": "approve", "reason": "Safe to restart now."}, _seed_approvals),
    ("ops_approval_withdraw", _grant_tools.ops_approval_withdraw,
     {"request_id": "apr-3", "reason": "No longer needed."}, _seed_approvals),
    ("notify_user", _notify_tools.notify_user,
     {"bot_id": "sample-coder", "title": "Build finished", "message": "The sample build passed.",
      "link": "/tasks/TASK-11"}, _seed_notify),
    ("notifications_list", _notify_tools.notifications_list, {"bot_id": "sample-coder", "limit": 5}, _seed_notify),
    ("monitors_list", _monitor_tools.monitors_list, {}, _seed_monitors),
    ("monitors_test", _monitor_tools.monitors_test, {"monitor": "sample.disk"}, _seed_monitors),
    ("monitors_mute", _monitor_tools.monitors_mute, {"monitor": "sample.disk", "minutes": 30}, _seed_monitors),
    ("monitors_upsert", _monitor_tools.monitors_upsert,
     {"definition": {"slug": "sample.api", "name": "Sample API", "group": "Core", "kind": "http",
                     "target": "http://api.example.test/health"}}, _seed_monitors),
    ("web_search", _search_tools.web_search, {"query": "widget guide", "source": "web", "depth": "quick"}, _seed_web),
    ("attachment_get", _attachment_tools.attachment_get, {"ref": "ma_sampleimage"}, _seed_attachment),
    ("ops_quiesce_ack", _ops_tools.ops_quiesce_ack,
     {"status": "stopping", "note": "Resume the sample check."}, _seed_ack),
    ("profile", _profile_tools.profile, {"action": "list", "entity_type": "user", "entity_id": "sample"}, _seed_profile),
    ("profile", _profile_tools.profile,
     {"action": "get", "entity_type": "user", "entity_id": "sample", "key": "timezone"}, _seed_profile),
    ("media_lookup", _media_tools.media_lookup, {"query": "Blue Relay"}, _seed_lookup),
    ("media_add", _media_tools.media_add, {"kind": "movie", "query": "Blue Relay", "search_now": False}, _seed_media_add),
    ("media_add", _media_tools.media_add, {"kind": "series", "query": "Blue Relay", "search_now": False}, _seed_media_add),
    ("media_queue", _media_tools.media_queue, {}, _seed_media_reads),
    ("media_history", _media_tools.media_history, {}, _seed_media_reads),
    ("media_pipeline_status", _media_tools.media_pipeline_status, {"query": "Blue Relay"}, _seed_media_reads),
    ("media_library_stats", _media_tools.media_library_stats, {}, _seed_media_reads),
    ("home_audio_devices", _audio_tools.home_audio_devices, {}, _seed_devices),
    ("home_look_at", _look_at_tools.home_look_at, {"bot_id": "sample"}, _seed_look_at),
    ("speech_generate", _audio_tools.speech_generate,
     {"text": "Widget ready", "bot_id": "sample", "voice": "test-voice"}, _seed_speech),
    ("context_recall", _recall_tools.context_recall,
     {"request": {"query": "why the blue relay theme", "sources": ["messages"]}}, _seed_recall),
    ("secret_show", _secret_tools.secret_show,
     {"name": "sample-router", "label": "Sample router", "username": "sample-admin"}, _seed_secret_show),
]


async def _call(name: str, fn: Callable[..., Any], args: dict[str, Any]) -> dict[str, Any]:
    store = SimpleNamespace(compile_bundle=lambda: SimpleNamespace(policies=[]), record_decision=lambda **k: None)
    server = CatalogFastMCP("tool-golden", approval_store_provider=lambda: store,
                            bot_policy_resolver=_Resolver())
    access = mcp.bot_access.kinds.get(name, Access.NOT_HISTORY)  # a retired tool has none
    # Match attachment_tools: image blocks aren't JSON-serializable.
    if name == "attachment_get":
        server.add_tool(fn, name=name, access=access, structured_output=False)
    else:
        server.add_tool(fn, name=name, access=access)
    async with Client(server, mode="legacy") as client:
        result = await client.call_tool(name, args)
    assert not result.is_error, result.content
    text, structured = BawtHubMcpClient._result_parts(result)
    agent = (structured if structured is not BawtHubMcpClient._ABSENT
             else [{"type": "text", "text": b.text} for b in result.content if getattr(b, "text", None)])
    return {"tool": name, "args": args, "chat": text, "agent": agent}


def _generate(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    out = []
    for name, fn, args, seed in CASES:
        with monkeypatch.context() as patch:
            seed(patch)
            out.append(asyncio.run(_call(name, fn, args)))
    return out


def test_tool_results_match_the_committed_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: False)
    generated = _generate(monkeypatch)
    rendered = json.dumps({"cases": generated}, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if os.environ.get("LLM_BAWT_UPDATE_TOOL_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(rendered)
    assert GOLDEN.exists(), "no golden yet: run with LLM_BAWT_UPDATE_TOOL_GOLDEN=1"
    assert GOLDEN.read_text() == rendered, (
        "A tool result's shape changed. Regenerate with LLM_BAWT_UPDATE_TOOL_GOLDEN=1, then copy "
        "tests/fixtures/tool_result_golden.json to BawtHub frontend/src/app/chat/toolResults/"
        "backendGolden.json so the card contract test checks the new shape.")
