"""TASK-2370: the dangerous llm-bawt writes need BawtHub's service bearer.

Approval resolution and policy writes, ops catalog writes and dispatch, model
catalog writes, integration credentials and provider connections were open to
any LAN caller. The set below is the contract BawtHub's proxy allowlist mirrors
(frontend/server/lib/auth/operatorBearer.ts); a route added to or dropped from
it must change both sides.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from llm_bawt.bawthub_auth.service_token import TokenCheck
from llm_bawt.service.routes import (
    approval_policies,
    guidance,
    integrations,
    mcp_servers,
    model_catalog,
    nextcloud,
    nextcloud_setup,
    ops,
    providers,
    search_settings,
    service_auth,
    skills,
)
from llm_bawt.service.routes.service_auth import require_mutation_service_token, require_service_token

ROUTERS = (approval_policies, ops, model_catalog, mcp_servers, nextcloud_setup, nextcloud,
           integrations, providers, guidance, skills, search_settings)

PROTECTED = {
    ("PUT", "/v1/search/settings"),
    ("POST", "/v1/search/providers/{provider_id}/test"),
    ("POST", "/v1/tool-approval-policies"),
    ("POST", "/v1/tool-approval-policies/seed-defaults"),
    ("PATCH", "/v1/tool-approval-policies/{policy_id}"),
    ("DELETE", "/v1/tool-approval-policies/{policy_id}"),
    ("POST", "/v1/admin/reload-tool-approval-policies"),
    ("GET", "/v1/tool-approval-requests"),
    ("POST", "/v1/chat/approvals/{request_id}/resolve"),
    ("POST", "/v1/ops/operations"),
    ("PATCH", "/v1/ops/operations/{slug}"),
    ("POST", "/v1/ops/operations/{slug}/soft-delete"),
    ("POST", "/v1/ops/operations/{slug}/enable"),
    ("POST", "/v1/ops/seed-defaults"),
    ("GET", "/v1/ops/catalog-proposals"),
    ("POST", "/v1/ops/catalog-proposals/{batch_id}/decide"),
    ("POST", "/v1/ops/jobs"),
    ("POST", "/v1/ops/jobs/{job_id}/cancel"),
    ("POST", "/v1/ops/jobs/{job_id}/release-holds"),
    ("POST", "/v1/ops/operator-jobs"),
    ("POST", "/v1/ops/host-access"),
    ("PATCH", "/v1/ops/host-access/{host_id}"),
    ("DELETE", "/v1/ops/host-access/{host_id}"),
    ("POST", "/v1/ops/host-access/{host_id}/confirm-host-key"),
    ("POST", "/v1/ops/helper-pcs/pairing"),
    ("PATCH", "/v1/ops/helper-pcs/{helper_id}"),
    ("DELETE", "/v1/ops/helper-pcs/{helper_id}"),
    ("PUT", "/v1/models/catalog/models/{model_key}"),
    ("DELETE", "/v1/models/catalog/models/{model_key}"),
    ("PUT", "/v1/models/catalog/access-paths/{access_key}"),
    ("DELETE", "/v1/models/catalog/access-paths/{access_key}"),
    ("PUT", "/v1/models/catalog/endpoints/{model_key}/{access_key}"),
    ("PATCH", "/v1/models/catalog/endpoints/{model_key}/{access_key}"),
    ("DELETE", "/v1/models/catalog/endpoints/{endpoint_id}"),
    ("PUT", "/v1/integrations/{integration_id}/workspace"),
    ("POST", "/v1/integrations/{integration_id}/workspace/verify"),
    ("PUT", "/v1/integrations/{integration_id}/credentials"),
    ("PUT", "/v1/integrations/{integration_id}/client"),
    ("DELETE", "/v1/integrations/{integration_id}"),
    ("POST", "/v1/integrations/email/test"),
    ("POST", "/v1/integrations/calendar/test"),
    ("PUT", "/v1/integrations/home-assistant/speakers"),
    ("POST", "/v1/integrations/mcp-servers"),
    ("PATCH", "/v1/integrations/mcp-servers/{slug}"),
    ("DELETE", "/v1/integrations/mcp-servers/{slug}"),
    ("PUT", "/v1/integrations/mcp-servers/{slug}/bearer"),
    ("PUT", "/v1/integrations/mcp-servers/{slug}/grants"),
    ("POST", "/v1/integrations/mcp-servers/{slug}/tools"),
    ("POST", "/v1/integrations/mcp-servers/{slug}/connect"),
    ("GET", "/v1/integrations/mcp-servers/{slug}/callback"),
    ("DELETE", "/v1/integrations/mcp-servers/{slug}/connection"),
    ("POST", "/v1/providers/{provider_id}/connect/api-key"),
    ("POST", "/v1/providers/{provider_id}/connect/endpoint"),
    ("DELETE", "/v1/providers/{provider_id}"),
    ("POST", "/v1/providers/claude/accounts"),
    ("PUT", "/v1/providers/github/app-config"),
    ("GET", "/v1/guidance"),
    ("POST", "/v1/guidance/proposals/{proposal_id}/decide"),
    ("POST", "/v1/guidance/runs"),
    ("POST", "/v1/skills/sources"),
    ("POST", "/v1/skills/sources/{source_id}/check"),
    ("POST", "/v1/skills/sources/{source_id}/update"),
    ("POST", "/v1/skills/sources/{source_id}/rollback"),
    ("DELETE", "/v1/skills/sources/{source_id}"),
    # TASK-3999: signing the install in to an account, and the user's own notes and rooms.
    ("POST", "/v1/providers/{provider_id}/connect/start"),
    ("POST", "/v1/providers/{provider_id}/connect/poll"),
    ("POST", "/v1/providers/{provider_id}/login/start"),
    ("POST", "/v1/providers/{provider_id}/login/complete"),
    ("POST", "/v1/providers/{provider_id}/browser/start"),
    ("POST", "/v1/providers/{provider_id}/browser/complete"),
    ("POST", "/v1/providers/{provider_id}/browser/cancel"),
    ("POST", "/v1/integrations/nextcloud-talk/login"),
    ("POST", "/v1/integrations/nextcloud-talk/login/poll"),
    ("POST", "/v1/integrations/nextcloud-talk/bindings/{bot_id}/reconnect"),
    ("POST", "/v1/integrations/nextcloud-talk/bindings/{bot_id}/bootstrap"),
    ("POST", "/v1/integrations/nextcloud-talk/bindings/{bot_id}/bootstrap/complete"),
    ("DELETE", "/v1/integrations/nextcloud-talk"),
    ("DELETE", "/v1/integrations/nextcloud-talk/account"),
    ("DELETE", "/v1/integrations/nextcloud-talk/bindings/{bot_id}"),
    ("POST", "/v1/integrations/{integration_id}/connect"),
    ("POST", "/v1/integrations/{integration_id}/keep/notes"),
    ("DELETE", "/v1/integrations/{integration_id}/keep/notes/{note_id}"),
    ("POST", "/v1/integrations/{integration_id}/keep/notes/{note_id}/replace"),
    ("POST", "/v1/integrations/{integration_id}/keep/notes/{note_id}/permissions"),
    ("POST", "/v1/integrations/{integration_id}/keep/notes/{note_id}/permissions/remove"),
}

#: Every other write in the API: an API key or a bot's signed turn is enough.
#: A new write needs the bearer or a line here, so leaving one open is a choice.
#: One checks the caller itself: ``DELETE /v1/bots/{slug}/profile`` (a bot may
#: delete only a test bot).
OPEN_WRITES = {
    # health
    "POST /v1/maintenance/primary-available",
    # nextcloud
    "POST /webhook/nextcloud",
    # models
    "POST /v1/models/switch",
    "POST /v1/models/reload",
    # botchat
    "POST /v1/botchat/{bot_id}/{user_id}/chat/completions",
    # chat
    "POST /v1/chat/abort",
    "POST /v1/chat/steer",
    "POST /v1/chat/steer/escalate",
    "POST /v1/chat/steer/cancel",
    "POST /v1/chat/tool-result",
    "POST /v1/chat/questions/{question_id}/timeout",
    "POST /v1/chat/questions/{question_id}/answer",
    "POST /v1/chat/questions/answer-spoken",
    "POST /v1/chat/session/reset",
    "POST /v1/chat/completions",
    "POST /v1/chat/head-start",
    # tasks
    "POST /v1/tasks",
    # task_events
    "POST /v1/events/task-changed",
    "POST /v1/events/project-changed",
    "POST /v1/events/health-changed",
    "POST /v1/events/services-changed",
    "POST /v1/events/outside-ai-changed",
    "POST /v1/events/auth-settings-changed",
    "POST /v1/events/notification-changed",
    "POST /v1/events/bot-colors-changed",
    "POST /v1/events/look-at-changed",
    "POST /v1/events/avatar-preset-changed",
    "POST /v1/events/avatar-model-changed",
    "POST /v1/events/avatar-clip-tuning-changed",
    "POST /v1/events/feedback-changed",
    # task_chain
    "POST /v1/task-chain/events",
    # turn_logs
    "POST /v1/turn-logs/egress",
    "POST /v1/turn-logs/identities",
    "POST /v1/turn-changed-files/commit-requested",
    "POST /v1/turn-changed-files/decision",
    # workspace_provenance
    "POST /v1/workspace-provenance",
    # inter_bot_deliveries
    "POST /v1/inter-bot-deliveries",
    "POST /v1/inter-bot-deliveries/batch",
    "POST /v1/inter-bot-deliveries/{delivery_id}/retry",
    "POST /v1/inter-bot-deliveries/{delivery_id}/send-now",
    "POST /v1/inter-bot-deliveries/{delivery_id}/cancel",
    # queue_hold
    "POST /v1/bots/{bot_id}/queue-hold/resume",
    "POST /v1/bots/{bot_id}/queue-hold/cancel-all",
    # side_chat
    "POST /v1/bots/{bot_id}/side",
    "POST /v1/bots/{bot_id}/side/end",
    # agent_context
    "POST /v1/agent-context/reset",
    # usage
    "DELETE PUT /v1/usage/{provider}/balance",
    # jobs
    "POST /v1/jobs/{job_type}/trigger",
    "PATCH /v1/jobs/{job_id}",
    # voice_state
    "POST /v1/state/voice-cloning",
    # release_state
    "POST /v1/state/release-updates",
    # prompt_schedules
    "POST /v1/prompt-schedules/preview",
    "POST /v1/prompt-schedules/resolve-local",
    "POST /v1/prompt-schedules",
    "DELETE PATCH /v1/prompt-schedules/{identifier}",
    "POST /v1/prompt-schedules/{identifier}/pause",
    "POST /v1/prompt-schedules/{identifier}/resume",
    "POST /v1/prompt-schedules/{identifier}/restore",
    "POST /v1/prompt-schedules/{identifier}/run-now",
    "POST /v1/prompt-schedules/{identifier}/runs/{run_id}/cancel",
    "POST /v1/prompt-schedules/{identifier}/runs/{run_id}/dismiss",
    # message_routing
    "PUT /v1/message-routing/config",
    "POST /v1/message-routing/preview",
    "POST /v1/message-routing/route",
    # history_timeline
    "POST /v1/history/timeline/anchors",
    # history_search
    "POST /v1/history/search_all",
    # prompts
    "POST /v1/prompts/seed-defaults",
    "PUT /v1/prompts/{key}/sync-class",
    "PATCH PUT /v1/prompts/{key}",
    "POST /v1/prompts/{key}/validate",
    "POST /v1/prompts/{key}/preview",
    "POST /v1/prompts/{key}/reset",
    "POST /v1/personas",
    "DELETE PATCH PUT /v1/personas/{persona_id}",
    # providers
    "POST /v1/git/commits",
    # settings
    "DELETE PUT /v1/settings",
    "POST /v1/settings/batch",
    "POST /v1/bots",
    "DELETE PATCH PUT /v1/bots/{slug}/profile",
    # ready_tools: the same values /v1/settings writes
    "DELETE PATCH /v1/bots/{slug}/ready-tools",
    "DELETE PATCH PUT /v1/ready-tools/{kind}/{slug}",
    "POST /v1/admin/reload-bots",
    "POST /v1/bots/{slug}/bawthub-cleanup",
    # task_retros
    "POST /v1/task-retros/read",
    # bot_tags
    "POST /v1/bot-tags",
    "DELETE PATCH /v1/bot-tags/{slug}",
    "DELETE PUT /v1/bot-tags/{slug}/instructions",
    "DELETE /v1/bot-tags/{slug}/assignments/{bot}",
    # bot_grants
    "PUT /v1/bot-grants/{tag}/bots/{slug}",
    # bawthub_relay
    "DELETE PATCH POST PUT /v1/bawthub/api/{path:path}",
    "POST /v1/bawthub/task-associations/resolve",
    # houses
    "POST /v1/houses/self/move-in",
    "POST /v1/houses/self/move-out",
    "POST /v1/houses/self/pin",
    # skills
    "DELETE PUT /v1/skills/assignments",
    # setup
    "POST /v1/setup/seed",
    "POST /v1/setup/first-bot",
    # setup_connection
    "POST /v1/setup/connection",
    "DELETE /v1/setup/connection/check",
    # setup_presets
    "POST PUT /v1/setup/bot-presets",
    # sessions
    "POST /v1/sessions",
    "DELETE PATCH /v1/sessions/{session_id}",
    "PUT /v1/sessions/{session_id}/agent-session-key",
    "POST /v1/sessions/{session_id}/activate",
    "POST /v1/sessions/release-agent-sessions",
    # session_continuity
    "POST /v1/sessions/{session_id}/continuity-receipt",
    # session_presence: ends only an owned private one, as DELETE above can
    "POST /v1/sessions/{session_id}/presence",
    # approval_policies
    "POST /v1/tool-approval-policies/preview",
    # content_provenance
    "POST /v1/agent-content/exposure",
    # ops_approvals
    "POST /v1/ops-approvals/{request_id}/resolve",
    "POST /v1/ops-approvals/{request_id}/withdraw",
    # profiles
    "DELETE PATCH /v1/profiles/attribute/{attribute_id}",
    "DELETE PUT /v1/profiles/bot/{slug}/portrait",
    "POST /v1/profiles/bot/{slug}/portrait/undo",
    "PATCH /v1/profiles/{entity_type}/{entity_id}",
    "POST /v1/profiles/attribute",
    # recall_completion
    "POST /v1/llm/recall-complete",
    "POST /v1/llm/search-complete",
    # transcript_cleanup
    "POST /v1/llm/transcript-cleanup",
    # bot_prompt: returns text for the form, stores nothing
    "POST /v1/bots/prompt/write",
    # llm
    "POST /v1/llm/complete",
    # media_handoff
    "POST /v1/media/local-video/handoff/offer",
    "POST /v1/media/local-video/handoff/confirm",
    "POST /v1/media/local-video/handoff/resume-video",
    "POST /v1/media/local-video/handoff/claims/resolve",
    "POST /v1/media/local-video/handoff/restore/offer",
    "POST /v1/media/local-video/handoff/restore/confirm",
    # media
    "POST /v1/media/local-video/model/install",
    "DELETE /v1/media/local-video/model",
    "POST /v1/media/prompts/expand",
    "POST /v1/media/generations",
    "DELETE /v1/media/generations/{gen_id}",
    # uploads
    "POST /v1/uploads",
    "DELETE /v1/uploads/{asset_id}",
    # working_memory
    "DELETE PATCH /v1/working-memory/{bot_id}/{user_id}/{item_id}",
    # workspace
    "POST /v1/workspace/clone",
    # playground
    "POST /v1/playground/{artifact_id}/open",
    "POST /v1/playground/{artifact_id}/close",
    "POST /v1/playground/batch",
    "POST /v1/playground/{artifact_id}/saved",
    "POST /v1/playground/{artifact_id}/state",
    "POST /v1/playground/{artifact_id}/approve",
    "POST /v1/playground/{artifact_id}/delete",
    # ui_navigation
    "POST /v1/ui/navigate/{request_id}/ack",
    "POST /v1/ui/call-setting/{request_id}/answer",
    # computer_control
    "POST /v1/ui/computer/{request_id}/reply",
    # bawthub_auth_secrets
    "POST /v1/bot-secrets",
    "POST /v1/bot-secrets/{short_name}/show",
    # topic_reports: one person's own daily report
    "PUT /v1/topic-reports/{bot_id}",
    "PUT /v1/topic-reports/{bot_id}/phone-offer",
    "POST /v1/topic-reports/{bot_id}/retry",
    "POST /v1/topic-reports/{bot_id}/find-stories",
    "POST /v1/topic-reports/{bot_id}/opened/{report_id}",
    # dreams: takes the calling bot's signed turn, saves nothing
    "POST /v1/dreams/now",
    # computer_access: not open; require_person takes only the bearer, never a bot
    "PUT /v1/admin/computer-access",
    "POST /v1/admin/computer-access/dismiss",
    # browser_access: the same, and only the actor's own browser
    "PUT /v1/admin/browser-access",
    # away_network: the same
    "POST /v1/admin/away-network/changed",
    # page_handoffs: the same, and only for the user the page waits for
    "POST /v1/admin/page-handoffs/{handoff_id}/input",
    "POST /v1/admin/page-handoffs/{handoff_id}/end",
    # backup_key: not open; require_web_server takes the bearer, never a bot or another key
    "POST /v1/internal/backup-key/file",
    "POST /v1/internal/backup-key/confirm",
    # takes the calling bot's signed turn; asks, never changes the switch
    "POST /v1/computer-access/requests",
}


def _app() -> FastAPI:
    app = FastAPI()
    for module in ROUTERS:
        app.include_router(module.router)
    return app


def _guarded(route: APIRoute) -> bool:
    return any(dep.call is require_service_token for dep in route.dependant.dependencies)


def test_exactly_the_dangerous_routes_need_the_bearer():
    guarded = {(method, route.path) for route in _app().routes if isinstance(route, APIRoute)
               for method in route.methods if _guarded(route)}
    assert guarded == PROTECTED


def test_every_other_write_is_open_on_purpose():
    from llm_bawt.service.api import app

    open_writes: dict[str, set[str]] = {}
    for route in app.routes:
        if isinstance(route, APIRoute) and not {require_service_token, require_mutation_service_token} & {
                dep.call for dep in route.dependant.dependencies}:
            for method in route.methods - {"GET", "HEAD"}:
                open_writes.setdefault(route.path, set()).add(method)
    assert {f"{' '.join(sorted(methods))} {path}" for path, methods in open_writes.items()} == OPEN_WRITES


def test_bridge_and_browser_reads_stay_open():
    # Bridges fetch the policy bundle; the UI and agents read the catalogs.
    open_reads = {("GET", "/v1/tool-approval-policies/bundle"), ("GET", "/v1/ops/operations"),
                  ("GET", "/v1/models/catalog/endpoints"), ("GET", "/v1/integrations")}
    routes = {(method, route.path): route for route in _app().routes if isinstance(route, APIRoute)
              for method in route.methods}
    assert all(not _guarded(routes[key]) for key in open_reads)


@pytest.mark.parametrize("method, path", sorted(PROTECTED))
def test_protected_route_refuses_a_caller_without_the_bearer(monkeypatch, method, path):
    monkeypatch.setattr(service_auth, "service_token_source",
                        lambda: SimpleNamespace(check=lambda header: TokenCheck.INVALID))
    url = path.format(policy_id="p", request_id="r", slug="s", job_id="j", model_key="m",
                      access_key="a", endpoint_id="e", integration_id="unraid", provider_id="openai-api", host_id="h", helper_id="1",
                      proposal_id="1", source_id="s", batch_id="b", bot_id="b", note_id="n")
    response = TestClient(_app()).request(method, url)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
