"""Catalog size, semantic compatibility, skill discovery and dispatch contracts."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import tiktoken
from mcp.server.mcpserver import MCPServer as FastMCP

from llm_bawt.mcp_server.approval_interceptor import ApprovalAwareFastMCP
from llm_bawt.mcp_server.bot_access_manifest import APP_INTERNAL_TOOLS
from llm_bawt.mcp_server import catalog
from llm_bawt.mcp_server.catalog import (
    ALWAYS_LOAD_META, PUBLISHED_FIELDS, SERVICE_ONLY_TOOLS, CatalogFastMCP,
    always_loaded_tools, compact_schema, published_schema,
)
from llm_bawt.setting_definitions import SETTING_DEFINITIONS

PRELOAD_TOKEN_CEILING = 4050  # TASK-2972: measured 3,859 for the 11 defaults, +5%
from llm_bawt.mcp_server.catalog_contracts import OPTIONAL_TOOLS, TOOL_SUMMARIES, tool_reference
from llm_bawt.mcp_server.server import mcp


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_catalog_covers_every_registered_tool_without_changing_validation():
    registered = await FastMCP.list_tools(mcp)
    assert set(TOOL_SUMMARIES) == {tool.name for tool in registered} | OPTIONAL_TOOLS
    # TASK-2874: app-internal tools stay registered for the app but are never listed.
    assert APP_INTERNAL_TOOLS <= {tool.name for tool in registered}
    original = [tool for tool in registered if tool.name not in APP_INTERNAL_TOOLS]
    compact = await mcp.list_tools()
    hidden = SERVICE_ONLY_TOOLS | APP_INTERNAL_TOOLS
    visible = [tool for tool in original if tool.name not in hidden]
    assert [tool.name for tool in visible] == [tool.name for tool in compact]
    for before, after in zip(visible, compact, strict=True):
        assert after.input_schema == published_schema(after.name, compact_schema(before.input_schema))
        # Everything outside the presentation fields stays identical; _meta
        # carries only the core always-load flag (TASK-2970).
        excluded = {"description", "input_schema", "meta"}
        assert before.model_dump(exclude=excluded) == after.model_dump(exclude=excluded)
        assert after.description.endswith(f"Details: {tool_reference(after.name)}.")
    # Reading discovery must not mutate FastMCP's actual validator schemas.
    assert registered == await FastMCP.list_tools(mcp)
    # TASK-1222 intentionally wraps both entry points. Preserve the approval
    # superclass, and prove delegation below rather than requiring method identity.
    assert CatalogFastMCP.__bases__ == (ApprovalAwareFastMCP,)


@pytest.mark.anyio
async def test_authorization_adapters_still_delegate_both_approval_entry_points(monkeypatch):
    calls = []

    async def ordinary(self, name, arguments, context=None):
        calls.append(("ordinary", name, arguments))
        return "ordinary-result"

    async def approved(self, name, arguments, **kwargs):
        calls.append(("approved", name, arguments, kwargs))
        return "approved-result"

    monkeypatch.setattr(ApprovalAwareFastMCP, "call_tool", ordinary)
    monkeypatch.setattr(ApprovalAwareFastMCP, "call_approved_tool", approved)
    server = CatalogFastMCP("contract")
    assert await server.call_tool("unregistered", {"x": 1}) == "ordinary-result"
    assert await server.call_approved_tool("unregistered", {"x": 2}, expected_invocation_hash="h") == "approved-result"
    assert calls == [("ordinary", "unregistered", {"x": 1}),
                     ("approved", "unregistered", {"x": 2}, {"expected_invocation_hash": "h"})]


def test_schema_compaction_preserves_title_fields_and_arbitrary_data():
    schema = {
        "title": "Root generated title", "type": "object",
        "properties": {
            "title": {"title": "Title annotation", "type": "string", "minLength": 1},
            "payload": {"type": "object", "default": {"title": "KEEP"},
                        "const": {"title": "KEEP"}, "examples": [{"title": "KEEP"}]},
            "optional": {"anyOf": [{"title": "String", "type": "string"}, {"type": "null"}], "default": None},
            "ref": {"$ref": "#/$defs/Row"},
        },
        "required": ["title"], "additionalProperties": False,
        "$defs": {"Row": {"title": "Row", "type": "object", "properties": {"title": {"type": "string"}}}},
        "description": "KEEP semantic description",
    }
    before = deepcopy(schema)
    result = compact_schema(schema)
    assert schema == before
    assert "title" not in result
    assert "title" in result["properties"]
    assert result["properties"]["title"] == {"type": "string", "minLength": 1}
    assert result["properties"]["payload"] == before["properties"]["payload"]
    # TASK-2972: nullable filler is published-only; registered validation keeps it.
    assert result["properties"]["optional"] == {"type": "string"}
    assert result["properties"]["ref"] == {"$ref": "#/$defs/Row"}
    assert result["required"] == ["title"]
    assert result["additionalProperties"] is False
    assert "title" in result["$defs"]["Row"]["properties"]
    assert "title" not in result["$defs"]["Row"]
    assert result["description"] == schema["description"]


def test_nested_schema_keywords_and_data_are_distinct():
    schema = {
        "dependentSchemas": {"title": {"title": "annotation", "properties": {"title": {"type": "string"}}}},
        "patternProperties": {"title": {"title": "annotation", "type": "string"}},
        "if": {"title": "annotation", "const": {"title": "data"}},
        "then": {"not": {"title": "annotation", "enum": [{"title": "data"}]}},
        "items": [{"title": "annotation", "type": "string"}],
        "prefixItems": [{"title": "annotation", "type": "integer"}],
    }
    result = compact_schema(schema)
    assert "title" in result["dependentSchemas"]
    assert "title" not in result["dependentSchemas"]["title"]
    assert result["patternProperties"]["title"] == {"type": "string"}
    assert result["if"] == {"const": {"title": "data"}}
    assert result["then"]["not"] == {"enum": [{"title": "data"}]}
    assert result["items"] == [{"type": "string"}]
    assert result["prefixItems"] == [{"type": "integer"}]


@pytest.mark.anyio
async def test_task_outcome_guidance_survives_catalog_compaction():
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for name in ("tasks_create", "tasks_update"):
        field = tools[name].input_schema["properties"]["outcome"]
        for wording in ("What changed", "1-3 plain sentences", "400 chars",
                        "No task IDs", "receipts", "tests", "file names",
                        "review steps", "response/check_links"):
            assert wording in field["description"]


DEFAULT_PRELOAD = frozenset(SETTING_DEFINITIONS["mcp_always_loaded_tools"].default["default"])


@pytest.mark.anyio
async def test_only_configured_tools_are_always_loaded(monkeypatch):
    async def preload():
        return DEFAULT_PRELOAD
    monkeypatch.setattr(catalog, "resolve_always_loaded", preload)
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    assert DEFAULT_PRELOAD <= set(tools)
    loaded = {name for name, tool in tools.items()
              if (tool.meta or {}).get(ALWAYS_LOAD_META) is True}
    assert loaded == DEFAULT_PRELOAD
    wire = tools["tasks_board"].model_dump(by_alias=True, exclude_none=True)
    assert wire["_meta"] == {ALWAYS_LOAD_META: True}
    enc = tiktoken.get_encoding("cl100k_base")
    core_tokens = sum(len(enc.encode(json.dumps(tools[name].model_dump(
        by_alias=True, exclude_none=True)))) for name in DEFAULT_PRELOAD)
    # TASK-2972: measured 11-tool total after the filler strip, plus ~5%.
    assert core_tokens < PRELOAD_TOKEN_CEILING, core_tokens


def test_preload_set_union_of_tags_sorted_and_capped():
    config = {"default": ["tasks_board"], "coder": ["b", "a"], "reviewer": ["a", "c"]}
    assert always_loaded_tools(config, {"coder", "reviewer"}) == {"a", "b", "c"}
    assert always_loaded_tools(config, {"coordinator"}) == {"tasks_board"}
    assert always_loaded_tools(config, set()) == {"tasks_board"}
    assert always_loaded_tools({}, set()) == DEFAULT_PRELOAD
    big = {"coder": [f"t{i:02d}" for i in range(40)]}
    assert len(always_loaded_tools(big, {"coder"})) == catalog.MAX_ALWAYS_LOADED


@pytest.mark.anyio
async def test_preload_never_raises_and_keeps_last_good(monkeypatch):
    import threading
    import llm_bawt.runtime_setting_resolution as rsr

    def bad_caller(*_):
        raise RuntimeError("expired header")
    monkeypatch.setattr(catalog, "trusted_caller", bad_caller)
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting",
                        lambda *_a, **_k: {"default": ["x"]})
    catalog._last_resolved.clear()
    assert await catalog.resolve_always_loaded() == {"x"}

    def db_down(*_a, **_k):
        raise RuntimeError("db")
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting", db_down)
    assert await catalog.resolve_always_loaded() == {"x"}  # last good, not the code default

    release = threading.Event()

    def db_stalled(*_a, **_k):
        release.wait(5)
        return {"default": ["y"]}
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting", db_stalled)
    monkeypatch.setattr(catalog, "PRELOAD_RESOLVE_TIMEOUT", 0.05)
    assert await catalog.resolve_always_loaded() == {"x"}  # timeout keeps last good
    release.set()  # let the abandoned worker thread finish before teardown
    catalog._last_resolved.clear()
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting", db_down)
    assert await catalog.resolve_always_loaded() == DEFAULT_PRELOAD


def test_published_schema_drops_null_filler_but_validation_accepts_null():
    schema = {"type": "object", "properties": {
        "a": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None,
              "description": "d"},
        "b": {"type": "boolean", "default": False},
        "c": {"type": "integer", "default": 3},
        "d": {"type": "integer", "default": 0},
    }, "required": []}
    out = compact_schema(schema)["properties"]
    assert out["a"] == {"type": "string", "description": "d"}
    assert out["b"] == {"type": "boolean"}
    assert out["c"]["default"] == 3
    assert out["d"]["default"] == 0  # 0 == False, but it is a real default


@pytest.mark.anyio
async def test_explicit_null_still_validates_on_collapsed_field():
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    assert "anyOf" not in json.dumps(tools["tasks_update"].input_schema["properties"]["status"])
    registered = {t.name: t for t in await FastMCP.list_tools(mcp)}
    status = registered["tasks_update"].input_schema["properties"]["status"]
    assert {"type": "null"} in status["anyOf"]

    toy = CatalogFastMCP("toy")
    seen = []

    @toy.tool(name="toy_optional")
    async def toy_optional(value: str | None = None) -> str:
        seen.append(value)
        return "ok"
    listed = {t.name: t for t in await toy.list_tools()}
    assert listed["toy_optional"].input_schema["properties"]["value"] == {"type": "string"}
    await FastMCP.call_tool(toy, "toy_optional", {"value": None})
    assert seen == [None]


@pytest.mark.anyio
async def test_catalog_token_budgets():
    encoder = tiktoken.get_encoding("o200k_base")
    # Optional tools have separate budgets; do not loosen the default cap.
    tools = [tool for tool in await mcp.list_tools() if tool.name not in OPTIONAL_TOOLS]
    descriptions = [len(encoder.encode(tool.description or "")) for tool in tools]
    # TASK-2121: the user required their "finished" definition verbatim in
    # ops_quiesce_ack's description, so that one tool has its own cap.
    # TASK-3553 added "needs no wake-up of its own" for a stopping ack.
    exempt = {"ops_quiesce_ack": 313}
    for tool, size in zip(tools, descriptions):
        assert size <= exempt.get(tool.name, 100), f"{tool.name}: {size} description tokens"
    # x_counts + x_search relevancy/operator hints: measured 3,251 (was <=3,200).
    # TASK-1147 adds two review tools: measured 3,380 description tokens.
    # TASK-1210: isolated recall + missing TASK-1202 routing contract reconciled.
    # Measured 100 tools, 3,482 description tokens (warnings retained).
    # TASK-1239: compact bots_deliveries_list filter contract: 3,514 (+32).
    # TASK-1233: ops_quiesce_ack (held turns answer a quiesce): 3,545 (+31).
    # TASK-1281: working_memory_list/create/update (CAS, idempotency and cap
    # contract stated in-band so agents don't need the reference): 3,680 (+135).
    # TASK-1323: messages_find (cards, facets, handle paging, status set in-band
    # so agents don't need the reference to page or narrow): 3,734 (+54).
    # TASK-1368: the user's BLOCKED rule in-band on tasks_create, pointer on
    # tasks_update (misused BLOCKED pages the user): 3,797 (+63).
    # TASK-1374: visually confirmable REVIEW vs coordinator-verified closure:
    # 3,819 (+22).
    # TASK-1380: tasks_list names the user's focus list and where to change it:
    # 3,834 (+15). tasks_update stays at 97; its focus args are typed.
    # TASK-1380: tasks_list names archived=false (tasks_list now exactly 100):
    # 3,842 (+8).
    # TASK-1400: bots_list_available names its live state and tag filter:
    # 3,860 (+18). One call answers "who is busy/queued/held" for every bot.
    # TASK-1431: bots_send_message names steer_only and keyed targets fan-out:
    # 3,874 (+14). Both change what one call may do, so they stay in-band.
    # TASK-1460: tasks_board (the board's lanes as /tasks/board draws them):
    # 3,911 (+37).
    # TASK-1318: self_system_prompt says pinned sessions (Claude Code, Codex)
    # get edits at the next boundary, unpinned bots next turn: 3,914 (+3).
    # TASK-1323: messages_context (both anchor forms, offset and cursors
    # in-band; replaces hand-written session SQL and get_by_id windows):
    # 3,974 (+60).
    # TASK-1521: bots_profile_patch (CAS, private refusal and rollback stated
    # in-band; replaces hand-written curl PATCHes of other bots): 4,024 (+50).
    # TASK-1521: bots_profile_patch names the own-tags refusal: 4,027 (+3).
    # TASK-1526: the image attach policy and opt-out on tasks_create, the
    # linked turn's images on tasks_update: 4,058 (+31). Bots attach what
    # they were shown instead of each task bot re-capturing it.
    # TASK-1555: the bulky lookups (tasks_list, tasks_search_semantic,
    # messages_search_all, memory_search_all) name the cheaper tool first and
    # tasks_board says it is where active-work lookups start: 4,125 (+67).
    # One avoided default tasks_list call (~13k chars) pays for it.
    # TASK-1557: context_recall names its new default (tasks) and the two
    # opt-in depths, task_details and tool_args: 4,136 (+11). Without them a
    # caller can't know reviews, steps and commands are searchable.
    # TASK-1531: notify_user (the when-to-notify policy stated in-band, so a
    # bot sees it on the one schema it loads): 4,255 (+68).
    # TASK-1585: the turn-log digest tool was removed: 4,204 (-51).
    # TASK-1609: bots_grant_set (who may grant and the own/private refusals
    # in-band, so a coordinator ordains approvers without a raw route): 4,253 (+49).
    # TASK-1609: ops_approvals_list / ops_approval_resolve (a grant holder
    # decides other bots' ops cards; own-request and race refusals in-band): 4,330 (+77).
    # TASK-1615 slice 2: tasks_reviews_resolve_finding (settle one non-Blocker
    # finding; the three resolutions in-band): 4,367 (+37).
    # TASK-1659: browser_check_session (bots' only way into a sign-in-on
    # BawtHub browser; the bearer warning in-band): 4,403 (+36).
    # TASK-1661: ops_approvals_get (an approval notice names a request id the
    # capped listing may not reach; the reason-privacy rule in-band): 4,439 (+36).
    # TASK-1719: schedule_wakeup (durable wake-ups; "instead of CronCreate"
    # in-band, since session-only harness timers die on /new and restarts): 4,499 (+60).
    # TASK-1781: compact task defaults and lossless detail/next-page guidance:
    # 4,546 (+47). Huge history now stays behind explicit bounded reads.
    # TASK-1778: explicit trusted-user history read/mutation ownership (+13).
    # TASK-1151: ops_list_operations slug= detail (compact list rows) (+3).
    # TASK-2118: self_house (a bot moves itself into a free house or out of its
    # own; the occupied/no-pin rules in-band): 4,606 (+44).
    # TASK-2121: ops_quiesce_ack carries the user's verbatim "finished"/"stopping"
    # definition (he required it in the description): 4,878 (+272).
    # TASK-2115: WAITING joins the status enum on tasks_list (+1).
    # TASK-1343: steps_set says an empty list needs clear=true (+2).
    # TASK-1581: bots_profile_patch names agent backend+config (+5): 4,886.
    # TASK-1389: requester-only ops_approval_withdraw (+38): 4,924; no approval grant.
    # TASK-471: attachment_get loads an uploaded image by reference (+35): 4,959.
    # TASK-1755: one scoped tool_calls lookup; args hygiene caveat and opt-in
    # results are call-critical. Measured 5,036 (+77).
    # TASK-1538: usage_utility_rollup, utility-model token use (+36): 5,072.
    # TASK-2190: playground_send, one-time-view artifacts for the user (+32): 5,104.
    # TASK-1534: activity_get names its change history and cursor (+1): 5,105.
    # TASK-2279: messages_forget, one owner-scoped select/ignore/memory delete (+31): 5,136.
    # TASK-434: steps_reorder adds a bounded typed adapter and preservation/
    # partial-order caveats. Measured descriptions: 5,158.
    # TASK-1712: monitors_list/upsert/mute/test over BawtHub monitors (+115): 5,273.
    # TASK-2569: host_access_list, historical registration and login evidence (+55).
    # TASK-2626: ui_navigate moves the user's app view beside the chat (+40): 5,368.
    # TASK-2630: ops_catalog_edit, bot-proposed catalog edits the user approves (+44): 5,412.
    # TASK-2773: bots_send_message names the auto default (steers only the
    # same task_id) and steer_or_idle, since the default changed (+14): 5,426.
    # TASK-2796: pdf_convert, a media PDF to Markdown + figure images (+42): 5,468.
    # TASK-2808: companion_memory_search, a bot's own moments and digests (+40): 5,508.
    # TASK-2839: bots_send_message leads with "Send a message to another bot"
    # so plain-words tool_search finds it (+7): 5,515.
    # TASK-3871: secret_show, a stored secret shown on a chat card (+61): 5,576.
    # TASK-3929: tasks_board names rows=finished, the day's finished cards, so
    # no bot goes to SQL for "what did you all do today" (+26): 5,602.
    # TASK-3948: playground_read, a bot lists and reads the user's Playground (+46): 5,648.
    # TASK-3790: computer_use, see and use the user's computer; the pixel, key and
    # untrusted-screen rules are call-critical (+69): 5,717.
    assert sum(descriptions) <= 5717, f"Descriptions grew to {sum(descriptions)} tokens"
    definitions = [{"name": f"mcp__bawthub__{t.name}", "description": t.description or "", "input_schema": t.input_schema} for t in tools]
    total = len(encoder.encode(json.dumps(definitions, ensure_ascii=False, separators=(",", ":"))))
    # TASK-900: explicit X search adds ~160 tokens; measured catalog 11,239.
    # Keep its paid-call warning and typed time/pagination fields intact.
    # x_counts tool + x_search sort_order/include_authors: measured 11,425.
    # TASK-1047 self_model (+146 tokens incl. typed action enum): measured 11,618.
    # TASK-1082: optional one-word session rotation key adds eight schema tokens.
    # Measured compact catalog: 11,626 (+8 over the previous 11,618).
    # TASK-1126: task/step/project id args say "ID (cuid)" instead of the wrong
    # "UUID" and accept TASK-N refs. Measured compact catalog: 11,645 (+19).
    # TASK-1147: review list/add typed schemas and attribution guidance: 11,945.
    # TASK-1188: accepted rotation pointer flag adds 12 typed-schema tokens.
    # TASK-1210: measured typed recall schema + existing routing registration.
    # TASK-1239: bots_deliveries_list bot_id/active_only/task_id/since_minutes/
    # include_chat filters: 12,520 (+116). One filtered call replaces paired
    # ~10k-token full-receipt calls, so the schema growth pays for itself.
    # TASK-1233: ops_quiesce_ack (status + optional note): 12,611 (+91).
    # TASK-1313: step status enum on steps_add/steps_set/tasks_create step
    # objects and steps_update.status: 12,683 (+72, ~18 per enum). Invalid
    # statuses used to reach BawtHub as HTTP 500s.
    # TASK-1281: working_memory_list/create/update with the design §6.1 typed
    # fields (status/clear enums, typed Ref objects, CAS revision): 13,451
    # (+768). Typed enums and Ref reject bad writes at the schema boundary.
    # TASK-1281: sessions_rotate include_working_memory flag (WORKING_MEMORY.md
    # 10.1): 13,474 (+23).
    # TASK-1323: messages_find (six optional typed args, speaker enum): 13,691
    # (+217). Replaces chained messages_get/search_all calls when locating.
    # TASK-1368: BLOCKED guidance + blocked_reason on tasks_create/update:
    # 13,796 (+105).
    # TASK-1374: visually confirmable REVIEW vs coordinator-verified closure:
    # 13,818 (+22).
    # TASK-1380: tasks_update focus/focus_position/focus_anchor (typed on/off
    # and placement enums, short field descriptions) + tasks_list focused:
    # 13,982 (+164). One chat call answers or changes the user's focus.
    # TASK-1380: typed archived flag on tasks_update and tasks_list: 14,046
    # (+64). Archiving the Done lane from chat is one call per task.
    # TASK-1400: bots_list_available optional tag + include_state args and the
    # live-state summary: 14,125 (+79). Replaces per-bot health/delivery probes.
    # TASK-1422: typed check_links on tasks_update (REVIEW's "Where to look"):
    # 14,234 (+109). Replaces free-text dev URLs and look steps in response.
    # TASK-1431: bots_send_message targets (selector object or bot list),
    # optional target_bot_id and the summary above: 14,281 (+47). One keyed
    # call replaces N single sends.
    # TASK-1460: tasks_board with the board URL's six filters and a row limit:
    # 14,468 (+187). One call reads the whole board, lanes and counts, in
    # place of a tasks_list call per status.
    # TASK-1249: bots_list_available optional capability filter: 14,499 (+31).
    # Finds a bot by what its role tags can do without naming a custom tag.
    # TASK-1318: self_system_prompt pinned-vs-unpinned edit timing: 14,502 (+3).
    # TASK-1323: messages_context (anchored neighbour window with offset
    # and owner-bound cursors): 14,756 (+254).
    # TASK-1521: bots_profile_patch (bot_id, changes, reason, expected):
    # 14,894 (+138). One audited CAS call replaces a GET + curl PATCH pair.
    # TASK-1526: image_urls / add_image_urls / remove_image_urls /
    # attach_turn_images on tasks_create and tasks_update, plus the attach
    # policy: 15,001 (+107). Task images reach every bot on the task instead of
    # each one re-capturing them with Playwright.
    # TASK-1521: bots_profile_patch summary names the own-tags refusal: 15,004 (+3).
    # TASK-1526: the attach policy moved into the tasks_create/tasks_update
    # summaries the model actually sees: 15,035 (+31).
    # TASK-1555: the description hints above, tasks_list detail flag, and
    # tasks_board's typed view/updated enums and rows scope: 15,170 (+135).
    # An unknown window used to come back as the default board, unannounced.
    # TASK-1557: context_recall's sources enum gains task_details and
    # tool_args, plus the summary above: 15,189 (+19).
    # TASK-1531: notify_user (typed urgency enum, bounded message/title/link/
    # dedupe_key, and the summary above): 15,529 (+232).
    # TASK-1585: the turn-log digest tool was removed: 15,421 (-108).
    # TASK-1609: bots_grant_set (bot_id, tag, granted, bounded reason): 15,540 (+119).
    # TASK-1609: ops_approvals_list, ops_approval_resolve (request_id,
    # decision, bounded reason): 15,707 (+167).
    # TASK-1615: typed findings on tasks_reviews_add (severity enum, title,
    # detail, optional file/line/failure_scenario): 15,828 (+121). Review
    # findings become rows BawtHub groups by severity, not prose to re-parse.
    # TASK-1615 slice 2: rechecks_review_id and typed resolutions on
    # tasks_reviews_add, plus tasks_reviews_resolve_finding: 16,147 (+319).
    # An r2 settles each r1 finding as a row instead of prose, so the popup
    # and Gavel's SHIP check read Blocker state rather than re-parsing reviews.
    # TASK-1615 follow-up: optional finding/resolution entry fields accept
    # null: 16,203 (+56). Strict-schema clients (Codex) send every key, and
    # a forced task="" made BawtHub refuse a FIXED resolution.
    # TASK-1657: tasks_create gains agent_bot_id: 16,224 (+21). Without it
    # create silently dropped the owner a bot asked for.
    # TASK-1659: browser_check_session, no arguments: 16,288 (+64).
    # TASK-1661: ops_approvals_get (request_id): 16,366 (+78).
    # TASK-1719: schedule_wakeup (action enum, message, target, three
    # mutually exclusive timings, timezone, task_id, label, idempotency_key,
    # schedule_id): 16,723 (+357). One durable tool replaces session-only
    # CronCreate timers and hand-built /v1/prompt-schedules curls.
    # TASK-1774: messages_get user_id (context reads scoped to one user's
    # sessions; a bot's partition holds every user's history): 16,744 (+21).
    # TASK-1781: path/offset/budget/cursor/version on both task readers:
    # 17,173 (+429), replacing unbounded 170k+ task dumps.
    # TASK-1778: two optional owner args (+42) and scoped descriptions (+13).
    # TASK-1151: ops_list_operations slug= (+23), so each catalog read drops
    # ~15k chars of descriptions/schemas to compact rows.
    # TASK-1383: role wording ("the user", "a coordinator") replaces names (+35).
    # TASK-2066: notifications_list, read-only bell history for bots (+28).
    # TASK-2083: outcome Field guidance on create/update (+92), measured17,406.
    # TASK-2116: bots_list_available location filter (+46), measured 17,452.
    # TASK-2118: self_house (action enum, optional house): 17,568 (+116). One
    # self-only tool replaces a coordinator PATCHing the bot's house field.
    # TASK-2121: ops_quiesce_ack "finished" status with the user's verbatim
    # definition in its description: 17,898 (+330). Claude bots load the
    # schema only when a quiesce asks them to ack.
    # TASK-2115: waiting_on/waiting_reason on create/update and tasks_board
    # waiting= (typed WAITING kind enum): 18,043 (+145).
    # TASK-1343: steps_set clear flag, so steps=[] can't wipe a checklist by
    # accident: 18,056 (+13).
    # TASK-1581: bots_profile_patch names agent backend+config: 18,061 (+5).
    # TASK-1389: ops_approval_withdraw(request_id, reason): 18,150 (+89).
    # TASK-471: attachment_get(ref, max_images): 18,234 (+84).
    # TASK-1663: step schemas forbid unknown fields (additionalProperties:
    # false on steps_add/steps_set/tasks_create) so they can't vanish: 18,249 (+15).
    # TASK-1755: one list/detail tool with bounded typed selectors, not paired
    # inventory/detail tools. Measured 18,565 (+316); replaces raw DB queries.
    # TASK-1538: usage_utility_rollup, one aggregate read tool: 18,640 (+75).
    # TASK-2190: playground_send (two exclusive sources, typed format enum;
    # lengths checked in code, not schema): 18,808 (+168).
    # TASK-1534: activity_get cursor argument for stable history paging: 18,829 (+21).
    # TASK-2249: bots_list_available detail enum (compact default) and the
    # trimmed-row notes on tasks_board/working_memory_list: 18,869 (+40).
    # TASK-2279: messages_forget selects, ignores and deletes sourced memories
    # in one owner-scoped transaction (optional session_id): 18,997 (+128).
    # TASK-2279: optional user_id on memory_delete, messages_ignore_by_id and
    # messages_restore_ignored so a pinned owner scopes them: 19,060 (+63).
    # TASK-2238: tasks_create check_links (a bot-created REVIEW task requires
    # them, so creating one was impossible): 19,167 (+107).
    # TASK-1825: optional deferrals with typed finding_id/task/scope_step:
    # measured 19,248 (+81). Structured r2 scope evidence replaces prose;
    # a deferred Blocker remains OPEN. No description warnings were removed.
    # TASK-434: steps_reorder(task_id, step_ids: list[str], bot_id), using
    # existing endpoint and flat/deferred tool surface. Measured 19,370.
    # TASK-894: initiative_state hold/resume actions plus defer, resolved_ref
    # and reason args, with the held(423)/deferred(429) stop contract in-band
    # so a woken run parks instead of retrying. Measured 19,438 (+68).
    # TASK-1712: monitors_list/upsert/mute/test, BawtHub monitor read, edit,
    # mute and fresh check through its health API. Measured 19,733 (+295).
    # TASK-2494: image_role, image_captions and replace_current_results on
    # tasks_update/tasks_create, so acceptance shots supersede by round
    # instead of piling up unlabelled. Measured 19,859 (+126).
    # TASK-2395: messages_get context_budget_tokens/context_summary_limit, the
    # bounded agent-history read used by the app's MCP client (schema only, no
    # description text). Measured 19,901 (+42).
    # TASK-2569: host_access_list has no scope or execution arguments (+83).
    # TASK-2625: optional playground_send replaces=<artifact id> revises a sent
    # artifact in place (schema only, no description text). Measured 20,002.
    # TASK-2626: ui_navigate(bot_id, path, reason) moves the user's app view
    # beside the chat and reports whether it did. Measured 20,111 (+109).
    # TASK-2630: ops_catalog_edit(action, slug, items, reason) lets bots hand the
    # user a ready catalog change instead of JSON data entry. Measured 20,315 (+204).
    # TASK-2717: tasks_update release tagging (release, release_components): +89.
    # TASK-2796: pdf_convert(ref, max_pages), one media PDF conversion tool (+60).
    # TASK-2808: companion_memory_search(query, kind enum, since, limit) (+128): 20,592.
    # TASK-2839: bots_send_message leads with "Send a message to another bot" (+2): 20,594.
    assert total <= 20594, f"Catalog grew to {total} tokens; see docs/MCP_TOOL_DESIGN.md"
    assert all("Args:" not in (tool.description or "") for tool in tools)


@pytest.mark.parametrize("name,words", [
    ("tasks_update", ("REVIEW", "COMPLETED", "BUG")),
    ("tasks_list", ("focused=true", "archived=false", "tasks_update edits both")),
    ("tasks_associate_current", ("actually", "mention", "fails closed")),
    ("steps_set", ("ENTIRE", "deleting", "[]")),
    ("tasks_delete", ("Permanently", "CANCELLED")),
    ("projects_delete", ("Permanently", "unassigned")),
    ("messages_clear", ("ALL", "Destructive")),
    ("messages_restore_ignored", ("ALL",)),
    ("messages_remove_last_partial", ("does NOT verify partial",)),
    ("sessions_rotate", ("active thread",)),
    ("self_system_prompt", ("fully replace", "own")),
    ("self_model", ("persistently", "next turn", "when_idle")),
    ("self_tail", ("do not reprint",)),
    ("bots_send_message", ("async", "when_idle", "force never")),
    ("bots_delivery_cancel", ("QUEUED", "cannot abort")),
    ("ops_run", ("Approval/queued is not success", "Never bypass")),
    ("media_add", ("downloading", "first match")),
])
def test_call_critical_warnings_stay_inline(name, words):
    for word in words:
        assert word in TOOL_SUMMARIES[name]


# TASK-1555: a bulky lookup tool names the cheaper one to try first; one
# question once cost a bot ~48k tokens through these.
@pytest.mark.parametrize("name,cheaper", [
    ("tasks_list", ("tasks_board(q=)",)),
    ("tasks_search_semantic", ("tasks_board(q=)",)),
    ("messages_search_all", ("context_recall", "messages_find")),
    ("tasks_board", ("Start here for active work",)),
])
def test_bulky_lookups_name_the_cheaper_tool(name, cheaper):
    for hint in cheaper:
        assert hint in TOOL_SUMMARIES[name]


def test_tool_results_are_compact_json():
    from mcp.types import CallToolResult, ImageContent, TextContent

    from llm_bawt.mcp_server.catalog import compact_call_result

    pretty = TextContent(type="text", text=json.dumps({"a": [1, {"b": "é"}]}, indent=2, ensure_ascii=False))
    image = ImageContent(type="image", data="AA==", mime_type="image/png")
    plain = TextContent(type="text", text="{not json")

    result = compact_call_result(CallToolResult(content=[pretty, image, plain]))
    [compact, untouched_image, untouched_text] = result.content
    assert compact.text == '{"a":[1,{"b":"é"}]}'
    assert json.loads(compact.text) == json.loads(pretty.text)
    assert (untouched_image, untouched_text) == (image, plain)

    structured = compact_call_result(CallToolResult(content=[pretty], structured_content={"result": 1}))
    assert structured.content[0].text == compact.text
    assert structured.structured_content == {"result": 1}
    unchanged = CallToolResult(content=[plain])
    assert compact_call_result(unchanged) is unchanged


@pytest.mark.anyio
async def test_call_tool_returns_compact_json(monkeypatch):
    # FastMCP renders a dict result with indent=2; the catalog server re-emits it.
    from mcp.types import CallToolResult, TextContent

    async def fastmcp_result(self, name, arguments, context=None):
        value = {"rows": [{"id": 1}, {"id": 2}]}
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(value, indent=2))],
            structured_content=value,
        )

    async def allow(self, name, arguments):
        return None

    monkeypatch.setattr(ApprovalAwareFastMCP, "call_tool", fastmcp_result)
    server = CatalogFastMCP("compact-test")
    monkeypatch.setattr(type(server.bot_access), "preflight", allow)

    result = await server.call_tool("rows", {})
    assert result.content[0].text == '{"rows":[{"id":1},{"id":2}]}'
    assert result.structured_content == {"rows": [{"id": 1}, {"id": 2}]}


def test_task_update_closure_guidance_matches_visual_review_policy():
    from llm_bawt.mcp_server.task_tools import update_task

    for text in (TOOL_SUMMARIES["tasks_update"], update_task.__doc__):
        assert "REVIEW" in text and "COMPLETED" in text
        assert "UI/UX" in text and "coordinator" in text
        assert "BUG" in text
        assert "Nick-requested" not in text
        assert "REVIEW by default" not in text


@pytest.mark.anyio
async def test_task_and_step_status_guidance_uses_canonical_values():
    from llm_bawt.mcp_server.task_step_types import STEP_STATUSES, TASK_STATUSES
    from llm_bawt.mcp_server.task_tools import list_tasks, update_task

    assert TASK_STATUSES == (
        "QUEUED", "PLANNING", "REFINED", "IN_PROGRESS", "REVIEW",
        "COMPLETED", "FAILED", "BUG", "CANCELLED", "DELETED", "BLOCKED", "WAITING",
    )
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for status in TASK_STATUSES:
        assert status in tools["tasks_list"].description
        assert status in list_tasks.__doc__
        assert status in update_task.__doc__
    assert "excludes DELETED" in tools["tasks_list"].description
    for name in ("steps_add", "steps_update", "steps_set"):
        for status in STEP_STATUSES:
            assert status in tools[name].description
        assert "not IN_PROGRESS" in tools[name].description


@pytest.mark.anyio
async def test_blocked_definition_reaches_task_write_tools():
    # TASK-1368: the user's BLOCKED definition rides every task-writing surface.
    from llm_bawt.mcp_server.task_step_types import BLOCKED_DEFINITION
    from llm_bawt.mcp_server.task_tools import create_task, update_task

    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for name, function in (("tasks_create", create_task), ("tasks_update", update_task)):
        description = tools[name].description
        assert "blocked_reason" in description and "what the user must do/decide" in description
        assert ("Never nits" if name == "tasks_create" else "rules in tasks_create") in description
        assert BLOCKED_DEFINITION in function.__doc__
        assert "{blocked_definition}" not in function.__doc__
        assert "blocked_reason" in tools[name].input_schema["properties"]
    for clause in ("only the user can make", "restart, deploy/ship, credentials", "against the user's stated intent",
                   "bot-vs-bot disagreements (the arbiter mediates)", "misusing BLOCKED is a process failure"):
        assert clause in BLOCKED_DEFINITION


@pytest.mark.anyio
async def test_messages_add_is_service_only(monkeypatch):
    """TASK-2873: bots neither see nor call messages_add; the app's service path does."""
    from mcp.server.mcpserver.exceptions import ToolError

    from llm_bawt.mcp_server import bot_access_identity as identity
    from llm_bawt.mcp_server import catalog as catalog_module

    assert "messages_add" in SERVICE_ONLY_TOOLS
    assert "messages_add" not in {tool.name for tool in await mcp.list_tools()}
    with pytest.raises(ToolError, match="Unknown tool"):
        await mcp.call_tool("messages_add", {"role": "assistant", "content": "x"})
    token = identity._service_capability.set("signed-service-proof")
    try:
        assert catalog_module.service_request()
        assert "messages_add" in {tool.name for tool in await mcp.list_tools()}
    finally:
        identity._service_capability.reset(token)


@pytest.mark.anyio
async def test_unknown_tools_remain_discoverable_and_callables_unchanged():
    server = CatalogFastMCP("test-catalog")

    @server.tool(name="new_unmigrated_tool")
    async def sample(title: str = "hello") -> str:
        """An unconverted tool's description must not disappear."""
        return title

    tool = (await server.list_tools())[0]
    assert tool.description == "An unconverted tool's description must not disappear."
    assert tool.input_schema["properties"]["title"]["default"] == "hello"
    # Isolated pure callable only; direct base dispatch tests unchanged binding.
    result = await FastMCP.call_tool(server, "new_unmigrated_tool", {"title": "preserved"})
    assert "preserved" in str(result)
    assert await sample() == "hello"


@pytest.mark.anyio
@pytest.mark.parametrize("trusted", [False, True])
async def test_real_mutation_still_passes_through_catalog_admission(monkeypatch, trusted):
    from uuid import uuid4

    from cryptography.fernet import Fernet

    from agent_bridge.mcp_call_context import MCP_CALL_CONTEXT_KEY, mint_mcp_call_context
    from llm_bawt import task_turn_context as turn_codec
    from llm_bawt.mcp_server import task_association
    from llm_bawt.ops import invocation_attestation
    from llm_bawt.ops.service import OpsDispatchError

    signer = Fernet(Fernet.generate_key())
    monkeypatch.setattr(turn_codec, "_get_fernet", lambda: signer)
    monkeypatch.setattr(invocation_attestation, "control_token", lambda: "synthetic-control-token")
    capability = turn_codec.mint_task_turn_context(
        session_id=str(uuid4()), turn_id="turn-" + uuid4().hex,
        trigger_message_id=str(uuid4()), bot_id="fixture_bot", user_id="fixture_user")
    called, requested = [], []
    arguments = {"operation": "fixture.unavailable", "args": {}, "idempotency_key": "fixture-key"}

    def request(envelope):
        invocation = invocation_attestation.verify(envelope)
        assert invocation.arguments == arguments
        assert invocation.caller.bot_id == "fixture_bot"
        assert invocation.caller.user_id == "fixture_user"
        assert invocation.caller.tool_use_id == "fixture-tool-use"
        requested.append(invocation)
        raise OpsDispatchError("operation_not_found", "Catalog operation unavailable")

    server = CatalogFastMCP(
        "test-denial", operations_requester=request,
        approval_store_provider=lambda: pytest.fail("ops call read legacy policies"))

    @server.tool(name="ops_run")
    async def delete(operation: str, args: dict, idempotency_key: str):
        called.append(operation)
        return {"ok": True}

    await server.list_tools()
    received = dict(arguments)
    if trusted:
        received[MCP_CALL_CONTEXT_KEY] = mint_mcp_call_context(
            capability=capability, tool_name="ops_run", tool_input=arguments,
            tool_use_id="fixture-tool-use", agent_request_id="fixture-request",
            session_key="fixture-session", backend="claude-code")
    binding = task_association.set_current_task_turn_capability(capability if trusted else None)
    try:
        result = await server.call_tool("ops_run", received)
    finally:
        task_association.reset_current_task_turn_capability(binding)
    assert result.structured_content["status"] == (
        "operation_not_found" if trusted else "approval_context_missing")
    assert len(requested) == int(trusted)
    assert called == []


@pytest.mark.anyio
async def test_mcp_protocol_advertises_compact_catalog(monkeypatch):
    from mcp import Client
    from unittest.mock import Mock
    from llm_bawt.utils import db

    # Exercises the MCP handler bound during FastMCP initialization, not just
    # direct Python calls. The real lifespan runs too, but catalog discovery
    # needs no policy DB. Explicitly model an unconfigured DB instead of letting
    # host settings start a denied refresher and exhaust its readiness timeout.
    # Real policy startup/teardown is covered by test_bot_policy_refresh_pg.py.
    engine_factory = Mock(return_value=None)
    monkeypatch.setattr(db, "get_shared_engine", engine_factory)
    # Claude and Codex connect with the initialize handshake ("legacy" in 2.x).
    async with Client(mcp, mode="legacy") as session:
        result = await session.list_tools()
    engine_factory.assert_called_once()
    listed = {tool.name for tool in result.tools}
    assert not listed & APP_INTERNAL_TOOLS
    assert listed | OPTIONAL_TOOLS | SERVICE_ONLY_TOOLS | APP_INTERNAL_TOOLS == set(TOOL_SUMMARIES)
    task = next(t for t in result.tools if t.name == "tasks_create")
    assert "Details: bawthub-mcp/" in task.description
    assert "title" in task.input_schema["properties"]
    assert "title" not in task.input_schema


# The bawthub-mcp skill publishes exactly these pages. Its own check
# (agent-skills scripts/test_bawthub_mcp_references.py) pins the same set, so a
# rename on either side fails one of the two suites.
PUBLISHED_REFERENCES = frozenset({
    "bawthub-mcp/references/tasks.md",
    "bawthub-mcp/references/memory-history.md",
    "bawthub-mcp/references/sessions-delivery.md",
    "bawthub-mcp/references/ops-media.md",
})


def test_every_tool_points_at_a_published_skill_reference():
    used = {tool_reference(name) for name in TOOL_SUMMARIES}
    # No pointer to an unpublished page, and no published page left unused.
    assert used == PUBLISHED_REFERENCES


def test_published_references_ship_in_the_tenant_skills_bundle():
    # The vendored product skills (tenant-skills/) are what public CI and the
    # tenant images carry, so every cited page must exist there too.
    bundle = Path(__file__).resolve().parents[1] / "tenant-skills"
    manifest = json.loads((bundle / "BUNDLE.json").read_text())
    assert "bawthub-mcp" in manifest["skills"]
    missing = sorted(p for p in PUBLISHED_REFERENCES if not (bundle / p).is_file())
    assert not missing, f"cited by MCP tools but absent from tenant-skills: {missing}"


@pytest.mark.anyio
async def test_hidden_fields_stay_registered_and_accepted():
    """TASK-2973: rare fields leave the published schema, never validation."""
    registered = {t.name: t for t in await FastMCP.list_tools(mcp)}
    listed = {t.name: t for t in await mcp.list_tools()}
    for name, keep in PUBLISHED_FIELDS.items():
        published = set(listed[name].input_schema["properties"])
        assert published == keep & set(registered[name].input_schema["properties"])
        hidden = set(registered[name].input_schema["properties"]) - keep
        assert hidden, name  # something was actually hidden
        assert hidden <= set(registered[name].input_schema["properties"])
    assert {"title", "priority", "archived"} <= set(
        registered["tasks_update"].input_schema["properties"]) - PUBLISHED_FIELDS["tasks_update"]
    assert "sender_bot_id" not in listed["bots_send_message"].input_schema["properties"]
