"""Tool-result contract golden for tools that read PostgreSQL (TASK-3398).

The same contract as ``test_tool_result_golden.py`` (real tool, real MCP
conversion, both stored forms), for tools whose payload is built in SQL, so
seeding a fake reader would only test the fake. Each case runs against the
private test PostgreSQL seeded with synthetic messages. Random handles and
cursors are replaced with fixed tokens so the golden is stable. Regenerate:

    LLM_BAWT_UPDATE_TOOL_GOLDEN=1 make test-target NODES=tests/test_tool_result_golden_pg.py

then copy ``tests/fixtures/tool_result_golden_pg.json`` to BawtHub
``frontend/src/app/chat/toolResults/backendGoldenPg.json``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

from llm_bawt.bot_access import TrustedCaller
from llm_bawt.mcp_server import find_tools
from llm_bawt.retrieval.context import MessageContext
from tests.bot_policy_helpers import warm_policy_resolver
from tests.test_messages_find_pg import world  # noqa: F401  (the shared fixture)
from llm_bawt.mcp_server import ops_tools, tool_call_tools, working_memory_tools
from tests.test_tool_calls_pg import add as add_call, calls  # noqa: F401  (the shared fixture)
from llm_bawt.ops import OpsService
from llm_bawt.ops.store import OpsStore
from llm_bawt.mcp_server.content_provenance import ToolContentProvenance
from tests.test_tool_result_golden import _call
from tests.test_working_memory_pg import wm  # noqa: F401  (the shared fixture)
from tests.test_ops_service import FakeExecutor, _op_data

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

GOLDEN = Path(__file__).parent / "fixtures" / "tool_result_golden_pg.json"
_RANDOM = re.compile(r'("(?:handle|cursor|more_before|more_after)":\s*")[^"]+(")')
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?")
_HEX = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")  # ops job ids
_TAG = re.compile(r"test-wm-on-[0-9a-f]{10}|user-[0-9a-f]{10}")


def _stable(value: Any) -> Any:
    """Swap random handle/cursor tokens for a fixed one, in every string at any
    depth (the agent form nests the tool's JSON text inside {"result": "..."})."""
    if isinstance(value, str):
        value = _RANDOM.sub(r"\1opaque-token\2", value)
        value = _UUID.sub("00000000-0000-4000-8000-000000000000", value)
        value = _HEX.sub("0" * 32, value)
        value = re.sub(r"llm-bawt-ops-[0-9a-f]{8}", "llm-bawt-ops-00000000", value)
        value = _TIME.sub("2026-01-01T10:00:00Z", value)
        return _TAG.sub("sample-id", value)
    if isinstance(value, list):
        return [_stable(item) for item in value]
    if isinstance(value, dict):
        return {key: _stable(item) for key, item in value.items()}
    return value


def test_pg_tool_results_match_the_committed_golden(world, calls, wm, private_app_pg, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    session = "s_pub"
    anchor = None
    for i, (role, text) in enumerate([("user", "Can you check the widget plan?"),
                                      ("assistant", "The widget plan is ready for review."),
                                      ("user", "Ship the widget today."),
                                      ("assistant", "Shipped the widget.")]):
        author = ("bot", "pub") if role == "assistant" else ("user", "operator")
        mid = world.message("pub", session, text, role=role, author=author, age=1000 - i * 10, mid=f"msg-{i + 1}")
        if i == 1:
            anchor = mid

    resolver = warm_policy_resolver(world.engine)
    monkeypatch.setattr(find_tools, "_runtime", lambda: (resolver, world.finder))
    monkeypatch.setattr(find_tools, "_context_runtime", lambda: MessageContext(world.engine, world.handles))
    monkeypatch.setattr(find_tools, "_caller",
                        lambda: (TrustedCaller("pub", "operator", "approved"), None))

    monkeypatch.setattr(tool_call_tools, "_runtime", lambda: (resolver, calls.lookup))
    monkeypatch.setattr(tool_call_tools, "_caller",
                        lambda: (TrustedCaller("pub", "operator", "approved"), None))
    add_call(calls, args={"command": "git status"}, result="On branch main\nnothing to commit")
    failed = add_call(calls, tool="Read", args={"file_path": "/srv/sample/missing.txt"},
                      result="File does not exist.", error=True, age=30)

    wm.settings.set_value("bot", wm.bots["on"], "working_memory_enabled", True)
    context = wm.context()
    monkeypatch.setattr(working_memory_tools, "_service", lambda: wm.service)
    monkeypatch.setattr(working_memory_tools, "current_task_turn_context", lambda: context)

    # Admission (a turn's content provenance) is not under test; the payload is.
    async def admit(self, name, arguments, *, preflight=False):
        return None

    monkeypatch.setattr(ToolContentProvenance, "check", admit)
    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: False)
    created = wm.service.bot_create(context, {"objective": "Ship the sample change", "next_action": "Write the test"},
                                    "11111111-1111-4111-8111-111111111111")["item"]

    ops_store = OpsStore(private_app_pg)
    ops = OpsService(ops_store, executor=FakeExecutor())
    ops_store.create_operation(_op_data(slug="sample.restart-widget", title="Restart widget",
                                        description="Restart the widget service. Safe at any time."))
    monkeypatch.setattr(ops_tools, "_get_ops_service", lambda: ops)
    finished = ops.dispatch_job(operation_slug="sample.restart-widget", args={"target": "a"},
                                idempotency_key="sample-finished")["id"]
    ops_store.mark_terminal(finished, state="succeeded", exit_code=0, output_tail="widget restarted\n")

    from types import SimpleNamespace
    from uuid import UUID
    from llm_bawt.integrations import home_audio_store
    from llm_bawt.mcp_server import home_audio_tools as audio

    # Exercise the real queue in the test database, without a playback worker.
    store = home_audio_store.HomeAudioStore(world.engine)
    target = "media_player.study"
    job = UUID(int=1)
    monkeypatch.setattr(home_audio_store, "uuid", SimpleNamespace(uuid4=lambda: job))
    monkeypatch.setattr(home_audio_store, "time", SimpleNamespace(time=lambda: 1700000000.0))
    monkeypatch.setattr(audio, "_store", lambda config: store)
    monkeypatch.setattr(audio, "resolve_user_id", lambda user: "operator")
    monkeypatch.setattr(audio.HomeAudioSettings, "load", lambda config: audio.HomeAudioSettings(
        targets=(target,), tts_url="http://voice.example", media_base_url="https://hub.example"))

    cases = [
        ("home_audio_enqueue", audio.home_audio_enqueue,
         {"target": target, "bot_id": "sample", "asset_id": "ma_sampleaudio", "idempotency_key": "study-demo"}),
        ("home_audio_status", audio.home_audio_status, {"job_id": job.hex}),
        ("home_audio_cancel", audio.home_audio_cancel, {"job_id": job.hex}),
        ("ops_list_operations", ops_tools.ops_list_operations, {}),
        ("ops_list_operations", ops_tools.ops_list_operations, {"slug": "sample.restart-widget"}),
        ("ops_job_status", ops_tools.ops_job_status, {"job_id": finished, "output_tail_bytes": 200}),
        ("tool_calls", tool_call_tools.tool_calls, {"bot": "pub"}),
        ("tool_calls", tool_call_tools.tool_calls, {"id": failed, "include_result": True}),
        ("messages_find", find_tools.messages_find, {"query": "widget"}),
        ("messages_context", find_tools.messages_context, {"bot": "pub", "id": anchor, "before": 1, "after": 1}),
        ("working_memory_create", working_memory_tools.working_memory_create,
         {"objective": "Review the sample change", "status": "active", "idempotency_key": "22222222-2222-4222-8222-222222222222"}),
        ("working_memory_update", working_memory_tools.working_memory_update,
         {"item_id": created["id"], "expected_revision": 1, "status": "active", "checkpoint": "Test written."}),
        ("working_memory_list", working_memory_tools.working_memory_list, {}),
    ]
    generated = []
    for name, fn, args in cases:
        entry = asyncio.run(_call(name, fn, args))
        generated.append({**entry, "args": _stable(entry["args"]), "chat": _stable(entry["chat"]),
                          "agent": _stable(entry["agent"])})
    for entry in generated:
        if entry["tool"].startswith("home_audio_"):
            result = json.loads(entry["chat"])
            assert result["error"] is None, result
            assert result["status"] == ("cancelled" if entry["tool"] == "home_audio_cancel" else "queued")
        else:
            assert '"error"' not in entry["chat"], entry["chat"]

    rendered = json.dumps({"cases": generated}, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if os.environ.get("LLM_BAWT_UPDATE_TOOL_GOLDEN") == "1":
        GOLDEN.write_text(rendered)
    assert GOLDEN.exists(), "no golden yet: run with LLM_BAWT_UPDATE_TOOL_GOLDEN=1"
    assert GOLDEN.read_text() == rendered, (
        "A PostgreSQL-backed tool result's shape changed. Regenerate with LLM_BAWT_UPDATE_TOOL_GOLDEN=1, then "
        "copy tests/fixtures/tool_result_golden_pg.json to BawtHub frontend/src/app/chat/toolResults/"
        "backendGoldenPg.json.")
