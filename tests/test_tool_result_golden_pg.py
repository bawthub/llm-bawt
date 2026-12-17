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
from tests.test_tool_result_golden import _call

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

GOLDEN = Path(__file__).parent / "fixtures" / "tool_result_golden_pg.json"
_RANDOM = re.compile(r'("(?:handle|cursor|more_before|more_after)":\s*")[^"]+(")')


def _stable(value: Any) -> Any:
    """Swap random handle/cursor tokens for a fixed one, in every string at any
    depth (the agent form nests the tool's JSON text inside {"result": "..."})."""
    if isinstance(value, str):
        return _RANDOM.sub(r"\1opaque-token\2", value)
    if isinstance(value, list):
        return [_stable(item) for item in value]
    if isinstance(value, dict):
        return {key: _stable(item) for key, item in value.items()}
    return value


def test_pg_tool_results_match_the_committed_golden(world, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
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
                        lambda tool, args: (TrustedCaller("pub", "operator", "approved"), None))

    cases = [
        ("messages_find", find_tools.messages_find, {"query": "widget"}),
        ("messages_context", find_tools.messages_context, {"bot": "pub", "id": anchor, "before": 1, "after": 1}),
    ]
    generated = []
    for name, fn, args in cases:
        entry = asyncio.run(_call(name, fn, args))
        generated.append({**entry, "chat": _stable(entry["chat"]), "agent": _stable(entry["agent"])})
    for entry in generated:
        assert '"status":"ok"' in entry["chat"].replace(" ", ""), entry["chat"]

    rendered = json.dumps({"cases": generated}, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if os.environ.get("LLM_BAWT_UPDATE_TOOL_GOLDEN") == "1":
        GOLDEN.write_text(rendered)
    assert GOLDEN.exists(), "no golden yet: run with LLM_BAWT_UPDATE_TOOL_GOLDEN=1"
    assert GOLDEN.read_text() == rendered, (
        "A PostgreSQL-backed tool result's shape changed. Regenerate with LLM_BAWT_UPDATE_TOOL_GOLDEN=1, then "
        "copy tests/fixtures/tool_result_golden_pg.json to BawtHub frontend/src/app/chat/toolResults/"
        "backendGoldenPg.json.")
