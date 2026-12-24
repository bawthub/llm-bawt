"""The message queue sits below ``service`` (TASK-3991)."""
from __future__ import annotations

import ast
from pathlib import Path

import llm_bawt.delivery

ROOT = Path(llm_bawt.delivery.__file__).parent

# What the queue still takes from ``service``. Remove entries, never add one:
# move what the queue needs into ``delivery`` instead.
UPWARD = {
    "approval_fanout",
    "message_routing",
    "ordinary_turn_queue",
    "prompt_delivery_state",
    "prompt_schedule_models",
    "scheduler",
    "session_lifecycle.intent",
    "session_lifecycle.lifecycle",
    "session_lifecycle.recovery",
    "task_session_route",
    "turn_logs",
    "turn_terminal_protocol",
    "turn_terminal_reservations",
    "turn_termination",
}


def _service_imports(source: str) -> set[str]:
    """Modules under ``llm_bawt.service`` a file in ``delivery/`` imports, at any depth."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 2:
                module = f"llm_bawt.{module}".rstrip(".")
            elif node.level:
                continue
            names = [f"{module}.{alias.name}" if module in ("llm_bawt", "llm_bawt.service") else module
                     for alias in node.names]
        else:
            continue
        found |= {name.removeprefix("llm_bawt.service.") for name in names
                  if name.startswith("llm_bawt.service.")}
    return found


def test_the_queue_takes_nothing_new_from_service():
    used = {name for path in ROOT.rglob("*.py") for name in _service_imports(path.read_text())}
    assert used == UPWARD


def test_the_scan_sees_every_import_form():
    assert _service_imports(
        "from ..service import a\n"
        "from ..service.b import x\n"
        "def f():\n    from llm_bawt.service.c.d import y\n"
        "import llm_bawt.service.e\n"
        "from .store import z\nfrom ..service_link import q\n"
    ) == {"a", "b", "c.d", "e"}
