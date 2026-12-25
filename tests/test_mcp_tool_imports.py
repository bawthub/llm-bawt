"""Any MCP tool module can be imported first, without ``server.py`` (TASK-3993)."""

import ast
import importlib
import sys
from pathlib import Path

import llm_bawt
import llm_bawt.mcp_server.server  # noqa: F401 - loads the heavy third-party imports before any test is timed

PACKAGE = "llm_bawt.mcp_server"
ROOT = Path(llm_bawt.mcp_server.__file__).parent
TOOL_MODULES = sorted(path.stem for path in ROOT.glob("*_tools.py"))


def _unload() -> dict:
    return {name: sys.modules.pop(name) for name in list(sys.modules)
            if name == PACKAGE or name.startswith(PACKAGE + ".")}


def test_every_tool_module_imports_on_its_own():
    """Each module starts with none of the package loaded, as in a fresh process."""
    package, loaded, problems = llm_bawt.mcp_server, _unload(), []
    try:
        for name in TOOL_MODULES:
            _unload()
            try:
                importlib.import_module(f"{PACKAGE}.{name}")
            except Exception as exc:
                problems.append(f"{name} failed: {exc!r}")
            if f"{PACKAGE}.server" in sys.modules:
                problems.append(f"{name} imports server.py")
    finally:
        _unload()
        sys.modules.update(loaded)
        llm_bawt.mcp_server = package
    assert problems == []


def test_only_entry_points_import_server():
    importers = set()
    for path in ROOT.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level and (
                    node.module == "server"
                    or not node.module and "server" in {alias.name for alias in node.names}):
                importers.add(path.name)
    # The package facade, ``python -m`` and the app's registration call.
    assert importers == {"__init__.py", "__main__.py", "registry.py"}
