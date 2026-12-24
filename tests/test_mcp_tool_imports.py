"""Any MCP tool module can be imported first, without ``server.py`` (TASK-3993)."""

import ast
import subprocess
import sys
from pathlib import Path

import llm_bawt.mcp_server

ROOT = Path(llm_bawt.mcp_server.__file__).parent
TOOL_MODULES = sorted(path.stem for path in ROOT.glob("*_tools.py"))

# Heavy third-party imports load once; only the package's own modules reload, so
# each tool module starts from the state a fresh process would give it.
PROBE = """
import importlib, sys
for name in sys.argv[1:]:
    for loaded in [m for m in sys.modules if m.startswith("llm_bawt.mcp_server")]:
        del sys.modules[loaded]
    try:
        importlib.import_module("llm_bawt.mcp_server." + name)
    except Exception as exc:
        print(name, "failed:", repr(exc))
    if "llm_bawt.mcp_server.server" in sys.modules:
        print(name, "imports server.py")
"""


def test_every_tool_module_imports_on_its_own():
    out = subprocess.run([sys.executable, "-c", PROBE, *TOOL_MODULES],
                         capture_output=True, text=True, timeout=120, check=True)
    assert out.stdout == ""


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
