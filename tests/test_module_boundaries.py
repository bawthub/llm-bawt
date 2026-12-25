"""Which package may import which (TASK-3995).

* ``service`` is the web application: nothing below it imports it.
* ``service/routes`` holds HTTP routes only: just the app's startup file imports one.
* ``mcp_server`` holds the tools: shared logic they use lives below them.
* ``utils`` and ``shared`` are the bottom layer: they import only each other.

``module_boundaries.txt`` lists the imports that still break a rule. Remove
lines as code moves; never add one. Put what both sides need in a lower package.
Imports inside functions count; imports for type checking don't.

``loose_modules.txt`` lists the modules that sit loose in the package root or in
``service``. A new module goes into the package that owns its job; when none
does, start one, such as ``service/health``.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import llm_bawt

ROOT = Path(llm_bawt.__file__).parent
KNOWN = Path(__file__).with_name("module_boundaries.txt")
LOOSE = Path(__file__).with_name("loose_modules.txt")
BOTTOM = {"utils", "shared"}
STARTUP = {"service.api", "service.embedded_mcp"}


def _modules(root: Path) -> dict[str, Path]:
    """Dotted name below ``llm_bawt`` ("" is the package itself) to file."""
    found = {}
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).with_suffix("").parts
        found[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return found


def _import_nodes(node: ast.AST) -> Iterator[ast.Import | ast.ImportFrom]:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.If) and ast.unparse(child.test).endswith("TYPE_CHECKING"):
            for other in child.orelse:
                yield from _import_nodes(ast.Module([other], []))
            continue
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            yield child
        yield from _import_nodes(child)


def _imports(name: str, is_package: bool, source: str, modules) -> set[str]:
    """The ``llm_bawt`` modules this file imports, by dotted name."""
    package = ["llm_bawt", *(name.split(".") if name else [])]
    if not is_package:
        package.pop()
    found = set()
    for node in _import_nodes(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        else:
            base = ".".join([*package[:len(package) - node.level + 1], *filter(None, [node.module])]
                            if node.level else [node.module])
            targets = [f"{base}.{alias.name}" if f"{base}.{alias.name}".removeprefix("llm_bawt.") in modules
                       else base for alias in node.names]
        found |= {target.removeprefix("llm_bawt.") for target in targets if target.startswith("llm_bawt.")}
    return found


def _breaks_a_rule(importer: str, imported: str) -> bool:
    source, target = importer.partition(".")[0], imported.partition(".")[0]
    if imported.startswith("service.routes") and not importer.startswith("service.routes"):
        return importer not in STARTUP
    if source == target or importer in STARTUP:
        return False
    return target in {"service", "mcp_server"} or (source in BOTTOM and target not in BOTTOM)


def _crossings(root: Path) -> set[str]:
    modules = _modules(root)
    return {f"{name} -> {imported}" for name, path in modules.items()
            for imported in _imports(name, path.name == "__init__.py", path.read_text(), modules)
            if _breaks_a_rule(name, imported)}


def _listed(path: Path) -> set[str]:
    return {line for line in path.read_text().splitlines() if line and not line.startswith("#")}


def test_no_new_module_sits_loose():
    found = {f"{prefix}{path.stem}" for folder, prefix in ((ROOT, ""), (ROOT / "service", "service."))
             for path in folder.glob("*.py") if path.stem != "__init__"}
    known = _listed(LOOSE)
    assert not sorted(found - known), "put it in the package that owns its job"
    assert not sorted(known - found), f"moved or deleted: remove from {LOOSE.name}"


def test_no_new_import_crosses_a_boundary():
    found = _crossings(ROOT)
    known = _listed(KNOWN)
    assert not sorted(found - known), "move what both sides need into a lower package"
    assert not sorted(known - found), f"no longer imported: remove from {KNOWN.name}"


def test_the_scan_sees_every_import_form(tmp_path):
    files = {
        "service/__init__.py": "", "service/a.py": "", "service/routes/r.py": "", "utils/__init__.py": "",
        "service/api.py": "from .routes import r\n",
        "service/loop.py": "from .routes.r import x\n",
        "low.py": "from .service import a\nimport llm_bawt.service.a\n",
        "deep/m.py": "def f():\n    from ..service.a import x\n",
        "deep/typed.py": "if TYPE_CHECKING:\n    from ..service.a import x\n",
        "utils/u.py": "from .. import low\nfrom . import v\n", "utils/v.py": "",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    assert _crossings(tmp_path) == {
        "service.loop -> service.routes.r", "low -> service.a", "deep.m -> service.a", "utils.u -> low"}
