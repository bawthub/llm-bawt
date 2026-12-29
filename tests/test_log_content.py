"""Private text stays out of the default logs (audit F172).

Container logs are read by bots and kept outside the database, so a log line
says which tool ran and how long the text was, never the text. This walks every
``info`` and louder logging call and refuses one that prints a variable that
holds what someone wrote or searched for.
"""
from __future__ import annotations

import ast
import asyncio
import logging
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "llm_bawt"
LEVELS = {"info", "warning", "error", "exception", "critical"}
PRIVATE = {
    "query", "q", "arguments", "clean_args", "tool_args", "parsed", "prompt", "user_prompt",
    "user_message", "message_text", "content",
}


def _safe_call(node: ast.AST) -> bool:
    """``len(x)`` prints a size; ``", ".join(arguments)`` prints a dict's names."""
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Name):
        return node.func.id in {"len", "bool", "type"}
    return (isinstance(node.func, ast.Attribute) and node.func.attr == "join"
            and isinstance(node.func.value, ast.Constant))


def _private_names(node: ast.AST):
    if _safe_call(node):
        return
    if isinstance(node, ast.Name) and node.id in PRIVATE:
        yield node.id
    elif isinstance(node, ast.Attribute) and node.attr in PRIVATE:
        yield node.attr
    else:
        for child in ast.iter_child_nodes(node):
            yield from _private_names(child)


def leaks(source: str) -> list[tuple[int, str]]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in LEVELS and "log" in ast.unparse(node.func.value).lower()):
            for value in (*node.args, *(k.value for k in node.keywords)):
                found.extend((node.lineno, name) for name in _private_names(value))
    return found


def test_no_default_level_log_prints_private_text():
    found = [f"{path.relative_to(SRC)}:{line} logs {name}"
             for path in sorted(SRC.rglob("*.py"))
             for line, name in leaks(path.read_text(encoding="utf-8"))]
    assert not found, "log the length or the argument names instead:\n" + "\n".join(found)


@pytest.mark.parametrize("line,leaky", [
    ("logger.info(f\"Web search '{query}' returned\")", True),
    ('logger.error("failed: %s(%s)", name, call.arguments)', True),
    ('self._log.warning("failed for %r", q)', True),
    ('logger.info("search (%d chars)", len(query))', False),
    ('logger.info(f"tool {name}({\', \'.join(arguments)})")', False),
    ('logger.debug("query %s", query)', False),
])
def test_the_check_itself(line, leaky):
    assert bool(leaks(line)) is leaky


def test_a_web_search_logs_neither_a_bad_provider_name_nor_the_error_text(caplog, monkeypatch):
    """The scan can't follow a value through other names, so run both paths."""
    from llm_bawt.mcp_server.search_tools import web_search
    from llm_bawt.search import multi
    from llm_bawt.search.base import SearchProvider

    monkeypatch.setattr("llm_bawt.search.tool.connected_sources", lambda config: ("web",))
    monkeypatch.setattr(multi, "source_providers", lambda config, source: [SearchProvider.BRAVE])

    class Broken:
        def find(self, query, **_):
            raise RuntimeError(f"GET https://search.example/?q={query}")

    monkeypatch.setattr(multi, "_open_clients", lambda config, provs, n, errors: [(p, Broken()) for p in provs])
    caplog.set_level(logging.INFO)
    bad = asyncio.run(web_search("private words", source="pasted secret"))
    failed = asyncio.run(web_search("private words", source="web", depth="quick"))

    assert "pasted secret" in bad["error"] and failed["errors"]
    assert "web_search" in caplog.text
    assert "private words" not in caplog.text and "pasted secret" not in caplog.text
