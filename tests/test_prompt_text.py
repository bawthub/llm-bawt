"""One shipped copy of every built-in prompt, and one way to read an edit or that copy (TASK-3975)."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_bawt.prompts import registry as prompt_registry
from llm_bawt.prompts.definitions import DEFAULT_PROMPT_DEFINITIONS
from llm_bawt.prompts.synced_defaults import BODY_SUFFIX, SYNCED_DIR, load_manifest, shipped_body
from llm_bawt.prompts.template_text import extract_placeholders
from llm_bawt.prompts.text import prompt_text
from tests.prompt_fixtures import FixturePrompt
from tests.test_no_bot_slug_literals import SHARDS, partition

SRC = Path(__file__).resolve().parents[1] / "src"
KEY = "fixture.prompt"


def test_every_built_in_prompt_has_exactly_one_shipped_file():
    files = {path.name.removesuffix(BODY_SUFFIX) for path in SYNCED_DIR.glob(f"*{BODY_SUFFIX}")}
    assert files == set(DEFAULT_PROMPT_DEFINITIONS)
    assert set(load_manifest()) <= files
    for key, definition in DEFAULT_PROMPT_DEFINITIONS.items():
        shipped = (SYNCED_DIR / f"{key}{BODY_SUFFIX}").read_text(encoding="utf-8")
        assert definition.default_body() == shipped, f"{key} takes its text from Python"


def _sentences(text: str) -> set[str]:
    """Lines long enough that repeating one in code means a second copy."""
    return {line.strip() for line in text.split("\n") if len(line.strip()) >= 80}


@pytest.mark.parametrize("shard", range(SHARDS))
def test_no_prompt_text_is_repeated_in_the_code(shard):
    shipped = {line: key for key in DEFAULT_PROMPT_DEFINITIONS for line in _sentences(shipped_body(key))}
    allowed = {
        # The ops_quiesce_ack tool description quotes the request's own definition;
        # test_ops_quiesce_ack_finished keeps the two identical.
        "llm_bawt/ops/quiesce_prompts.py",
        # Frozen wording of old saved results, matched to recognize those rows.
        "llm_bawt/mcp_result_envelope.py",
    }
    copies = []
    for path in partition(SRC, SHARDS)[shard]:
        name = str(path.relative_to(SRC))
        if name in allowed:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                copies += [(name, node.lineno, shipped[line])
                           for line in _sentences(node.value) & shipped.keys()]
    assert copies == []


def test_every_shipped_prompt_carries_its_required_slots():
    for key, definition in DEFAULT_PROMPT_DEFINITIONS.items():
        assert set(definition.required_vars) <= set(extract_placeholders(shipped_body(key))), key


def test_a_key_without_a_file_is_an_error():
    with pytest.raises(LookupError):
        shipped_body("fixture.not.shipped")


@pytest.fixture
def rows(monkeypatch):
    """Saved bodies by bot id (None is the global row) for one fixture prompt."""
    saved: dict[str | None, str] = {}

    def resolve(key, *, scope_type, scope_id):
        assert key == KEY and (scope_type == "bot") == (scope_id is not None)
        body = saved.get(scope_id, saved.get(None))
        return None if body is None else SimpleNamespace(body=body)

    monkeypatch.setitem(DEFAULT_PROMPT_DEFINITIONS, KEY, FixturePrompt(
        key=KEY, title=KEY, category="fixture", required_vars=("name",), body="shipped {name}"))
    monkeypatch.setattr(prompt_registry, "get_prompt_resolver", lambda *a: SimpleNamespace(resolve=resolve))
    return saved


def test_a_saved_edit_wins_and_the_bots_own_edit_wins_over_it(rows):
    rows[None] = "everyone {name}"
    rows["one"] = "one {name}"
    assert prompt_text(KEY, "one", {"name": "A"}) == "one A"
    assert prompt_text(KEY, "two", {"name": "A"}) == "everyone A"
    assert prompt_text(KEY, variables={"name": "A"}) == "everyone A"


@pytest.mark.parametrize("body", [None, "", " \n", "no slot", "{other}"])
def test_an_unusable_edit_yields_the_shipped_text(rows, body):
    if body is not None:
        rows[None] = body
    assert prompt_text(KEY, variables={"name": "A"}) == "shipped A"


def test_an_unreadable_registry_yields_the_shipped_text(rows, monkeypatch):
    def broken(*_args):
        raise RuntimeError("database down")

    monkeypatch.setattr(prompt_registry, "get_prompt_resolver", broken)
    assert prompt_text(KEY, "one", {"name": "A"}) == "shipped A"


def test_a_shipped_text_without_its_required_slot_is_an_error(rows, monkeypatch):
    monkeypatch.setitem(DEFAULT_PROMPT_DEFINITIONS, KEY, FixturePrompt(
        key=KEY, title=KEY, category="fixture", required_vars=("name",), body="no slot"))
    with pytest.raises(LookupError, match="lacks"):
        prompt_text(KEY, variables={"name": "A"})


def test_values_and_unknown_slots_are_left_as_written(rows):
    rows[None] = "{name} and {other}"
    assert prompt_text(KEY, variables={"name": "{other}"}) == "{other} and {other}"
    assert prompt_text(KEY) == "{name} and {other}"


def test_an_unregistered_key_is_an_error():
    with pytest.raises(LookupError):
        prompt_text("fixture.not.registered")
