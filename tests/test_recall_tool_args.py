"""``tool_args`` recall without a database: what is read from a call, how it is
scrubbed, selected and ranked, and that a planted secret never leaves (TASK-3877)."""
import json

import pytest

from llm_bawt.recall import tool_args
from llm_bawt.recall.budgets import compact_json
from llm_bawt.recall.contracts import Evidence, RecallError, RecallRequest, RecallScope
from llm_bawt.recall.service import RecallService
from llm_bawt.recall.tool_args import (
    MAX_SOURCE_RECORDS, RARE_FREQUENCY, SEARCH_SQL, TERMS_SQL, WINDOW_CHARS, ToolArgSource, attempted_call,
    best_window,
)
from llm_bawt.retrieval.tool_call_scrub import MASK
from tests.test_isolated_recall import Model, Source

SECRET = "fixture-pass-7"
SCOPE = RecallScope("reviewer", "operator", "s-0", frozenset({"hidden"}),
                    frozenset({"reviewer", "peer", "hidden"}))


class Database:
    """Answers the word query with ``frequencies`` and the search with ``rows``."""

    def __init__(self, rows, frequencies=None, error=None):
        self.rows, self.frequencies, self.error, self.reads = rows, frequencies or {}, error, []

    def read(self, statement, params, timeout_ms=None):
        self.reads.append((statement, params))
        if self.error:
            raise self.error
        if statement == TERMS_SQL:
            return [{"lexeme": term, "frequency": self.frequencies.get(term, 0.0), "calls": 1000.0,
                     "first_id": 1, "last_id": 1000}
                    for term in params["terms"]]
        return self.rows


def call(row_id, command, *, bot="peer", tool="Bash", **arguments):
    return {"id": row_id, "tool_name": tool, "arguments": json.dumps({"command": command, **arguments}),
            "path": None, "at": None, "source_bot": bot, "session_id": "s-1"}


async def search(rows, query="gizmo", **database):
    return await ToolArgSource(Database(rows, **database)).search(query, SCOPE, ())


@pytest.mark.parametrize("row,expected", [
    (call("1", "gizmo --go", description="Start the gizmo"), ("attempted command:\n", "# Start the gizmo\ngizmo --go")),
    ({"tool_name": "exec", "arguments": '{"cmd": "gizmo"}'}, ("attempted command:\n", "gizmo")),
    ({"tool_name": "browser", "arguments": '{"code": "gizmo()"}'}, ("attempted command:\n", "gizmo()")),
    ({"tool_name": "Edit", "path": "/srv/gizmo.py"}, ("attempted edit ", "/srv/gizmo.py")),
    # A path the store can't read, and arguments cut by the length limit.
    ({"tool_name": "Write", "path": None, "arguments": '{"content": "x"}'}, None),
    ({"tool_name": "Bash", "arguments": '{"command": "gizmo ' + SECRET}, None),
    ({"tool_name": "Bash", "arguments": '["gizmo"]'}, None),
    ({"tool_name": "Bash", "arguments": '{"command": " "}'}, None),
])
def test_what_is_read_from_a_call(row, expected):
    assert attempted_call(row) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("command", [
    f"gizmo --token {SECRET} --go",
    f"gizmo; curl -u admin:{SECRET} https://example.com",
    f"gizmo; curl --user 'admin:{SECRET}' https://example.com",
    f"gizmo; GIZMO_PASSWORD='{SECRET}' run",
    f"gizmo; sshpass -p '{SECRET}' ssh host",
    f"gizmo; curl -d '{{\\\"password\\\": \\\"{SECRET}\\\"}}' https://example.com",
    f"gizmo; cat > k <<E\n-----BEGIN OPENSSH PRIVATE KEY-----\n{SECRET}\n-----END OPENSSH PRIVATE KEY-----\nE",
    # The window opens far from the name that marks the value as secret.
    f"API_TOKEN='{'x' * WINDOW_CHARS} gizmo {SECRET}' gizmo",
])
async def test_a_planted_secret_reaches_neither_the_model_nor_a_quote(command):
    class Selects(Model):
        async def synthesize(self, system, query, evidence, output_tokens):
            await super().synthesize(system, query, evidence, output_tokens)
            return compact_json({"findings": [
                {"source": "tool_args", "id": evidence[0].id, "quote": evidence[0].text},
                {"source": "tool_args", "id": evidence[0].id, "quote": f"gizmo {SECRET}"}]})

    model = Selects()
    result = await RecallService([ToolArgSource(Database([call("1", command)]))], model).recall(
        RecallRequest(query="gizmo", sources=("tool_args",)), SCOPE)
    [(_, evidence, _)] = model.calls
    assert MASK in evidence[0].text and SECRET not in repr(evidence)
    assert result["status"] == "ok" and result["rejected_findings"] == 1
    assert all(finding["attempted"] is True for finding in result["findings"])
    assert SECRET not in compact_json(result)


@pytest.mark.asyncio
async def test_a_word_that_matched_only_a_masked_value_finds_nothing():
    assert await search([call("1", f"run --password {SECRET}")], query="fixture") == []


@pytest.mark.asyncio
async def test_only_searchable_bots_are_asked_for():
    database = Database([])
    await ToolArgSource(database).search("which gizmo did hidden and peer run", SCOPE, ())
    (_, asked), (statement, params) = database.reads
    # Words about the question itself never select a call.
    assert asked["terms"] == ["gizmo", "hidden", "peer"]
    assert params["bots"] == ["peer", "reviewer"] and params["named"] == ["peer"]
    assert params["user"] == "operator" and statement == SEARCH_SQL


@pytest.mark.asyncio
async def test_nothing_to_search_for_reads_nothing_and_a_failure_is_not_no_match():
    database = Database([])
    assert await ToolArgSource(database).search("which files were edited", SCOPE, ()) == []
    assert not any(statement == SEARCH_SQL for statement, _ in database.reads)
    with pytest.raises(RecallError, match="source_unavailable"):
        await search([], error=RuntimeError(SECRET))


def test_rare_words_and_unlikely_pairs_select_and_common_words_are_bounded():
    def rows(**frequencies):
        return [{"lexeme": lexeme, "frequency": frequency, "calls": 100_000.0,
                 "first_id": 1_000, "last_id": 201_000}
                for lexeme, frequency in sorted(frequencies.items(), key=lambda item: item[1])]
    selection = ToolArgSource.selection(rows(gizmo=0.0, widget=0.01, relay=0.03, docker=0.4))
    assert selection["rare"] == "gizmo | (widget & relay)"
    assert selection["common"] == "widget | relay"
    weights = dict(zip(selection["lexemes"], selection["weights"]))
    assert weights["gizmo"] > weights["widget"] > weights["relay"] > weights["docker"] > 0
    # One word is always searched, however common.
    assert ToolArgSource.selection(rows(docker=0.4))["common"] == "docker"
    assert RARE_FREQUENCY > 0
    # The newest calls come first: a quarter of them for rare words, and for common
    # ones the part expected to hold enough matches (1500 of the 4% that match).
    assert selection["rare_after"] == 151_000
    assert selection["common_after"] == 126_000
    # Too few calls to hold that many matches: all of them are "new".
    assert ToolArgSource.selection([{**rows(widget=0.01)[0], "calls": 100.0}])["common_after"] == 1_000


def test_the_window_opens_on_whole_words_only():
    body = "echo a37b renamed " + "-" * WINDOW_CHARS + " copy 37 files"
    start, score = best_window(body, {"37": 5.0, "copi": 2.0})
    assert "copy 37 files" in body[start:start + WINDOW_CHARS] and score == 7.0
    assert best_window("echo a37b", {"37": 5.0})[1] == 0


@pytest.mark.asyncio
async def test_ranking_prefers_telling_words_then_the_named_bot_and_drops_repeats():
    rows = [call("1", "docker run widget"), call("2", "docker run gizmo", bot="reviewer"),
            call("3", "docker run gizmo"), call("4", "docker run gizmo now", bot="reviewer"),
            *(call(str(n), f"docker step {n}") for n in range(5, 15))]
    evidence = await search(rows, "docker gizmo by reviewer", frequencies={"docker": 0.2})
    # 3 repeats 2's command, word for word.
    assert [item.id for item in evidence[:2]] == ["2", "4"] and "3" not in [item.id for item in evidence]
    assert len(evidence) == MAX_SOURCE_RECORDS
    assert evidence[0].source_bot == "reviewer" and evidence[0].session_id == "s-1"


@pytest.mark.asyncio
async def test_a_cut_command_keeps_its_place_in_the_whole_one():
    body = "x " * 600 + "gizmo --go"
    [item] = await search([call("1", body)])
    assert item.truncated and item.text.startswith("attempted command:\n")
    shown = item.text[item.display_prefix_chars:]
    assert body[item.start_char:item.start_char + len(shown)] == shown


@pytest.mark.asyncio
async def test_commands_are_admitted_before_longer_records():
    long = Source([Evidence("messages", f"m{n}", "reviewer", "operator", "relay gizmo " * 200) for n in range(6)])
    model = Model()
    await RecallService([long, ToolArgSource(Database([call("1", "gizmo --go")]))], model).recall(
        RecallRequest(query="gizmo", sources=("messages", "tool_args")), SCOPE)
    assert "tool_args" in {item.source for item in model.calls[0][1]}
    assert tool_args.ToolArgSource.compact and not Source.compact
