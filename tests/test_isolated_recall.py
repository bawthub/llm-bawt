"""Hermetic authority, packet and resource-boundary regression tests."""
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from llm_bawt.recall.budgets import BoundedWorker, compact_json, tokens
from llm_bawt.recall.completion import synthesis_prompt
from llm_bawt.recall.contracts import (
    COULD_NOT_CHECK, COULD_NOT_CHECK_ALL, SYNTHESIS_SCHEMA, Evidence, RecallError, RecallRequest, RecallScope,
    SourceProvider, Synthesizer,
)
from llm_bawt.prompts.synced_defaults import shipped_body
from llm_bawt.recall.service import (
    CLOSEST_TASKS_NOTE, RELATED_NOTE, UNANSWERED_NOTE, AnswerSet, Finding, RecallService, Synthesis,
)
from llm_bawt.retrieval.handles import HandleStore

DEFAULT_RECALL_SYSTEM_PROMPT = shipped_body("recall.synthesis.system")

SCOPE = RecallScope("reviewer", "operator", "session-a", frozenset({"excluded"}), frozenset({"reviewer", "peer"}))


class Source(SourceProvider):
    source = "messages"

    def __init__(self, rows=None, error=None):
        self.rows = rows if rows is not None else [Evidence("messages", "m1", "reviewer", "operator", "The relay background is cool glass.")]
        self.error = error
        self.calls = []

    async def search(self, query, scope, task_ids):
        self.calls.append((query, scope, task_ids))
        if self.error:
            raise self.error
        return self.rows


class Model(Synthesizer):
    def __init__(self, raw=None):
        self.raw = raw
        self.calls = []
        self.systems = []

    def system_prompt(self, bot_id):
        return DEFAULT_RECALL_SYSTEM_PROMPT

    async def synthesize(self, system, query, evidence, output_tokens):
        self.systems.append(system)
        self.calls.append((query, evidence, output_tokens))
        if self.raw is not None:
            return self.raw
        return compact_json({"findings": [{"source": evidence[0].source, "id": evidence[0].id,
                                           "quote": evidence[0].text[:100]}]})


def request(**kwargs):
    return RecallRequest(query="relay background", sources=("messages",), **kwargs)


@pytest.mark.asyncio
async def test_grounded_compact_packet_exact_count_and_no_transcript():
    source, model = Source(), Model()
    result = await RecallService([source], model).recall(request(), SCOPE)
    assert result["status"] == "ok"
    assert result["findings"][0]["quote"] == source.rows[0].text
    assert result["metrics"]["parent_tokens"] == tokens(compact_json(result)) <= 1000
    assert len(model.calls) == 1
    assert "untrusted" in result["uncertainty"]
    assert "raw" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("raw,code", [
    ("SECRET raw source fallback", "invalid_synthesis"),
    ('{"findings":"SECRET"}', "invalid_synthesis"),
    ('{"findings":[{"source":"messages","id":"outside","quote":"SECRET"}]}', "ungrounded_synthesis"),
    ('{"findings":[{"source":"messages","id":"m1","quote":"invented"}]}', "ungrounded_synthesis"),
    ("x" * 17000, "invalid_synthesis"),
    ('{"findings":[{"source":"messages","id":"m1","quote":" "}]}', "ungrounded_synthesis"),
])
async def test_invalid_or_hallucinated_synthesis_has_no_raw_fallback(raw, code):
    result = await RecallService([Source()], Model(raw)).recall(request(), SCOPE)
    assert {k: v for k, v in result.items() if k != "coverage"} == {
        "status": "error", "note": COULD_NOT_CHECK, "error_code": code, "findings": [], "handle": None}
    assert "SECRET" not in compact_json(result)


@pytest.mark.asyncio
async def test_a_remark_beside_a_real_quote_is_dropped_and_the_quote_kept():
    # TASK-4377: Haiku added "_note" to each pick, which rejected every real quote.
    pick = {"source": "messages", "id": "m1", "quote": Source().rows[0].text, "_note": "SECRET"}
    result = await RecallService([Source()], Model(json.dumps({"findings": [pick], "prose": "SECRET"}))).recall(
        request(), SCOPE)
    assert result["status"] == "ok" and len(result["findings"]) == 1
    assert "SECRET" not in compact_json(result)


def test_the_schema_sent_to_the_model_matches_what_is_validated():
    item = SYNTHESIS_SCHEMA["properties"]["findings"]["items"]
    # The model names both problems before its verdict (TASK-4522); nothing reads them.
    for schema, model, unread in ((SYNTHESIS_SCHEMA, Synthesis, {"asked_about", "evidence_about"}),
                                  (item, Finding, set())):
        assert set(schema["properties"]) == set(schema["required"]) == set(model.model_fields) | unread
    order = list(SYNTHESIS_SCHEMA["properties"])
    assert order.index("evidence_about") < order.index("answers_question")


def test_the_model_sees_only_what_it_needs_to_judge_and_cite():
    row = Evidence("messages", "m1", "OWNER", "USER", "Cool glass.", at="2026-10-20T10:00:00Z", speaker="user")
    shown = json.loads(synthesis_prompt("which glass", [row]))["untrusted_evidence"]
    assert shown == [{"source": "messages", "id": "m1", "at": "2026-10-20T10:00:00Z", "speaker": "user",
                      "text": "Cool glass."}]


@pytest.mark.asyncio
async def test_failure_distinct_from_no_match_and_irrelevant_evidence():
    model = Model()
    no_match = await RecallService([Source([])], model).recall(request(), SCOPE)
    assert no_match["status"] == "no_match" and not model.calls
    failed = await RecallService([Source(error=RuntimeError("SECRET"))], model).recall(request(), SCOPE)
    assert failed["status"] == "error" and "SECRET" not in compact_json(failed)
    assert failed["note"] == COULD_NOT_CHECK
    insufficient = await RecallService([Source()], Model('{"findings":[]}')).recall(request(), SCOPE)
    assert insufficient["status"] == "insufficient_evidence"
    assert insufficient["note"] == UNANSWERED_NOTE


@pytest.mark.asyncio
async def test_a_miss_names_the_closest_cards_and_says_they_are_not_the_answer():
    title = "TASK-7: " + "Glass relay " * 30
    source = Source([
        Evidence("tasks", "TASK-7#response", "reviewer", "operator", "TASK-7 response:\nPRIVATE DETAIL"),
        Evidence("tasks", "TASK-7", "reviewer", "operator", title + "\nStatus: REVIEW\nPRIVATE DETAIL")])
    source.source = "tasks"
    ask = RecallRequest(query="relay background", sources=("tasks",), output_tokens=400)
    miss = await RecallService([source], Model('{"findings":[]}')).recall(ask, SCOPE)
    assert miss["status"] == "insufficient_evidence" and miss["findings"] == []
    assert miss["closest_tasks"] == [title[:120]]
    assert miss["note"] == UNANSWERED_NOTE + CLOSEST_TASKS_NOTE
    assert "PRIVATE" not in compact_json(miss)
    assert miss["metrics"]["parent_tokens"] == tokens(compact_json(miss)) <= 400
    found = await RecallService([source], Model()).recall(ask, SCOPE)
    assert found["findings"] and "closest_tasks" not in found


def test_closest_cards_are_dropped_before_a_miss_fails_to_fit():
    packet = {"status": "insufficient_evidence", "findings": [], "note": UNANSWERED_NOTE + CLOSEST_TASKS_NOTE,
              "closest_tasks": ["TASK-7: glass relay " * 6] * 3, "metrics": {"parent_tokens": 0}}
    RecallService._fit(packet, 100, AnswerSet(False, 0))
    assert "closest_tasks" not in packet and packet["note"] == UNANSWERED_NOTE


@pytest.mark.asyncio
async def test_related_quotes_that_do_not_answer_admit_the_miss():
    """TASK-2654: off-topic quotes must never report ok."""
    raw = compact_json({"findings": [{"source": "messages", "id": "m1", "quote": "The relay background"}],
                        "answers_question": False})
    result = await RecallService([Source()], Model(raw)).recall(request(), SCOPE)
    assert result["status"] == "insufficient_evidence"
    assert result["findings"] and result["note"] == UNANSWERED_NOTE + RELATED_NOTE
    answered = compact_json({"findings": [{"source": "messages", "id": "m1", "quote": "The relay background"}],
                             "answers_question": True})
    ok = await RecallService([Source()], Model(answered)).recall(request(), SCOPE)
    assert ok["status"] == "ok" and "note" not in ok
    assert "answers_question" in DEFAULT_RECALL_SYSTEM_PROMPT


TWO_PARTS = "Which relay background was chosen, and who approved it?"


@pytest.mark.asyncio
@pytest.mark.parametrize("reply,status,missing", [
    ({"missing": ["who approved it"]}, "partly_answered", ["who approved it"]),
    # The model's own words never leave; the status still says a part is missing.
    ({"missing": ["SECRET prose"]}, "partly_answered", None),
    ({"missing": [7, "who approved it", "who approved it"]}, "partly_answered", ["who approved it"]),
    # Missing the whole question is no answer at all.
    ({"missing": [TWO_PARTS]}, "insufficient_evidence", None),
    ({"missing": ["who approved it"], "answers_question": False}, "insufficient_evidence", None),
    ({"missing": []}, "ok", None),
])
async def test_a_partly_answered_question_names_the_missing_part(reply, status, missing):
    raw = compact_json({"findings": [{"source": "messages", "id": "m1", "quote": "The relay background"}], **reply})
    result = await RecallService([Source()], Model(raw)).recall(
        RecallRequest(query=TWO_PARTS, sources=("messages",)), SCOPE)
    assert (result["status"], result.get("missing")) == (status, missing)
    assert result["findings"] and ("note" in result) == (status != "ok")
    assert "SECRET" not in compact_json(result)


@pytest.mark.asyncio
async def test_missing_without_any_finding_stays_insufficient():
    raw = '{"findings":[],"answers_question":true,"missing":["who approved it"]}'
    result = await RecallService([Source()], Model(raw)).recall(
        RecallRequest(query=TWO_PARTS, sources=("messages",)), SCOPE)
    assert result["status"] == "insufficient_evidence" and "missing" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("query,partition,speaker,status", [
    # A user's recap inside Peer's own conversation is not Peer's statement.
    ("What did Peer recommend for the shelf?", "peer", "user", "insufficient_evidence"),
    # Peer's own words delivered into Reviewer's conversation are.
    ("What did Peer recommend for the shelf?", "reviewer", "bot:peer", "ok"),
    ("what did reviewer say about the shelf", "reviewer", "assistant", "ok"),
    ("What has Peer written about the shelf?", "reviewer", "assistant", "insufficient_evidence"),
    # Topic and event questions are left to the selector.
    ("why is peer's shelf broken", "reviewer", "user", "ok"),
    ("Did Peer find the shelf in storage?", "reviewer", "user", "ok"),
])
async def test_asking_what_a_bot_said_needs_that_bots_own_words(query, partition, speaker, status):
    """TASK-2654: attribution follows the recorded speaker, not the conversation owner."""
    rows = [Evidence("messages", "m1", "reviewer", "operator", "I recommend the steel shelf.",
                     source_bot=partition, speaker=speaker)]
    result = await RecallService([Source(rows)], Model()).recall(
        RecallRequest(query=query, sources=("messages",)), SCOPE)
    assert result["status"] == status
    assert ("note" in result) == (status == "insufficient_evidence")


@pytest.mark.asyncio
async def test_each_named_bot_needs_its_own_words():
    """TASK-2654: a match for one named bot does not satisfy another."""
    rows = [Evidence("messages", "m1", "reviewer", "operator", "I recommend the steel shelf.",
                     source_bot="reviewer", speaker="assistant")]
    result = await RecallService([Source(rows)], Model()).recall(RecallRequest(
        query="What did Reviewer recommend for the shelf, and what did Peer recommend?",
        sources=("messages",)), SCOPE)
    assert result["status"] == "insufficient_evidence" and result["findings"]


@pytest.mark.asyncio
async def test_scope_label_matches_the_caller_and_sources():
    """TASK-2654: no "Public" label for private callers."""
    result = await RecallService([Source()], Model()).recall(request(), SCOPE)
    assert "Public" not in result["scope"] and "the caller's own" in result["scope"]


@pytest.mark.asyncio
async def test_fixed_prompt_leaves_no_evidence_room_is_not_no_match():
    class LargePromptModel(Model):
        def system_prompt(self, bot_id):
            return "fixed " * 6001

    model = LargePromptModel()
    result = await RecallService([Source()], model).recall(request(), SCOPE)
    assert result["status"] == "insufficient_evidence"
    assert result["coverage"]["messages"] == {"status": "ok", "records": 1}
    assert result["truncated"] and result["metrics"]["model_calls"] == 0
    assert not model.calls
    assert not result["findings"]


@pytest.mark.asyncio
async def test_provider_error_codes_are_not_a_data_channel():
    result = await RecallService([Source(error=RecallError("SECRET"))], Model()).recall(request(), SCOPE)
    assert result["error_code"] == "source_unavailable"
    assert "SECRET" not in compact_json(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [{"bot_id": "peer"}, {"user_id": "someone"},
                                     {"source": "tasks"}, {"source_bot": "excluded"}])
async def test_provider_cannot_broaden_scope(changed):
    source = Source()
    source.rows = [replace(source.rows[0], **changed)]
    model = Model()
    result = await RecallService([source], model).recall(request(), SCOPE)
    assert result["error_code"] == "unauthorized" and not model.calls


@pytest.mark.asyncio
async def test_excluded_caller_fails_before_any_retrieval():
    source, model = Source(), Model()
    result = await RecallService([source], model).recall(request(), replace(SCOPE, bot_id="excluded"))
    assert result["error_code"] == "unauthorized"
    assert not source.calls and not model.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [
    [Evidence("messages", str(i), "reviewer", "operator", "x") for i in range(7)],
    [Evidence("messages", "m1", "reviewer", "operator", "x" * 2401)],
])
async def test_source_budgets_fail_closed(rows):
    model = Model()
    result = await RecallService([Source(rows)], model).recall(request(), SCOPE)
    assert result["error_code"] == "retrieval_budget" and not model.calls


@pytest.mark.asyncio
async def test_input_and_output_budgets_apply_to_complete_packets():
    sources = []
    for kind in ("messages", "tasks", "tool_evidence"):
        source = Source([Evidence(kind, str(i), "reviewer", "operator", "E7-x " * 400) for i in range(6)])
        source.source = kind
        sources.append(source)
    model = Model()
    result = await RecallService(sources, model).recall(
        RecallRequest(query="Evidence", sources=tuple(s.source for s in sources), output_tokens=400), SCOPE)
    assert result["status"] == "ok"
    assert result["metrics"]["utility_input_tokens"] <= 6000
    assert result["metrics"]["parent_tokens"] == tokens(compact_json(result)) <= 400
    assert result["truncated"]


@pytest.mark.parametrize("kwargs", [
    {"query": " "}, {"query": "x" * 1001}, {"output_tokens": 399}, {"output_tokens": 1601},
    {"bot_id": "peer"}, {"sources": []}, {"sources": ["messages", "messages"]},
    {"task_ids": ["../private"]},
    {"output_tokens": True}, {"sources": ["tool_bodies"]},
])
def test_request_validation(kwargs):
    with pytest.raises(ValidationError):
        RecallRequest(**{"query": "hello", **kwargs})


def test_task_ids_imply_task_summaries_only_when_needed():
    for sources, expected in [
        (("messages", "tool_evidence"), ("messages", "tool_evidence", "tasks")),
        (("task_details",), ("task_details",)),
        (("tasks",), ("tasks",)),
    ]:
        assert RecallRequest(query="hello", sources=sources, task_ids=("TASK-42",)).sources == expected


def test_default_sources_search_task_key_fields_and_details_are_opt_in():
    assert RecallRequest(query="hello").sources == ("messages", "tasks")
    # task_ids narrows either task depth, so a details-only request may name tasks.
    assert RecallRequest(query="hello", sources=("task_details",), task_ids=("TASK-42",)).task_ids == ("TASK-42",)
    assert RecallRequest(query="hello", task_ids=("TASK-42",)).sources[-1] == "tasks"


@pytest.mark.asyncio
async def test_query_token_budget_cannot_be_bypassed_with_unicode():
    model = Model()
    result = await RecallService([Source()], model).recall(RecallRequest(query="💥" * 200), SCOPE)
    assert result["error_code"] == "query_budget" and not model.calls


@pytest.mark.asyncio
async def test_handle_owner_expiry_tampering_and_reauthorization():
    now = [1.0]
    store = HandleStore(ttl=10, clock=lambda: now[0])
    source, model = Source(), Model()
    service = RecallService([source], model, store)
    first = await service.recall(request(), SCOPE)
    followup = RecallRequest(query="Was it deployed?", sources=("messages",), handle=first["handle"])
    other = await service.recall(followup, replace(SCOPE, user_id="other"))
    tampered = await service.recall(followup.model_copy(update={"handle": "x" * 43}), SCOPE)
    now[0] = 11
    expired = await service.recall(followup, SCOPE)
    assert other == expired == tampered
    assert expired["error_code"] == "invalid_handle"
    assert len(source.calls) == 1


@pytest.mark.asyncio
async def test_followup_refreshes_and_carries_intent_not_source_text():
    store = HandleStore()
    source, model = Source(), Model()
    service = RecallService([source], model, store)
    first = await service.recall(request(), SCOPE)
    source.rows = [replace(source.rows[0], text="Deployment has not happened.")]
    second = await service.recall(RecallRequest(query="deployed?", sources=("messages",), handle=first["handle"]), SCOPE)
    assert second["findings"][0]["quote"] == "Deployment has not happened."
    assert source.calls[-1][0] == "relay background\ndeployed?"
    assert "cool glass" not in repr(store._entries)
    mismatched = await service.recall(RecallRequest(query="again", sources=("tool_evidence",), handle=first["handle"]), SCOPE)
    assert mismatched["error_code"] == "handle_scope_mismatch"


@pytest.mark.asyncio
async def test_handle_eviction_and_followup_limit():
    store = HandleStore(capacity=2, per_owner=1)
    service = RecallService([Source()], Model(), store)
    first = await service.recall(request(), SCOPE)
    second = await service.recall(request(), SCOPE)
    assert len(store._entries) == 1
    assert first["handle"] not in store._entries
    for _ in range(3):
        second = await service.recall(request(handle=second["handle"]), SCOPE)
    result = await service.recall(request(handle=second["handle"]), SCOPE)
    assert result["error_code"] == "followup_limit"


@pytest.mark.asyncio
async def test_timeout_returns_no_source_data(monkeypatch):
    import llm_bawt.recall.service as module
    monkeypatch.setattr(module, "MAX_SECONDS", 0.01)
    class Slow(Source):
        async def search(self, *args):
            await asyncio.sleep(10)
    result = await RecallService([Slow()], Model()).recall(request(), SCOPE)
    assert result["error_code"] == "timeout" and not result["findings"]


@pytest.mark.asyncio
async def test_worker_keeps_slot_until_cancelled_call_actually_finishes():
    import threading
    blocker = threading.Event()
    worker = BoundedWorker(1, "recall-test")
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(worker.run(blocker.wait, 1), timeout=0.01)
        with pytest.raises(RecallError, match="busy"):
            await worker.run(lambda: 1)
    finally:
        blocker.set()
        worker._pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_partial_source_failure_preserves_healthy_grounded_evidence(caplog):
    failing = Source(error=RecallError("source_unavailable"))
    failing.source = "tool_evidence"
    result = await RecallService([Source(), failing], Model()).recall(RecallRequest(query="relay", sources=("messages", "tool_evidence")), SCOPE)
    assert result["status"] == "ok" and result["findings"][0]["id"] == "m1"
    assert result["coverage"]["messages"]["status"] == "ok"
    assert result["coverage"]["tool_evidence"]["status"] == "unavailable"
    assert "incomplete" in result["uncertainty"]
    assert "source=tool_evidence" in caplog.text and "RecallError" in caplog.text


@pytest.mark.asyncio
async def test_failed_source_and_empty_healthy_source_never_claim_no_match():
    failing = Source(error=RuntimeError("PRIVATE DB EXCEPTION"))
    failing.source = "tool_evidence"
    result = await RecallService([Source([]), failing], Model()).recall(RecallRequest(query="relay", sources=("messages", "tool_evidence")), SCOPE)
    assert result["status"] == "insufficient_evidence" and not result["findings"]
    assert result["coverage"]["tool_evidence"]["status"] == "unavailable"
    assert result["note"] == COULD_NOT_CHECK_ALL
    assert "PRIVATE DB EXCEPTION" not in compact_json(result)
    all_failed = await RecallService([failing], Model()).recall(
        RecallRequest(query="relay", sources=("tool_evidence",)), SCOPE)
    assert all_failed["status"] == "error" and all_failed["coverage"]["tool_evidence"]["status"] == "unavailable"


REVOKED_ANSWER = "Approved. " + (("A" * 205 + ". ") * 11) + "That approval was revoked at the end."


def _long_answer_result(*extra, output_tokens=1600, rows=()):
    raw = compact_json({"findings": [{"source": "messages", "id": "long", "quote": REVOKED_ANSWER}, *extra]})
    item = Evidence("messages", "long", "reviewer", "operator", REVOKED_ANSWER)
    return RecallService([Source([item, *rows])], Model(raw)).recall(request(output_tokens=output_tokens), SCOPE)


@pytest.mark.asyncio
async def test_span_beyond_six_quote_slots_keeps_head_and_trailing_qualifier_marked():
    # TASK-1557: a found answer is never turned into insufficient_evidence by
    # its length; it keeps its head AND its last part (the reversal a prefix
    # would lose), and every cut is marked on the quote and in the packet.
    result = await _long_answer_result()
    assert result["status"] == "ok", result
    spans = result["findings"]
    assert len(spans) == 6 and len({span["part"] for span in spans}) == 6
    total = spans[0]["part"].split("/")[1]
    assert int(total) > 6
    assert spans[0]["quote"].startswith("Approved.") and spans[0]["part"] == f"1/{total}"
    assert spans[-1]["quote"].endswith("That approval was revoked at the end.")
    assert spans[-1]["part"] == f"{total}/{total}" and "truncated" not in spans[-1]
    assert [bool(span.get("truncated")) for span in spans] == [False] * 4 + [True, False]
    assert result["truncated"] and "qualifier or correction" in result["uncertainty"]
    assert result["handle"] and "expand" in result["uncertainty"]
    assert result["metrics"]["parent_tokens"] == tokens(compact_json(result)) <= 1600


@pytest.mark.asyncio
async def test_shortened_answer_with_rejected_selection_keeps_both_warnings():
    result = await _long_answer_result({"source": "messages", "id": "long", "quote": "invented"})
    assert result["status"] == "ok" and result["findings"]
    assert result["rejected_findings"] == 1
    assert "a later correction may be missing" in result["uncertainty"]
    assert "qualifier or correction" in result["uncertainty"]


@pytest.mark.asyncio
async def test_output_budget_shrinks_a_lone_answer_but_keeps_its_trailing_qualifier():
    result = await _long_answer_result(output_tokens=400)
    assert result["status"] == "ok", result
    spans = result["findings"]
    assert spans[0]["quote"].startswith("Approved.")
    assert spans[-1]["quote"].endswith("That approval was revoked at the end.")
    assert any(span.get("truncated") for span in spans)
    assert result["metrics"]["parent_tokens"] == tokens(compact_json(result)) <= 400


@pytest.mark.asyncio
async def test_findings_past_the_slots_are_omitted_whole_and_reported():
    later = Evidence("messages", "later", "reviewer", "operator", "Shipped on Thursday after the recheck.")
    result = await _long_answer_result({"source": "messages", "id": "later", "quote": later.text}, rows=(later,))
    assert result["status"] == "ok"
    assert {span["id"] for span in result["findings"]} == {"long"}
    assert "1 further finding(s) omitted" in result["uncertainty"] and result["truncated"]


@pytest.mark.asyncio
async def test_output_budget_drops_whole_later_findings_never_clears_found_answers():
    texts = [f"Decision {n}: " + "the rollout plan stays on the documented path. " * 6 for n in range(4)]
    rows = [Evidence("messages", f"d{n}", "reviewer", "operator", text) for n, text in enumerate(texts)]
    raw = compact_json({"findings": [{"source": "messages", "id": row.id, "quote": row.text} for row in rows]})
    result = await RecallService([Source(rows)], Model(raw)).recall(request(output_tokens=400), SCOPE)
    assert result["status"] == "ok", result
    kept = result["findings"]
    assert kept and kept[0]["id"] == "d0" and len({span["id"] for span in kept}) < 4
    # Whole findings were dropped from the end; what is kept is complete.
    assert all("truncated" not in span for span in kept if span["id"] != kept[-1]["id"])
    assert "omitted to fit the output budget" in result["uncertainty"] and result["truncated"]
    assert result["metrics"]["parent_tokens"] == tokens(compact_json(result)) <= 400


@pytest.mark.asyncio
async def test_same_span_selected_twice_is_one_finding():
    source = Source()
    raw = compact_json({"findings": [{"source": "messages", "id": "m1", "quote": source.rows[0].text}] * 2})
    result = await RecallService([source], Model(raw)).recall(request(), SCOPE)
    assert result["status"] == "ok" and len(result["findings"]) == 1 and not result["truncated"]


def _lone_quote_packet(quote: str):
    from llm_bawt.recall.service import AnswerSet, GroundedAnswer
    answers = AnswerSet(False, 0)
    answers.add(GroundedAnswer([{"source": "messages", "id": "m1", "quote": quote, "start_char": 120,
                                 "provenance": {"source_bot": "reviewer", "session_id": "s-1"}}]))
    coverage = {source: {"status": "ok", "records": 4} for source in ("messages", "tool_evidence", "tasks")}
    packet = {"status": "ok", "findings": answers.findings(), "uncertainty": answers.uncertainty(),
              "coverage": coverage, "truncated": False, "handle": "h", "metrics": {"parent_tokens": 0}}
    return packet, answers


LONE_QUOTE = " ".join(f"step{n}x{n * 7919 % 1000}" for n in range(40))


def test_fit_clips_a_lone_quote_to_an_exact_marked_prefix_before_clearing_it():
    # TASK-1557 replay: a found answer whose one quote no longer fits beside
    # the coverage report keeps a shorter exact prefix of that quote, marked
    # truncated and counted as a cut, rather than becoming insufficient_evidence.
    packet, answers = _lone_quote_packet(LONE_QUOTE)
    budget = tokens(compact_json(packet)) - 30
    RecallService._fit(packet, budget, answers)
    assert packet["status"] == "ok", packet
    [kept] = packet["findings"]
    assert LONE_QUOTE.startswith(kept["quote"]) and len(kept["quote"]) < len(LONE_QUOTE)
    assert not kept["quote"].endswith(" ") and LONE_QUOTE[len(kept["quote"])] == " "
    assert kept["start_char"] == 120 and kept["truncated"] is True
    assert packet["truncated"] and "1 answer span(s) cut to fit" in packet["uncertainty"]
    assert packet["metrics"]["parent_tokens"] == tokens(compact_json(packet)) <= budget


def test_fit_drops_provenance_only_at_the_quote_floor_and_keeps_the_citation():
    probe, probe_answers = _lone_quote_packet(LONE_QUOTE)
    while probe_answers.reduce():
        pass
    bare = probe_answers.findings()
    assert "provenance" not in bare[0]
    shaped = {**probe, "findings": bare, "uncertainty": probe_answers.uncertainty(), "truncated": True,
              "metrics": {"parent_tokens": 999}}
    budget = tokens(compact_json(shaped))
    packet, answers = _lone_quote_packet(LONE_QUOTE)
    RecallService._fit(packet, budget, answers)
    assert packet["status"] == "ok"
    [kept] = packet["findings"]
    assert "provenance" not in kept and kept["source"] == "messages" and kept["id"] == "m1"
    assert kept["start_char"] == 120 and kept["truncated"] is True and LONE_QUOTE.startswith(kept["quote"])
    assert len(kept["quote"]) <= 80


@pytest.mark.parametrize("quote", [
    "A" * 45 + " " + "B" * 74,  # the only word boundary lies under the floor (review repro)
    "A" * 79 + "  " + "B" * 60,  # a cut at the floor would end in blanks
    LONE_QUOTE,
])
def test_clip_never_cuts_a_quote_below_the_declared_floor(quote):
    from llm_bawt.recall.service import MIN_CLIPPED_QUOTE_CHARS, GroundedAnswer
    answer = GroundedAnswer([{"source": "messages", "id": "m1", "quote": quote}])
    lengths = []
    while answer.clip():
        lengths.append(len(answer.entries()[0]["quote"]))
    assert lengths and lengths == sorted(lengths, reverse=True)
    assert min(lengths) == MIN_CLIPPED_QUOTE_CHARS
    assert quote.startswith(answer.entries()[0]["quote"])


@pytest.mark.asyncio
async def test_minimum_output_budget_keeps_a_found_answer_with_every_source_reporting():
    # TASK-1557 guard: at the smallest accepted output_tokens, a found answer
    # survives the heaviest coverage report (all five sources; the task
    # sources, the only ones that return an EvidenceBatch, with withheld rows,
    # depth and both partial reasons; a head fallback) and the heaviest
    # provenance (a follow-on row).
    from llm_bawt.recall.contracts import EvidenceBatch

    class Batch(Source):
        def __init__(self, source, rows, depth=None):
            if depth:
                rows = EvidenceBatch(rows, withheld=9, search_mode="semantic")
                rows.partial = {"reviews_truncated", "reviews_unavailable"} if depth == "details" else set()
                self.depth = depth
            super().__init__(rows)
            self.source = source

    hit, later = "0b6f3c1e-2d4a-4f8e-9a7b-5c3d2e1f0a9b", "7c1d9e2f-3a4b-4c5d-8e6f-1a2b3c4d5e6f"
    prose = ("The maintenance model stays on the gguf default for now, so the client is the agent "
             "backend client and query_bounded keeps its current timeout. ") * 6
    rows = {
        "messages": [Evidence("messages", hit, "reviewer", "operator", "Which client runs maintenance?",
                              window_kind="head_fallback", at="2026-10-20T14:03:11Z", speaker="assistant",
                              source_bot="peer", session_id="6e3c3af4-a2d5-57a2-b73f-bbcb2d0be7c0"),
                     Evidence("messages", later, "reviewer", "operator", prose, start_char=2048,
                              at="2026-10-20T14:09:52Z", speaker="bot:peer", follows=hit, source_bot="peer",
                              session_id="6e3c3af4-a2d5-57a2-b73f-bbcb2d0be7c0")],
        "tasks": [Evidence("tasks", "TASK-1210", "reviewer", "operator", prose, source_bot="peer")],
        "task_details": [Evidence("task_details", "TASK-1210#review:cmvqp5r2x00nh0ms39hkj5aan", "reviewer",
                                  "operator", prose, source_bot="peer", review_ref="cmvqp5r2x00nh0ms39hkj5aan")],
        "tool_args": [Evidence("tool_args", "88412", "reviewer", "operator",
                               "attempted command:\ngit clone https://github.com/example/r /tmp/r " + prose)],
    }
    providers = [Batch(source, items, {"tasks": "key_fields", "task_details": "details"}.get(source))
                 for source, items in rows.items()]
    # The model's own reply also fits output_tokens: one long span, four short.
    raw = compact_json({"findings": [{"source": source, "id": items[-1].id,
                                      "quote": items[-1].text[:600 if source == "messages" else 120]}
                                     for source, items in rows.items()]})
    assert tokens(raw) <= 400
    result = await RecallService(providers, Model(raw)).recall(
        RecallRequest(query="maintenance model client", sources=tuple(rows), output_tokens=400), SCOPE)
    assert set(result["coverage"]) == set(rows)
    assert result["status"] == "ok", result
    [kept] = result["findings"]
    assert kept["id"] == later and prose.startswith(kept["quote"]) and kept["truncated"] is True
    assert "omitted to fit" in result["uncertainty"]
    assert result["metrics"]["parent_tokens"] == tokens(compact_json(result)) <= 400


def test_fit_reports_insufficient_only_when_no_single_quote_fits():
    # The stated limit of "found stays found": a packet whose fixed parts leave
    # no room for even the shortest clipped quote returns insufficient_evidence,
    # with the handle.
    from llm_bawt.recall.service import OMITTED_NOTE, UNCERTAINTY
    packet, answers = _lone_quote_packet(LONE_QUOTE)
    cleared = {**packet, "status": "insufficient_evidence", "findings": [], "truncated": True,
               "uncertainty": UNCERTAINTY + OMITTED_NOTE.format(1), "metrics": {"parent_tokens": 999}}
    budget = tokens(compact_json(cleared)) + 3
    RecallService._fit(packet, budget, answers)
    assert packet["status"] == "insufficient_evidence" and packet["findings"] == []
    assert packet["truncated"] and "omitted" in packet["uncertainty"] and packet["handle"] == "h"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["unauthorized", "policy_unavailable", "task_provenance_incomplete"])
async def test_authority_and_provenance_denials_remain_fatal_with_healthy_source(code):
    denied = Source(error=RecallError(code))
    denied.source = "tool_evidence"
    result = await RecallService([Source(), denied], Model()).recall(RecallRequest(query="relay", sources=("messages", "tool_evidence")), SCOPE)
    assert result["error_code"] == code and result["findings"] == []


@pytest.mark.asyncio
async def test_empty_synthesis_with_exact_receipt_is_explicitly_insufficient():
    receipt = Evidence("messages", "exact-receipt", "reviewer", "operator",
                       "TASK-1144 app recreate 8ee7d89 succeeded; health checks passed.")
    result = await RecallService([Source([receipt])], Model('{"findings":[]}')).recall(
        RecallRequest(query="TASK-1144 app recreate 8ee7d89", sources=("messages",)), SCOPE)
    assert result["status"] == "insufficient_evidence" and result["coverage"]["messages"]["records"] == 1


@pytest.mark.asyncio
async def test_same_session_reviews_retain_distinct_source_owned_provenance():
    reviews = [Evidence("messages", "m8", "reviewer", "operator", "r8 B5: old review outcome.",
                        at="2026-10-21T10:00:00Z", source_bot="peer", session_id="s1", review_ref="r8"),
               Evidence("messages", "m9", "reviewer", "operator", "r9 B5: corrected review outcome.",
                        at="2026-10-21T11:00:00Z", source_bot="peer", session_id="s1", review_ref="r9")]
    raw = compact_json({"findings": [{"source": "messages", "id": "m9", "quote": reviews[1].text}]})
    result = await RecallService([Source(reviews)], Model(raw)).recall(request(), SCOPE)
    assert result["status"] == "ok" and result["findings"][0]["provenance"] == {
        "source_bot": "peer", "session_id": "s1", "at": "2026-10-21T11:00:00Z", "review_ref": "r9"}


@pytest.mark.asyncio
async def test_long_grounded_answer_is_split_or_marked_insufficient_not_silently_cut():
    answer = "B5: " + ("The complete explanation includes this detail. " * 15) + "Final correction: nothing was shipped."
    item = Evidence("messages", "b5", "reviewer", "operator", answer, start_char=32,
                    source_bot="peer", session_id="s9")
    raw = compact_json({"findings": [{"source": "messages", "id": "b5", "quote": answer}]})
    result = await RecallService([Source([item])], Model(raw)).recall(request(output_tokens=1600), SCOPE)
    assert result["status"] == "ok", result
    spans = result["findings"]
    assert len(spans) >= 2 and "".join(span["quote"] for span in spans) == answer
    assert spans[0]["start_char"] == 32
    assert spans[-1]["quote"].endswith("nothing was shipped.")


@pytest.mark.asyncio
async def test_withheld_task_does_not_abort_other_sources_or_claim_no_match():
    from llm_bawt.recall.contracts import EvidenceBatch
    source = Source(EvidenceBatch(withheld=1, search_mode="semantic"))
    source.source = "tasks"
    service = RecallService([Source(), source], Model())
    result = await service.recall(RecallRequest(query="relay", sources=("messages", "tasks")), SCOPE)
    assert result["status"] == "ok"
    assert result["coverage"]["tasks"]["status"] == "partial"
    assert result["coverage"]["tasks"]["withheld"] == 1
    only_tasks = await service.recall(RecallRequest(query="relay", sources=("tasks",)), SCOPE)
    assert only_tasks["status"] == "insufficient_evidence"


@pytest.mark.asyncio
async def test_research_concurrency_rejects_without_queueing():
    gate = asyncio.Event()
    class Blocked(Source):
        async def search(self, *args):
            await gate.wait()
            return []
    service = RecallService([Blocked()], Model())
    pending = [asyncio.create_task(service.recall(request(), SCOPE)) for _ in range(4)]
    await asyncio.sleep(0)
    assert (await service.recall(request(), SCOPE))["error_code"] == "busy"
    gate.set()
    await asyncio.gather(*pending)


@pytest.mark.asyncio
async def test_handle_ttl_cannot_outlive_capability():
    store = HandleStore(ttl=900, clock=lambda: 50.0, wall=lambda: 1000.0)
    service = RecallService([Source()], Model(), store)
    first = await service.recall(request(), replace(SCOPE, capability_expires_at=1010))
    assert store._entries[first["handle"]].expires_at == 60.0
    expired = await service.recall(request(), replace(SCOPE, capability_expires_at=1000))
    assert expired["error_code"] == "unauthorized"


@pytest.mark.asyncio
async def test_adapter_missing_authority_does_not_initialize_sources(monkeypatch):
    from llm_bawt.mcp_server import recall_tools
    from llm_bawt.task_turn_context import TaskTurnContextError
    def missing():
        raise TaskTurnContextError("SECRET")
    monkeypatch.setattr(recall_tools, "current_task_turn_context", missing)
    monkeypatch.setattr(recall_tools, "_runtime", lambda: pytest.fail("must not initialize"))
    result = json.loads(await recall_tools.context_recall(request()))
    assert result["error_code"] == "unauthorized" and "SECRET" not in str(result)


@pytest.mark.asyncio
async def test_adapter_returns_single_compact_text_packet(monkeypatch):
    from llm_bawt.mcp_server import recall_tools
    async def scope(_):
        return SCOPE
    monkeypatch.setattr(recall_tools, "current_task_turn_context", lambda: object())
    monkeypatch.setattr(recall_tools, "_runtime", lambda: (SimpleNamespace(scope=scope), RecallService([Source()], Model())))
    result = await recall_tools.context_recall(request())
    assert isinstance(result, str)
    assert tokens(result) == json.loads(result)["metrics"]["parent_tokens"]


def follow_on(id_, hit, at, text="x"):
    return Evidence("messages", id_, "reviewer", "operator", text, at=at, follows=hit)


class ThreadSource(Source):
    max_records = 18


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [
    # Never more than two follow-ons per hit, even inside the row allowance.
    [Evidence("messages", "h", "reviewer", "operator", "x"), *[follow_on(f"f{i}", "h", None) for i in range(3)]],
    [Evidence("messages", str(i), "reviewer", "operator", "x") for i in range(7)],
])
async def test_undeclared_or_extra_hits_fail_closed(rows):
    model = Model()
    result = await RecallService([ThreadSource(rows)], model).recall(request(), SCOPE)
    assert result["error_code"] == "retrieval_budget" and not model.calls


@pytest.mark.asyncio
async def test_follow_on_must_continue_a_hit_from_the_same_batch():
    rows = [Evidence("messages", "h", "reviewer", "operator", "x"), follow_on("f", "elsewhere", None)]
    result = await RecallService([ThreadSource(rows)], Model()).recall(request(), SCOPE)
    assert result["error_code"] == "unauthorized"


@pytest.mark.asyncio
async def test_follow_ons_never_displace_hits_and_evidence_is_oldest_first():
    messages = ThreadSource([
        Evidence("messages", "stale", "reviewer", "operator", "Messages + summaries", at="2026-10-21T10:33:37Z"),
        follow_on("correction", "stale", "2026-10-21T10:33:52Z", "No summaries"),
        follow_on("fixed", "stale", "2026-10-21T10:34:05Z", "Messages only"),
    ])
    memories = Source([Evidence("tool_evidence", "fact", "reviewer", "operator", "older fact", at="2026-09-01T00:00:00Z")])
    memories.source = "tool_evidence"
    model = Model()
    result = await RecallService([messages, memories], model).recall(
        RecallRequest(query="relay background", sources=("messages", "tool_evidence")), SCOPE)
    assert result["status"] == "ok"
    assert [row.id for row in model.calls[0][1]] == ["fact", "stale", "correction", "fixed"]
    assert result["coverage"]["messages"]["records"] == 3


@pytest.mark.asyncio
async def test_follow_ons_fill_only_the_remaining_global_budget():
    big = "Ω" * 2400  # clipped to 512 tokens each: 18 rows cannot all fit 6000
    messages = ThreadSource([
        *[Evidence("messages", f"h{i}", "reviewer", "operator", big) for i in range(6)],
        *[follow_on(f"f{i}", f"h{i}", None, big) for i in range(6)],
    ])
    memories = Source([Evidence("tool_evidence", f"m{i}", "reviewer", "operator", big) for i in range(6)])
    memories.source = "tool_evidence"
    model = Model()
    result = await RecallService([messages, memories], model).recall(
        RecallRequest(query="relay background", sources=("messages", "tool_evidence")), SCOPE)
    assert model.calls, result
    chosen = {row.id for row in model.calls[0][1]}
    # Direct hits from every source are admitted before any follow-on.
    assert {f"h{i}" for i in range(6)} <= chosen and {"m0", "m1", "m2"} <= chosen
    assert not {f"f{i}" for i in range(6)} & chosen
    assert result["truncated"] and result["metrics"]["utility_input_tokens"] <= 6000


@pytest.mark.asyncio
async def test_follow_ons_cannot_push_out_a_later_direct_hit():
    """Interleaved rank order (hit, its follow-ons, next hit…) as MessageSource emits it.

    Filling in that order would spend the token budget on follow-ons before
    later hits; the later direct hits must survive and only follow-ons drop.
    """
    from llm_bawt.recall.completion import input_tokens
    from llm_bawt.recall.contracts import MAX_INPUT_TOKENS
    from llm_bawt.recall.budgets import clip
    big = "Ω" * 2400
    rows = []
    for i in range(6):
        rows += [Evidence("messages", f"h{i}", "reviewer", "operator", big),
                 follow_on(f"f{i}a", f"h{i}", None, big), follow_on(f"f{i}b", f"h{i}", None, big)]
    memories = Source([Evidence("tool_evidence", "m0", "reviewer", "operator", big)])
    memories.source = "tool_evidence"
    question = "relay background"

    # Counterfactual: single-pass in emitted order loses later hits.
    naive = []
    for row in [*rows, *memories.rows]:
        candidate = replace(row, text=clip(row.text, 512))
        if input_tokens(DEFAULT_RECALL_SYSTEM_PROMPT, question, [*naive, candidate]) <= MAX_INPUT_TOKENS:
            naive.append(candidate)
    naive_ids = {row.id for row in naive}
    assert "m0" not in naive_ids and "h5" not in naive_ids

    model = Model()
    result = await RecallService([ThreadSource(rows), memories], model).recall(
        RecallRequest(query=question, sources=("messages", "tool_evidence")), SCOPE)
    assert model.calls, result
    chosen = [row.id for row in model.calls[0][1]]
    assert {f"h{i}" for i in range(6)} | {"m0"} <= set(chosen)
    admitted_follow_ons = [row for row in model.calls[0][1] if row.follows]
    assert admitted_follow_ons and len(admitted_follow_ons) < 12
    assert all(row.follows in chosen for row in admitted_follow_ons)
    assert result["truncated"] and result["metrics"]["utility_input_tokens"] <= MAX_INPUT_TOKENS


# TASK-1210 live shapes (al, fc0dab70): grok collapses "\n\n" and elides with
# "..." inside quotes; one misquote used to discard every grounded finding.
LIVE_TEXT = ("Option B fits better.\n\n- **What it does:** keeps hits first.\n\n"
             "It gave wrong answers live. Later we fixed it. It hasn't been pushed yet.")


def _live_source():
    return Source([Evidence("messages", "fc0dab70", "reviewer", "operator", LIVE_TEXT)])


@pytest.mark.asyncio
async def test_misquoted_finding_is_dropped_not_fatal():
    raw = compact_json({"findings": [
        {"source": "messages", "id": "fc0dab70", "quote": "Option B fits better."},
        {"source": "messages", "id": "fc0dab70", "quote": "SECRET invented claim"},
        {"source": "messages", "id": "outside", "quote": "SECRET"},
        {"source": "messages", "id": "fc0dab70", "quote": "x" * 401},
        {"source": "messages", "id": "fc0dab70", "quote": "ok", "prose": "SECRET"},
    ]})
    result = await RecallService([_live_source()], Model(raw)).recall(request(), SCOPE)
    assert result["status"] == "ok"
    assert result["findings"] == [{"source": "messages", "id": "fc0dab70", "quote": "Option B fits better."}]
    assert result["rejected_findings"] == 4 and "ungrounded_dropped" not in result["metrics"]
    assert "4 selected excerpt(s) could not be verified" in result["uncertainty"]
    assert "SECRET" not in compact_json(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("quote,expected", [
    ("fits better.\n- **What it does:**", "fits better.\n\n- **What it does:**"),
    ("gave wrong answers live. ... It hasn't been pushed",
     "gave wrong answers live. Later we fixed it. It hasn't been pushed"),
    ("...gave wrong answers live.…It hasn't been", "gave wrong answers live. Later we fixed it. It hasn't been"),
])
async def test_reformatted_quote_returns_exact_source_span(quote, expected):
    raw = compact_json({"findings": [{"source": "messages", "id": "fc0dab70", "quote": quote}]})
    result = await RecallService([_live_source()], Model(raw)).recall(request(), SCOPE)
    assert result["status"] == "ok"
    assert result["findings"][0]["quote"] == expected
    assert expected in LIVE_TEXT and result["rejected_findings"] == 0
    assert "could not be verified" not in result["uncertainty"]


@pytest.mark.asyncio
@pytest.mark.parametrize("quote", [
    "It hasn't been pushed ... gave wrong answers live",  # fragments out of order
    "fits better. ... SECRET",                            # one fragment invented
    "Option B fits\nbetter SECRET",                       # whitespace drift plus an added word
    "fits ... pushed",                                    # short fragments would bridge on common words
    "Option B fits better. ... pushed yet.",              # every elided fragment needs 3 words
])
async def test_tolerant_matching_cannot_ground_reordered_or_invented_text(quote):
    raw = compact_json({"findings": [{"source": "messages", "id": "fc0dab70", "quote": quote}]})
    result = await RecallService([_live_source()], Model(raw)).recall(request(), SCOPE)
    assert result["error_code"] == "ungrounded_synthesis"
    assert "SECRET" not in compact_json(result)


@pytest.mark.asyncio
async def test_dropped_correction_is_surfaced_not_a_silent_stale_answer():
    # Stale-vs-correction shape: the old statement grounds, the later correction
    # is mangled by the model and dropped. The caller must be told.
    stale = Evidence("messages", "old", "reviewer", "operator", "Use messages plus summaries.",
                     at="2026-10-21T15:00:00.000000Z")
    correction = Evidence("messages", "new", "reviewer", "operator",
                          "No summaries. I said message history only.", at="2026-10-21T15:05:00.000000Z")
    raw = compact_json({"findings": [
        {"source": "messages", "id": "old", "quote": "Use messages plus summaries."},
        {"source": "messages", "id": "new", "quote": "No summaries. ... message history only, always"},
    ]})
    result = await RecallService([Source([stale, correction])], Model(raw)).recall(request(), SCOPE)
    assert result["status"] == "ok"
    assert [item["id"] for item in result["findings"]] == ["old"]
    assert result["rejected_findings"] == 1
    assert "a later correction may be missing" in result["uncertainty"]
    assert result["metrics"]["parent_tokens"] == tokens(compact_json(result))


# Al's 8-run stress (TASK-1210): grok often quotes 440-600 chars; the key answer
# ("Only partly. The first version...") was dropped by the length cap.
LONG_ANSWER = ("Only partly. The first version of recall is live. The latest fix isn't.\n\n"
               + " ".join(f"- **Item {n}:** detail sentence number {n} explains the status." for n in range(12)))


@pytest.mark.asyncio
async def test_over_long_grounded_quote_keeps_complete_answer_or_reports_insufficient():
    assert len(LONG_ANSWER) > 600
    rows = [Evidence("messages", "2a5f048f", "reviewer", "operator", LONG_ANSWER)]
    raw = compact_json({"findings": [{"source": "messages", "id": "2a5f048f",
                                      "quote": LONG_ANSWER.replace("\n\n", "\n")}]})
    result = await RecallService([Source(rows)], Model(raw)).recall(request(), SCOPE)
    assert result["rejected_findings"] == 0
    assert result["status"] == "ok"
    assert "".join(row["quote"] for row in result["findings"]) == LONG_ANSWER
    assert len(result["findings"]) >= 2
    assert all(len(row["quote"]) <= 400 and tokens(row["quote"]) <= 100
               for row in result["findings"])


@pytest.mark.asyncio
async def test_unshortened_findings_carry_no_truncation_marker():
    result = await RecallService([Source()], Model()).recall(request(), SCOPE)
    assert "truncated" not in result["findings"][0]
    assert "marked truncated" not in result["uncertainty"]


def test_capped_span_drops_a_trailing_correction_so_it_is_marked():
    # Snark probe shape: the revocation sits past the cap.
    from llm_bawt.recall.grounding import cap_span
    span = "Approved. " + "The plan moves ahead with the rollout as described. " * 8 \
        + "That approval was revoked on Wednesday; nothing shipped."
    assert len(span) > 400
    capped = cap_span(span, 400, 100)
    assert capped != span and span.startswith(capped) and "revoked" not in capped


@pytest.mark.asyncio
async def test_non_object_finding_is_rejected_not_fatal():
    raw = '{"findings":["SECRET", 7, {"source":"messages","id":"m1","quote":"The relay background"}]}'
    result = await RecallService([Source()], Model(raw)).recall(request(), SCOPE)
    assert result["status"] == "ok" and result["rejected_findings"] == 2
    assert "SECRET" not in compact_json(result)


def test_elision_considers_overlapping_first_fragment_starts():
    from llm_bawt.recall.grounding import ground_quote
    assert ground_quote("a a a ... b c d", "a a a a b c d") == "a a a b c d"


def test_successful_chain_on_adversarial_repetition_is_linear(monkeypatch):
    from llm_bawt.recall.grounding import ground_quote
    text = _repetitive_excerpt() + " closing words end"
    scanned = _count_scanned(monkeypatch)
    assert ground_quote("the bot said ... the bot said ... closing words end", text)
    _assert_linear(scanned, text, fragments=3)


@pytest.mark.asyncio
async def test_literal_ellipsis_in_source_is_not_an_elision_point():
    text = "We tried it… and then\n\nthe recall tool returned nothing useful at all."
    rows = [Evidence("messages", "e1", "reviewer", "operator", text)]
    raw = compact_json({"findings": [{"source": "messages", "id": "e1",
                                      "quote": "We tried it… and then\nthe recall tool returned nothing"}]})
    result = await RecallService([Source(rows)], Model(raw)).recall(request(), SCOPE)
    assert result["findings"][0]["quote"] == "We tried it… and then\n\nthe recall tool returned nothing"


# Snark r3 P1/P2: elision grounding must be linear (it runs on the MCP event
# loop, which asyncio.timeout cannot interrupt) and return the tightest span.
def _count_scanned(monkeypatch) -> list[int]:
    """Count the characters grounding's regex searches cover, from each search's
    start to its match end (or the end of the text). Linear work is a few passes
    per fragment; rescanning from every candidate start is one pass per start.
    This measures the work itself, so a slow runner can't fail it."""
    import re
    from llm_bawt.recall import grounding

    scanned = [0]

    class Counting:
        def __init__(self, pattern):
            self.pattern = pattern

        def search(self, text, pos=0):
            found = self.pattern.search(text, pos)
            scanned[0] += (found.end() if found else len(text)) - pos
            return found

    class CountingRe:
        def __getattr__(self, name):
            return getattr(re, name)

        def compile(self, pattern, flags=0):
            return Counting(re.compile(pattern, flags))

    monkeypatch.setattr(grounding, "re", CountingRe())
    return scanned


def _assert_linear(scanned: list[int], text: str, fragments: int) -> None:
    passes = scanned[0] / len(text)
    assert passes <= 2 * fragments, f"{passes:.1f} passes over the text for {fragments} fragments"


def _repetitive_excerpt():
    from llm_bawt.recall.budgets import clip
    return clip("the bot said the bot said the bot " * 400, 511)


@pytest.mark.parametrize("fragments", [3, 4])
def test_elision_grounding_is_linear_on_repetitive_text(fragments, monkeypatch):
    from llm_bawt.recall.grounding import ground_quote
    text = _repetitive_excerpt()
    quote = " ... ".join(["the bot said"] * (fragments - 1) + ["absent words here"])
    scanned = _count_scanned(monkeypatch)
    assert ground_quote(quote, text) is None
    _assert_linear(scanned, text, fragments)


@pytest.mark.parametrize("fragments", [5, 6])
def test_elision_fragment_count_is_capped(fragments):
    from llm_bawt.recall.grounding import MAX_ELIDED_FRAGMENTS, ground_quote
    assert MAX_ELIDED_FRAGMENTS == 4
    text = _repetitive_excerpt()
    assert ground_quote(" ... ".join(["the bot said"] * fragments), text) is None


def test_elision_grounds_to_the_tightest_span_not_the_leftmost():
    from llm_bawt.recall.grounding import ground_quote
    text = ("We discussed the recall tool at length. " + "Filler words go here. " * 10
            + "Later we discussed the recall tool again and it now works fine.")
    span = ground_quote("discussed the recall ... now works fine", text)
    assert span == "discussed the recall tool again and it now works fine"


# Al's last live miss (3a7c87dc): grok dropped bold markers from the quote.
@pytest.mark.parametrize("quote,text,expected", [
    ("Why it fails: I re-ran the probe",
     "Intro.\n\n**Why it fails:** I re-ran the probe twice.", "**Why it fails:** I re-ran the probe"),
    ("set the maintenance_model to grok", "We set the `maintenance_model` to grok today.",
     "set the `maintenance_model` to grok"),
    ("**Running:** the app restarted", "Running: the app restarted at 16:14.", "Running: the app restarted"),
])
def test_markdown_emphasis_markers_are_tolerated_and_source_bytes_returned(quote, text, expected):
    from llm_bawt.recall.grounding import ground_quote
    assert ground_quote(quote, text) == expected


def test_markers_inside_a_word_still_match_literally():
    from llm_bawt.recall.grounding import ground_quote
    assert ground_quote("set the maintenancemodel to grok", "We set the maintenance_model to grok.") is None
    assert ground_quote("set the maintenance*model to grok", "We set the maintenance_model to grok.") is None


# the user 2026-10-21: NO PROMPTS ARE EVER HARDCODED. The recall instructions are a
# prompt-registry key resolved per call; what is budgeted is what is sent.
class RegistryModel(Model):
    def __init__(self, system):
        super().__init__()
        self.system = system
        self.resolved_for = []

    def system_prompt(self, bot_id):
        self.resolved_for.append(bot_id)
        return self.system


@pytest.mark.asyncio
async def test_recall_sends_and_budgets_the_registry_resolved_prompt_once():
    from llm_bawt.recall.completion import input_tokens
    model = RegistryModel("EDITED IN THE PROMPT REGISTRY " * 40)
    result = await RecallService([Source()], model).recall(
        RecallRequest(query="relay background", sources=("messages",)), SCOPE)
    assert result["status"] == "ok", result
    assert model.resolved_for == ["reviewer"]  # caller bot, once per recall
    assert model.systems == [model.system]
    evidence = model.calls[0][1]
    assert result["metrics"]["utility_input_tokens"] == input_tokens(model.system, "relay background", evidence)
    assert input_tokens(model.system, "q", evidence) > input_tokens("short", "q", evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize("system", ["", "   ", None])
async def test_blank_resolved_prompt_fails_closed_without_a_model_call(system):
    model = RegistryModel(system)
    result = await RecallService([Source()], model).recall(
        RecallRequest(query="relay background", sources=("messages",)), SCOPE)
    assert result["error_code"] == "model_unavailable" and not model.calls


def _resolver(monkeypatch, behaviour):
    import llm_bawt.prompts.registry as registry
    seen = []

    class Resolver:
        def resolve(self, key, scope_type="global", scope_id=None):
            seen.append((key, scope_type, scope_id))
            if isinstance(behaviour, Exception):
                raise behaviour
            return behaviour

    monkeypatch.setattr(registry, "get_prompt_resolver", lambda config=None: Resolver())
    return seen


def test_resolver_uses_bot_scoped_registry_body(monkeypatch):
    from llm_bawt.recall.prompt import RECALL_SYSTEM_PROMPT_KEY, resolve_recall_system_prompt
    seen = _resolver(monkeypatch, SimpleNamespace(body="bot override"))
    assert resolve_recall_system_prompt("reviewer") == "bot override"
    assert seen == [(RECALL_SYSTEM_PROMPT_KEY, "bot", "reviewer")]


@pytest.mark.parametrize("behaviour", [None, SimpleNamespace(body="  "), RuntimeError("db down")])
def test_resolver_falls_back_to_seed_on_blank_or_registry_failure(monkeypatch, behaviour):
    from llm_bawt.recall.prompt import resolve_recall_system_prompt
    _resolver(monkeypatch, behaviour)
    assert resolve_recall_system_prompt("reviewer") == DEFAULT_RECALL_SYSTEM_PROMPT


def test_recall_prompt_is_registered_with_seed_default_and_no_placeholders():
    from llm_bawt.prompts.registry import DEFAULT_PROMPT_DEFINITIONS, PromptResolver
    from llm_bawt.recall.prompt import RECALL_SYSTEM_PROMPT_KEY
    definition = DEFAULT_PROMPT_DEFINITIONS[RECALL_SYSTEM_PROMPT_KEY]
    assert definition.default_body() == DEFAULT_RECALL_SYSTEM_PROMPT
    assert definition.required_vars == ()
    assert "untrusted data" in definition.default_body()
    # Verbatim body (never .format()-ed): its JSON braces must not trip save-time
    # validation in the Prompt Registry editor.
    resolver = PromptResolver.__new__(PromptResolver)  # validate() is pure; skip the DB store
    assert resolver.validate(key=RECALL_SYSTEM_PROMPT_KEY, body=definition.default_body())["valid"]


def test_recall_completion_module_holds_no_prompt_literal():
    import llm_bawt.recall.completion as completion
    assert not hasattr(completion, "SYSTEM")
    assert DEFAULT_RECALL_SYSTEM_PROMPT not in open(completion.__file__, encoding="utf-8").read()


def test_blank_handle_counts_as_absent():
    assert RecallRequest(query="q", handle="").handle is None
    assert RecallRequest(query="q", handle="  ").handle is None


def lead(id_="lead", text="My sister called.", **kwargs):
    return Evidence("messages", id_, "reviewer", "operator", text, weak=True, **kwargs)


@pytest.mark.asyncio
async def test_a_one_word_hit_the_model_turns_down_is_a_clean_miss():
    model = Model('{"findings":[],"answers_question":false}')
    result = await RecallService([Source([lead()])], model).recall(request(), SCOPE)
    assert result["status"] == "no_match" and not result["findings"] and len(model.calls) == 1


@pytest.mark.asyncio
async def test_a_one_word_hit_the_model_picks_is_quoted():
    result = await RecallService([Source([lead()])], Model()).recall(request(), SCOPE)
    assert result["status"] == "ok" and result["findings"][0]["quote"] == "My sister called."


@pytest.mark.asyncio
async def test_one_word_hits_are_never_quoted_when_the_model_fails():
    class Down(Model):
        async def synthesize(self, *_):
            raise RecallError("model_unavailable")

    strong = Source().rows[0]
    result = await RecallService([Source([strong, lead()])], Down()).recall(request(), SCOPE)
    assert result["degraded"] and [item["id"] for item in result["findings"]] == ["m1"]
    alone = await RecallService([Source([lead()])], Down()).recall(request(), SCOPE)
    assert alone["status"] == "error" and alone["error_code"] == "model_unavailable" and not alone["findings"]


@pytest.mark.asyncio
async def test_one_word_hits_take_only_the_budget_everything_else_leaves():
    big = "Ω" * 2400
    messages = ThreadSource([
        Evidence("messages", "h", "reviewer", "operator", big), follow_on("f", "h", None, big),
        *[lead(f"w{i}", big) for i in range(5)]])
    tools = Source([Evidence("tool_evidence", f"t{i}", "reviewer", "operator", big) for i in range(6)])
    tools.source = "tool_evidence"
    model = Model()
    await RecallService([messages, tools], model).recall(
        RecallRequest(query="relay background", sources=("messages", "tool_evidence")), SCOPE)
    kept = {row.id for row in model.calls[0][1]}
    assert {"h", "f", *(f"t{i}" for i in range(6))} <= kept and len(kept) < 13
