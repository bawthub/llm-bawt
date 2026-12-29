"""TASK-2836 finding 4: the leader sweep redoes a lost follow-up enqueue and digest."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.bot_identities import SYSTEM_BOT_ID
from llm_bawt.delivery.store import InterBotDeliveryStore
from llm_bawt.service import quota_fallback as qf
from llm_bawt.service.quota_fallback_reconcile import QuotaFallbackReconcile
from tests.support.gates import gated  # noqa: F401 -- shared fixture
from tests.support.terminal_turns import end_turn, insert_turn, read

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]
_EXIT = {"backend": "codex", "request_id": "r1", "source": "a", "exited": True}


class _Dispatcher:
    def __init__(self, store):
        self.store = store

    def wake(self, *_):
        pass

    def announce_admitted(self, _record):
        pass


class _Catalog:
    def resolve_endpoint(self, endpoint_id, harness):
        return SimpleNamespace(ref=f"ep-{endpoint_id}@{harness}")


def _turn(store, bot, *, status="error", code="usage_exhausted", exit_record=_EXIT,
          backend="codex"):
    turn_id = f"turn-{uuid.uuid4().hex}"
    request = json.dumps({"execution_exit": exit_record}) if exit_record else None
    with store.engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id,
                status, user_prompt, response_text, error_code, agent_backend,
                agent_request_id, request_json, history_session_id, tool_calls_json)
            VALUES (:id, now(), now(), '/test', true, :bot, 'u1', :status, 'do the thing',
                'fixed it', :code, :backend, 'r1', :req, 'th1', '[]')
        """), {"id": turn_id, "bot": bot, "status": status, "code": code,
               "backend": backend, "req": request})
    return turn_id


@pytest.fixture
def recon(gated, monkeypatch):  # noqa: F811
    gated.senders.append(SYSTEM_BOT_ID)
    deliveries = InterBotDeliveryStore(gated.store.config)
    gated.bot_id = gated.bot(backend="codex")
    monkeypatch.setattr("llm_bawt.bots.get_bot",
                        lambda slug: SimpleNamespace(secondary_endpoint_id=7))
    gated.service = SimpleNamespace(
        _turn_log_store=gated.store, dispatcher=_Dispatcher(deliveries),
        config=SimpleNamespace(ensure_model_catalog=_Catalog))
    return gated


def _followups(store, turn_id):
    with store.engine.connect() as conn:
        return conn.execute(text("SELECT id, metadata_json FROM inter_bot_deliveries"
                                 " WHERE idempotency_key=:k"),
                            {"k": qf.fallback_key(turn_id)}).all()


def test_lost_enqueue_is_admitted_once_and_late_proof_waits(recon):
    store = recon.store
    lost = _turn(store, recon.bot_id)
    late = _turn(store, recon.bot_id, exit_record=None)
    other = _turn(store, recon.bot_id, code="rate_limited")
    pump = QuotaFallbackReconcile(recon.service)
    pump.run_pass()
    pump.run_pass()
    [(delivery_id, meta)] = _followups(store, lost)
    assert meta[qf.METADATA_KEY] == lost and meta["secondary_endpoint_ref"] == "ep-7@claude-code"
    assert _followups(store, late) == [] and _followups(store, other) == []
    # Exit proof lands after the terminal: the next pass admits it.
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET request_json=:r WHERE id=:id"),
                     {"r": json.dumps({"execution_exit": _EXIT}), "id": late})
    pump.run_pass()
    assert len(_followups(store, late)) == 1

    # The follow-up finished but the digest write was lost.
    followup = _turn(store, recon.bot_id, status="ok", code=None, backend="claude-code")
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE inter_bot_deliveries SET turn_id=:t WHERE id=:id"),
                     {"t": followup, "id": delivery_id})
    pump.run_pass()
    with store.engine.connect() as conn:
        digest = conn.execute(text("SELECT fallback_digest_json FROM turn_logs WHERE id=:id"),
                              {"id": lost}).scalar_one()
    assert json.loads(digest)["reply"] == "fixed it"


def test_a_follow_up_points_at_the_turn_that_ran_out(recon):
    from llm_bawt.service.task_retro_accounting import earlier_usage_facts, usage_facts

    store = recon.store
    failed = _turn(store, recon.bot_id)
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET model='gpt@openai-oauth' WHERE id=:id"), {"id": failed})
    QuotaFallbackReconcile(recon.service).run_pass()
    [(delivery_id, _meta)] = _followups(store, failed)
    turn = insert_turn(store.engine, bot_id=recon.bot_id, user_id="u1", model="claude@anthropic-oauth")
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE inter_bot_deliveries SET turn_id=:t WHERE id=:id"),
                     {"t": turn, "id": delivery_id})

    end_turn(store, turn, token_usage={"total_cost_usd": 1, "turn_request_totals": {"requests": 3}})

    row = read(store.engine, turn)
    switch = json.loads(row.token_usage_json)["route_switch"]
    assert row.model == "claude@anthropic-oauth" and switch["at_ms"] > 0
    assert switch["from"] == {"turn_id": failed, "ref": "gpt@openai-oauth", "access_path": {"key": "openai-oauth"}}
    # The failed turn keeps its own usage; it is not counted here again.
    assert earlier_usage_facts(row.token_usage_json) is None
    assert usage_facts(row.token_usage_json)["model_requests"] == 3


def _tool(store, turn_id, name, *, ended):
    with store.engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO tool_call_records (created_at, turn_id, bot_id, user_id, tool_name,
                arguments_json, result_text, iteration, started_at, ended_at, exec_tracked)
            VALUES (now(), :t, 'b', 'u1', :n, '{}', :r, 1, 1.0, :e, false)
        """), {"t": turn_id, "n": name, "r": "ok" if ended else None,
               "e": 2.0 if ended else None})


def test_sweep_reads_tool_call_records_and_refuses_unknown_effects(recon):
    """Review cmxaw5f9o: the row path must fence an unfinished tool call."""
    store = recon.store
    unknown = _turn(store, recon.bot_id)
    _tool(store, unknown, "Bash", ended=True)
    _tool(store, unknown, "Edit", ended=False)
    known = _turn(store, recon.bot_id)
    _tool(store, known, "Bash", ended=True)
    QuotaFallbackReconcile(recon.service).run_pass()
    assert _followups(store, unknown) == []
    [(_id, _meta)] = _followups(store, known)
    with store.engine.connect() as conn:
        message = conn.execute(text("SELECT message FROM inter_bot_deliveries"
                                    " WHERE idempotency_key=:k"),
                               {"k": qf.fallback_key(known)}).scalar_one()
    assert "Bash({}): completed" in message
