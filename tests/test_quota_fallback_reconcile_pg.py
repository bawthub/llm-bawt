"""TASK-2836 finding 4: the leader sweep redoes a lost follow-up enqueue and digest."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.bot_identities import SYSTEM_BOT_ID
from llm_bawt.inter_bot_delivery import InterBotDeliveryStore
from llm_bawt.service import quota_fallback as qf
from llm_bawt.service.quota_fallback_reconcile import QuotaFallbackReconcile
from tests.test_turn_gates_pg import gated  # noqa: F401 -- shared fixture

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
        _turn_log_store=gated.store, _inter_bot_dispatcher=_Dispatcher(deliveries),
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
