"""Approver notices against an isolated PostgreSQL DB (TASK-1661).

Pending ops cards reach every eligible approver bot as one APPROVAL_REQUEST
delivery, are fenced at claim when eligibility goes away, and close with a
steer-only APPROVAL_RESOLVED follow-up (never to the resolver). Builds on the
TASK-1609 ``ops`` fixture: real tag, grant, approval and delivery stores.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.approvals.models import REQ_DENIED
from llm_bawt.bot_identities import SYSTEM_BOT_ID
from llm_bawt.delivery.notice import NOTIFY, OFF, REPORT, RETRY_BASE_S
from llm_bawt.delivery.steer_only import STEER_ONLY_KEY
from llm_bawt.service import approval_fanout as fanout
from llm_bawt.utils import alembic_state
from llm_bawt.utils.bot_partition import sanitize_table_name
from tests.test_ops_approvals_pg import BYSTANDER, HOLDER, REQUESTER, SECRET, USER, _private, ops  # noqa: F401
from tests.test_bot_grants_pg import grant_api  # noqa: F401
from tests.test_bot_tag_api_pg import api  # noqa: F401
from tests.test_bot_tags_pg import rig  # noqa: F401

pytestmark = pytest.mark.integration


@pytest.fixture
def fan(ops, monkeypatch):  # noqa: F811
    from llm_bawt.delivery import store as inter_bot_delivery
    from llm_bawt.utils.config import Config

    # The delivery store on the rig's database, beside the approval rows.
    monkeypatch.setattr(inter_bot_delivery, "get_shared_engine", lambda _config: ops.api.rig.engine)
    # Enqueue stamps the target's latest turn (maintenance barrier); the rig has no turn log.
    from llm_bawt.sessions.turn_log_schema import TurnLog
    TurnLog.__table__.create(ops.api.rig.engine, checkfirst=True)
    revisions = alembic_state._script()
    with ops.api.rig.engine.begin() as conn:
        conn.exec_driver_sql(revisions.get_revision("0024_approvals").module.TABLES[fanout.TABLE])
        for revision in ("0004_gates", "0029_deliveries"):  # every claim asks the system gate
            revisions.get_revision(revision).module.create_tables(conn)
    deliveries = inter_bot_delivery.InterBotDeliveryStore(Config())
    monkeypatch.setattr(fanout.ApprovalFanoutPump, "mode", lambda self: NOTIFY)
    ops.deliveries = deliveries
    ops.pump = fanout.ApprovalFanoutPump(deliveries)
    return ops


def _notices(ctx, *, target=None):
    with ctx.deliveries.engine.connect() as conn:
        rows = conn.execute(sa_text(
            "SELECT * FROM inter_bot_deliveries WHERE sender_bot_id=:sys ORDER BY ordinal"
        ), {"sys": SYSTEM_BOT_ID}).mappings().all()
    return [dict(r) for r in rows if target is None or r["target_bot_id"] == target]


def _pair(ctx, request_id, approver):
    with ctx.deliveries.engine.connect() as conn:
        return conn.execute(sa_text(
            f"SELECT state FROM {fanout.TABLE} WHERE request_id=:r AND approver_bot_id=:b"
        ), {"r": request_id, "b": approver}).scalar()


def _claim(ctx, bot):
    return ctx.deliveries.claim_next(bot, claim_owner="fixture", steer_capable=True)


def _status(ctx, delivery_id):
    with ctx.deliveries.engine.connect() as conn:
        return conn.execute(sa_text(
            "SELECT status, last_error FROM inter_bot_deliveries WHERE id=:id"
        ), {"id": delivery_id}).one()


def test_a_pending_card_reaches_each_eligible_approver_once_masked(fan):
    request_id = fan.card()
    fan.card(bot=HOLDER)                    # the holder's own request: no notice to itself

    first, second = fan.pump.run_pass(), fan.pump.run_pass()

    [notice] = _notices(fan)
    assert [n.id for n in first.notified] == [notice["id"]] and second.notified == []
    assert (notice["target_bot_id"], notice["message_kind"]) == (HOLDER, fanout.REQUEST_KIND)
    assert notice["idempotency_key"] == f"{fanout.REQUEST_KEY_PREFIX}{request_id}:{HOLDER}"
    assert notice["metadata_json"][fanout.REQUEST_ID_KEY] == request_id
    assert notice["payload_json"]["user"] == USER
    assert request_id in notice["message"] and "fixture.restart" in notice["message"]
    assert SECRET not in notice["message"] and "***" in notice["message"]
    assert _pair(fan, request_id, HOLDER) == fanout.REQUESTED


def test_a_card_from_a_private_session_reaches_no_other_bot(fan, monkeypatch):
    """TASK-4030: its words would be saved in the approver's chat."""
    from llm_bawt.service import approver_eligibility

    monkeypatch.setattr(approver_eligibility, "is_private_session", lambda sid: sid == "private-1")
    private, ordinary = fan.card(), fan.card()
    with fan.deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE tool_approval_requests SET caller_context_json=:ctx WHERE id=:id"),
                     {"ctx": '{"session_id": "private-1"}', "id": private})
    fan.pump.run_pass()
    assert [n["metadata_json"][fanout.REQUEST_ID_KEY] for n in _notices(fan)] == [ordinary]


def test_cards_no_bot_may_decide_do_not_crowd_out_a_newer_one(fan, monkeypatch):
    from llm_bawt.service import approver_eligibility

    monkeypatch.setattr(approver_eligibility, "is_private_session", lambda sid: sid == "private-1")
    old, new = fan.card(), fan.card()
    with fan.deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE tool_approval_requests SET caller_context_json=:ctx WHERE id=:id"),
                     {"ctx": '{"session_id": "private-1"}', "id": old})
    pump = fanout.ApprovalFanoutPump(fan.deliveries, batch_size=1)
    [notice] = pump.run_pass().notified
    assert notice.metadata[fanout.REQUEST_ID_KEY] == new


def test_a_pair_that_keeps_failing_backs_off_and_never_starves_a_newer_one(fan, monkeypatch):
    old, new = fan.card(), fan.card()
    now, real = [1000.0], fanout.notice_text

    def notice_text(key, bot_id, variables):
        if variables["request_id"] == old:
            raise RuntimeError("prompt registry down")
        return real(key, bot_id, variables)

    monkeypatch.setattr(fanout, "notice_text", notice_text)
    pump = fanout.ApprovalFanoutPump(fan.deliveries, batch_size=1, clock=lambda: now[0])

    failed = pump.run_pass()  # the oldest pair is first in line, and fails whole
    assert (failed.notified, failed.errors) == ([], 1) and _notices(fan) == []
    [notice] = pump.run_pass().notified
    assert notice.metadata[fanout.REQUEST_ID_KEY] == new

    monkeypatch.setattr(fanout, "notice_text", real)
    now[0] += RETRY_BASE_S - 1
    assert pump.run_pass().notified == []  # still backing off: not read
    now[0] += 2
    [notice] = pump.run_pass().notified
    assert notice.metadata[fanout.REQUEST_ID_KEY] == old


def test_bots_without_the_grant_and_private_requesters_get_nothing(fan):
    fan.card(bot=BYSTANDER)
    _private(fan, BYSTANDER)
    fan.card(user="fixture-other-user")     # another user's card: still the holder's to decide
    assert fan.pump.run_pass().errors == 0
    targets = {(n["target_bot_id"], n["payload_json"]["user"]) for n in _notices(fan)}
    assert targets == {(HOLDER, "fixture-other-user")}
    assert all(n["target_bot_id"] != BYSTANDER for n in _notices(fan))


def test_a_revoke_after_enqueue_is_fenced_at_claim(fan):
    request_id = fan.card()
    fan.pump.run_pass()
    [notice] = _notices(fan)
    assert fan.api.as_person(HOLDER, granted=False).status_code == 200

    assert _claim(fan, HOLDER) is None

    assert tuple(_status(fan, notice["id"])) == ("CANCELLED", fanout.INELIGIBLE)
    fan.pump.run_pass()
    assert _pair(fan, request_id, HOLDER) == fanout.REVOKED


def test_a_requester_made_private_after_enqueue_is_fenced_at_claim(fan):
    fan.card(bot=BYSTANDER)
    fan.pump.run_pass()
    [notice] = _notices(fan)
    _private(fan, BYSTANDER)

    assert _claim(fan, HOLDER) is None
    assert tuple(_status(fan, notice["id"])) == ("CANCELLED", fanout.INELIGIBLE)


def test_a_card_decided_before_its_notice_ran_withdraws_it(fan):
    request_id = fan.card()
    fan.pump.run_pass()
    [notice] = _notices(fan)
    fan.store.requests.resolve_request(request_id, status=REQ_DENIED, resolved_by="fixture-person",
                              message="person reason", continuation_owner="server")

    fan.pump.run_pass()

    assert tuple(_status(fan, notice["id"])) == ("CANCELLED", fanout.WITHDRAWN)
    assert _pair(fan, request_id, HOLDER) == fanout.CANCELLED
    assert len(_notices(fan)) == 1          # no follow-up for a notice never seen


def test_a_seen_notice_gets_one_steer_only_follow_up_without_the_reason(fan):
    request_id = fan.card()
    fan.pump.run_pass()
    [notice] = _notices(fan)
    _deliver(fan, notice["id"])
    fan.store.requests.resolve_request(request_id, status=REQ_DENIED, resolved_by="fixture-person",
                              message="person reason", continuation_owner="server")

    fan.pump.run_pass()
    fan.pump.run_pass()

    [_, follow_up] = _notices(fan)
    assert follow_up["message_kind"] == fanout.RESOLVED_KIND
    assert follow_up["payload_json"][STEER_ONLY_KEY] is True
    assert follow_up["idempotency_key"] == f"{fanout.RESOLVED_KEY_PREFIX}{request_id}:{HOLDER}"
    assert "person reason" not in follow_up["message"] and REQ_DENIED in follow_up["message"]
    assert _pair(fan, request_id, HOLDER) == fanout.FOLLOWED_UP


def test_the_resolver_gets_no_follow_up(fan):
    request_id = fan.card()
    fan.pump.run_pass()
    [notice] = _notices(fan)
    _deliver(fan, notice["id"])
    assert fan.resolve(HOLDER, request_id, reason="holder reason").status_code == 200

    fan.pump.run_pass()

    assert len(_notices(fan)) == 1
    assert _pair(fan, request_id, HOLDER) == fanout.SELF


def _deliver(ctx, delivery_id):
    """Mark a notice delivered, as a dispatcher run would."""
    with ctx.deliveries.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE inter_bot_deliveries SET status='DELIVERED', delivered_at=now() WHERE id=:id"
        ), {"id": delivery_id})


def test_history_marks_notice_rows_and_stubs_them_once_ineligible(fan, monkeypatch):
    from types import SimpleNamespace

    from llm_bawt.media import assets
    from llm_bawt.service.routes.history_approval_notice import hydrate_approver_notices_for_page

    request_id = fan.card()
    fan.pump.run_pass()
    [notice] = _notices(fan)
    message_id = str(notice["user_message_id"])
    with fan.deliveries.engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE IF NOT EXISTS sessions (id text, bot_id text, user_id text)")
        conn.exec_driver_sql("CREATE TABLE IF NOT EXISTS messages (id text, bot_id text, session_id text, role text)")
        conn.execute(sa_text("INSERT INTO sessions VALUES ('s1', :b, :u)"), {"b": HOLDER, "u": USER})
        conn.execute(sa_text("INSERT INTO messages VALUES (:m, :b, 's1', 'user'), ('m-plain', :b, 's1', 'user')"),
                     {"m": message_id, "b": sanitize_table_name(HOLDER)})
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _config: fan.deliveries.engine)
    service = SimpleNamespace(config=None)
    page = [{"id": message_id, "role": "user"}, {"id": "m-plain", "role": "user"}]

    cards = hydrate_approver_notices_for_page(service, HOLDER, page, USER)
    assert set(cards) == {message_id}
    card = cards[message_id]
    assert (card["request_id"], card["kind"], card["available"]) == (request_id, fanout.REQUEST_KIND, True)
    assert card["detail"]["request_id"] == request_id and card["detail"]["reason"] is None
    assert SECRET not in str(card)
    assert hydrate_approver_notices_for_page(service, HOLDER, page, "fixture-other-user") == {}

    assert fan.api.as_person(HOLDER, granted=False).status_code == 200
    assert hydrate_approver_notices_for_page(service, HOLDER, page, USER)[message_id] == {
        "request_id": request_id, "kind": fanout.REQUEST_KIND, "available": False, "detail": None}


def test_a_notice_fenced_at_claim_after_the_decision_gets_no_follow_up(fan):
    request_id = fan.card()
    fan.pump.run_pass()
    [notice] = _notices(fan)
    fan.store.requests.resolve_request(request_id, status=REQ_DENIED, resolved_by="fixture-person",
                              message="person reason", continuation_owner="server")

    assert _claim(fan, HOLDER) is None      # fenced before the pump saw the decision
    assert tuple(_status(fan, notice["id"])) == ("CANCELLED", fanout.WITHDRAWN)
    fan.pump.run_pass()

    assert len(_notices(fan)) == 1
    assert _pair(fan, request_id, HOLDER) == fanout.CANCELLED


def test_history_never_carries_the_resolver_reason(fan, monkeypatch):
    from types import SimpleNamespace

    from llm_bawt.media import assets
    from llm_bawt.service.routes.history_approval_notice import hydrate_approver_notices_for_page

    request_id = fan.card()
    fan.pump.run_pass()
    [notice] = _notices(fan)
    _deliver(fan, notice["id"])
    assert fan.resolve(HOLDER, request_id, reason="holder reason").status_code == 200
    message_id = str(notice["user_message_id"])
    with fan.deliveries.engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE IF NOT EXISTS sessions (id text, bot_id text, user_id text)")
        conn.exec_driver_sql("CREATE TABLE IF NOT EXISTS messages (id text, bot_id text, session_id text, role text)")
        conn.execute(sa_text("INSERT INTO sessions VALUES ('s1', :b, :u)"), {"b": HOLDER, "u": USER})
        conn.execute(sa_text("INSERT INTO messages VALUES (:m, :b, 's1', 'user')"), {"m": message_id, "b": sanitize_table_name(HOLDER)})
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _config: fan.deliveries.engine)

    [card] = hydrate_approver_notices_for_page(
        SimpleNamespace(config=None), HOLDER, [{"id": message_id, "role": "user"}], USER).values()
    assert card["detail"]["status"] != "pending" and card["detail"]["reason"] is None
    assert "holder reason" not in str(card)


def _requeued(ctx, bot):
    """TASK-2142: an app restart requeued the notice before its run started."""
    from llm_bawt.sessions.tool_call_store import ToolCallRecord
    ToolCallRecord.__table__.create(ctx.deliveries.engine, checkfirst=True)  # the settle checks tool rows
    claimed = _claim(ctx, bot)
    assert claimed is not None
    with ctx.deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET lease_expires_at=now() - interval '1 second'"
                             " WHERE id=:id"), {"id": claimed.id})
    ctx.deliveries.recover_expired()
    return claimed


def _turn(ctx, turn_id):
    with ctx.deliveries.engine.connect() as conn:
        return conn.execute(sa_text("SELECT status, ended_at FROM turn_logs WHERE id=:id"),
                            {"id": turn_id}).one()


@pytest.mark.parametrize("withdrawn_by", ["claim_fence", "pump"])
def test_a_requeued_notice_withdrawn_ends_its_unstarted_turn(fan, withdrawn_by, monkeypatch):
    from llm_bawt.service import turn_terminal_effects
    # The rig has no sessions/messages tables; context-stat side effects are not under test.
    monkeypatch.setattr(turn_terminal_effects, "record_terminal_effects", lambda session, row: None)
    request_id = fan.card()
    fan.pump.run_pass()
    claimed = _requeued(fan, HOLDER)
    assert _turn(fan, claimed.turn_id).status == "reserved"
    fan.store.requests.resolve_request(request_id, status=REQ_DENIED, resolved_by="fixture-person",
                              message="person reason", continuation_owner="server")

    if withdrawn_by == "claim_fence":
        assert _claim(fan, HOLDER) is None
    else:
        fan.pump.run_pass()

    assert tuple(_status(fan, claimed.id)) == ("CANCELLED", fanout.WITHDRAWN)
    status, ended_at = _turn(fan, claimed.turn_id)
    assert status == "aborted" and ended_at is not None


def _row(ctx, request_id):
    with ctx.deliveries.engine.connect() as conn:
        return fanout._request(conn, request_id)


def test_delegated_only_when_another_bot_will_be_asked_to_decide(fan, monkeypatch):
    """TASK-2920: the person's bell stays quiet only for a card a bot approver gets."""
    store = fan.deliveries
    assert fanout.delegated_to_approver(store, _row(fan, fan.card())) is True
    # The only holder asked for it itself: nobody else will decide it.
    assert fanout.delegated_to_approver(store, _row(fan, fan.card(bot=HOLDER))) is False
    # A private requester's card never reaches an approver bot.
    private_card = _row(fan, fan.card(bot=BYSTANDER))
    _private(fan, BYSTANDER)
    assert fanout.delegated_to_approver(store, private_card) is False
    # Notices off or report-only: the person is the approver again.
    card = _row(fan, fan.card())
    for mode in (OFF, REPORT):
        monkeypatch.setattr(fanout.ApprovalFanoutPump, "mode", lambda self, m=mode: m)
        assert fanout.delegated_to_approver(store, card) is False
    monkeypatch.setattr(fanout.ApprovalFanoutPump, "mode", lambda self: NOTIFY)
    # With the grant revoked, no bot holds approve_ops.
    assert fan.api.as_person(HOLDER, granted=False).status_code == 200
    assert fanout.delegated_to_approver(store, card) is False
