"""TASK-2700: the chain check against a real database.

A turn end stages a check; a chainless card wakes its owner, then escalates
once by capability; a next event restores it; a release event wakes the
cards WAITING on releases. Deliveries are the real outbox rows.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def chain(private_app_pg):
    from llm_bawt.inter_bot_delivery import InterBotDeliveryStore
    from llm_bawt.ops.store import OpsStore
    from llm_bawt.service.scheduler import create_scheduler_tables
    from llm_bawt.task_chain.checker import ChainChecker
    from llm_bawt.task_chain.schema import ensure_schema

    deliveries = InterBotDeliveryStore(private_app_pg)
    engine = deliveries.engine
    OpsStore(private_app_pg)
    create_scheduler_tables(engine)
    ensure_schema(engine)
    from llm_bawt.approval_models import ToolApprovalRequest

    ToolApprovalRequest.__table__.create(engine, checkfirst=True)
    tag = uuid.uuid4().hex[:10]
    owner, lead, other_lead = f"owner-{tag}", f"aa-lead-{tag}", f"ab-lead-{tag}"
    role = f"lead_{tag}"
    from llm_bawt.bot_tags.catalog import ensure_schema as ensure_tag_schema

    with engine.begin() as conn:
        ensure_tag_schema(conn)
        conn.execute(text("INSERT INTO bot_tag_catalog (slug, name, kind, capabilities)"
                          " VALUES (:s, :s, 'role', '[\"coordinate\"]'::jsonb)"), {"s": role})
        for bot in (owner, lead, other_lead):
            conn.execute(text("INSERT INTO bot_profile_tags (bot_slug, tag_slug) VALUES (:b, :t)"),
                         {"b": bot, "t": role})
    board: list[dict] = []
    activity: list[tuple[str, str, dict]] = []
    protected: set[str] = set()
    blocked: list[tuple[str, str]] = []
    checker = ChainChecker(engine, deliveries, board=lambda: [dict(c) for c in board],
                           activity=lambda ref, kind, meta: activity.append((ref, kind, meta)),
                           block=lambda ref, reason: blocked.append((ref, reason)),
                           protected=lambda bot: bot in protected)
    short = f"TASK-{900000 + int(tag[:4], 16)}"

    def card(**over):
        row = {"id": f"cuid-{tag}", "shortId": short, "title": "Sample card", "status": "IN_PROGRESS",
               "agentBotId": owner, "archivedAt": None, "waitingOn": None, "waitingReason": None}
        row.update(over)
        board[:] = [row]
        return row

    def sql(statement, **params):
        with engine.begin() as conn:
            return conn.execute(text(statement), params)

    def turn_end(bot=owner, *, task_ref=None):
        """End a turn the way record_terminal_effects does: stage in its transaction."""
        from llm_bawt.task_chain.schema import stage_turn_end

        row = SimpleNamespace(id=f"turn-{uuid.uuid4().hex}", bot_id=bot,
                              ended_at=datetime.now(timezone.utc), task_ref=task_ref)
        with Session(engine) as session:
            stage_turn_end(session, row)
            stage_turn_end(session, row)  # every terminal update calls it; one check per turn
            session.commit()
        return row.id

    def notices(bot=None):
        return sql("SELECT id, target_bot_id, message_kind, status, task_id, message FROM inter_bot_deliveries"
                   " WHERE message_kind LIKE 'TASK_CHAIN_%' AND (CAST(:b AS text) IS NULL OR target_bot_id = :b)"
                   " AND task_id = ANY(:refs) ORDER BY created_at",
                   b=bot, refs=[short, f"cuid-{tag}"]).mappings().all()

    def handled(*bots):
        """The notified bots' turns ran: their notices are settled."""
        sql("UPDATE inter_bot_deliveries SET status = 'DELIVERED' WHERE target_bot_id = ANY(:b)"
            " AND message_kind LIKE 'TASK_CHAIN_%'", b=list(bots))

    ctx = SimpleNamespace(engine=engine, checker=checker, board=board, owner=owner, lead=lead, other_lead=other_lead,
                          short=short, card=card, sql=sql, turn_end=turn_end, notices=notices,
                          handled=handled, activity=activity, protected=protected, blocked=blocked)
    yield ctx
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM task_chain_breaks WHERE bot_id = :o"), {"o": owner})
        conn.execute(text("DELETE FROM bot_profile_tags WHERE tag_slug = :t"), {"t": role})
        conn.execute(text("DELETE FROM bot_tag_catalog WHERE slug = :t"), {"t": role})


def _facts(notice):
    return json.loads(notice["message"].rsplit("\n", 1)[1])  # the prompt, then one line of facts


def test_staging_is_one_check_per_ended_turn(chain):
    turn_id = chain.turn_end(task_ref="task-7")
    rows = chain.sql("SELECT bot_id, task_ref FROM task_chain_checks WHERE turn_id = :t", t=turn_id).all()
    assert [tuple(r) for r in rows] == [(chain.owner, "task-7")]


def test_a_chainless_card_wakes_its_owner_then_escalates_once_by_capability(chain):
    chain.card()
    chain.turn_end()
    result = chain.checker.run_pass()
    assert result["judged"] == {chain.short: "broken"}
    [owner_notice] = chain.notices(chain.owner)
    assert owner_notice["message_kind"] == "TASK_CHAIN_BREAK"
    assert _facts(owner_notice)["task"] == chain.short
    assert [k for _, k, _ in chain.activity] == ["task_chain.break"]

    # The notice itself is pending work on the card, not a next event: wait for its turn.
    assert chain.checker.run_pass()["judged"] == {chain.short: "deferred"}

    chain.handled(chain.owner)
    chain.turn_end()  # the owner's notice turn ends and still leaves nothing
    assert chain.checker.run_pass()["judged"] == {chain.short: "escalated"}
    [escalation] = chain.notices(chain.lead)
    assert escalation["message_kind"] == "TASK_CHAIN_ESCALATION"
    assert _facts(escalation)["owner"] == chain.owner
    assert len(chain.notices(chain.owner)) == 1  # never a second owner notice
    assert chain.notices(chain.other_lead) == []

    chain.handled(chain.lead)
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "escalated-earlier"}
    assert len(chain.notices()) == 2  # escalation is once per break

    # A next event appears: the break resolves with a note on the card.
    chain.card(status="WAITING", waitingOn="RELEASE")
    assert chain.checker.run_pass()["judged"] == {chain.short: "restored"}
    assert chain.activity[-1][1] == "task_chain.restored"
    assert chain.sql("SELECT state FROM task_chain_breaks WHERE bot_id = :o", o=chain.owner).scalar() == "resolved"


def test_escalation_skips_a_busy_coordinator(chain):
    chain.card()
    chain.turn_end()
    chain.checker.run_pass()
    chain.handled(chain.owner)
    chain.sql("INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now(), '/test', true, :b, 'operator', 'streaming', '', '')",
              id=f"turn-busy-{uuid.uuid4().hex}", b=chain.lead)
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "escalated"}
    assert len(chain.notices(chain.other_lead)) == 1
    assert chain.notices(chain.lead) == []


def _ended_turn(chain, response_text, status="error"):
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now(), now(), '/test', true, :b, 'operator', :s, '', :r)",
              id=f"turn-ended-{uuid.uuid4().hex}", b=chain.owner, s=status, r=response_text)
    chain.turn_end()


def test_a_card_whose_owner_has_no_working_model_is_blocked_for_the_user(chain):
    from llm_bawt.service.model_failure import OFFLINE, UNAVAILABLE, ModelFailure

    chain.card()
    # A provider fault clears by itself: the owner is woken as usual.
    _ended_turn(chain, ModelFailure(UNAVAILABLE, "Try again shortly.").line)
    assert chain.checker.run_pass()["judged"] == {chain.short: "broken"}
    assert chain.blocked == []
    chain.handled(chain.owner)

    _ended_turn(chain, "Partial.\n\n" + ModelFailure(OFFLINE, "Start Ollama, then send your message again.").line)
    assert chain.checker.run_pass()["judged"] == {chain.short: "blocked"}
    assert chain.blocked == [
        (chain.short, "Start Ollama, then change this task's status to In Progress so its bot starts again.")]
    assert len(chain.notices()) == 1  # no second notice, no escalation
    assert chain.sql("SELECT state FROM task_chain_breaks WHERE bot_id = :o", o=chain.owner).scalar() == "resolved"

    # The model answers again: the old failure no longer counts.
    _ended_turn(chain, "Done.", status="completed")
    assert chain.checker.run_pass()["judged"] == {chain.short: "broken"}
    assert len(chain.blocked) == 1


def test_a_busy_owner_or_a_next_event_is_never_woken(chain):
    chain.card()
    turn = f"turn-open-{uuid.uuid4().hex}"
    chain.sql("INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now(), '/test', true, :b, 'operator', 'streaming', '', '')",
              id=turn, b=chain.owner)
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "deferred"}
    chain.sql("UPDATE turn_logs SET ended_at = now(), status = 'completed' WHERE id = :id", id=turn)

    chain.sql("INSERT INTO task_chain_holds (id, task_ref, bot_id, source, ref, expires_at)"
              " VALUES (:id, :r, :b, 'heavy-queue', :id, now() + interval '1 hour')",
              id=uuid.uuid4().hex, r=chain.short, b=chain.owner)
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "chained"}
    assert chain.notices() == []


def test_an_expired_hold_rechecks_its_card(chain):
    chain.card()
    hold = uuid.uuid4().hex
    chain.sql("INSERT INTO task_chain_holds (id, task_ref, bot_id, source, ref, expires_at)"
              " VALUES (:id, :r, :b, 'ci', :id, now() - interval '1 second')",
              id=hold, r=chain.short, b=chain.owner)
    assert chain.checker.run_pass()["judged"] == {chain.short: "broken"}
    assert chain.sql("SELECT expiry_checked_at IS NOT NULL FROM task_chain_holds WHERE id = :id", id=hold).scalar()
    assert chain.checker.run_pass()["judged"] == {chain.short: "deferred"}  # rechecked once, notice pending


def test_another_bots_turn_on_the_card_by_its_id_judges_the_card(chain):
    """Association stores the card's cuid on the turn; board rows carry it as ``id``."""
    card = chain.card()
    chain.turn_end(chain.lead, task_ref=card["id"])  # a coordinator worked it; the owner is idle
    assert chain.checker.run_pass()["judged"] == {chain.short: "broken"}
    assert len(chain.notices(chain.owner)) == 1


def test_one_failing_card_does_not_stall_the_others(chain):
    healthy = chain.card()
    failing = dict(healthy, id=f"{healthy['id']}-x", shortId=f"{chain.short}0", agentBotId=chain.other_lead)
    chain.board.append(failing)

    def protected(bot):
        if bot == chain.other_lead:
            raise RuntimeError("owner unreachable")
        return False

    chain.checker.protected = protected
    chain.turn_end()
    chain.turn_end(chain.other_lead)
    judged = chain.checker.run_pass()["judged"]
    assert judged == {chain.short: "broken", failing["shortId"]: "error"}
    assert chain.sql("SELECT count(*) FROM task_chain_checks WHERE bot_id = ANY(:b) AND processed_at IS NULL",
                     b=[chain.owner, chain.other_lead]).scalar() == 0


def test_a_protected_owner_is_left_alone(chain):
    chain.card()
    chain.protected.add(chain.owner)
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "protected"}
    assert chain.notices() == []


def test_a_pending_approval_chains_the_card_and_its_dropped_result_wakes_the_idle_requester(chain):
    """An approval that resolves after its requester's turn ended, whose result
    steer is then dropped (``not_needed:no_active_run``), must not strand the card."""
    from llm_bawt.approval_models import ToolApprovalRequest
    from llm_bawt.bot_identities import SYSTEM_BOT_ID
    from llm_bawt.message_authorship import AuthorReference
    from llm_bawt.task_chain.schema import EPOCH_EVENT

    chain.sql("UPDATE task_chain_events SET created_at = now() - interval '1 hour' WHERE id = :e", e=EPOCH_EVENT)
    chain.card()
    turn = f"turn-appr-{uuid.uuid4().hex}"
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status,"
              " user_prompt, response_text, task_ref) VALUES (:id, now() - interval '5 minutes', now(),"
              " '/test', true, :b, 'operator', 'completed', '', '', :r)", id=turn, b=chain.owner, r=chain.short)
    approval = f"mcp-appr-{uuid.uuid4().hex}"
    with Session(chain.engine) as session:
        session.add(ToolApprovalRequest(id=approval, bot_id=chain.owner, user_id="operator", turn_id=turn,
                                        tool_name="ops_run", tool_arguments_json="{}", subject="restart",
                                        grant_key="ops_run"))
        session.commit()

    # The requester's turn ends while the approval is pending: that is its next event.
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "chained"}

    # The approver answers after the turn ended; the result steer finds no run and is dropped.
    chain.sql("UPDATE tool_approval_requests SET status = 'denied', resolved_at = now() - interval '2 minutes'"
              " WHERE id = :id", id=approval)
    steer, _ = chain.checker.deliveries.enqueue(
        sender_bot_id=SYSTEM_BOT_ID, target_bot_id=chain.owner, message="approval result",
        author=AuthorReference.bot(SYSTEM_BOT_ID), message_kind="APPROVAL_RESULT_STEER",
        payload={"bot_id": chain.owner, "messages": [{"role": "user", "content": "approval result"}]})
    chain.sql("UPDATE inter_bot_deliveries SET status = 'CANCELLED', last_error = 'not_needed:no_active_run',"
              " updated_at = now() WHERE id = :id", id=steer.id)

    # No turn ends, yet the next pass re-checks the requester and wakes it.
    assert chain.checker.run_pass()["judged"] == {chain.short: "broken"}
    [wake] = chain.notices(chain.owner)
    assert wake["message_kind"] == "TASK_CHAIN_BREAK"
    staged = {r[0].split(":", 1)[0] for r in chain.sql(
        "SELECT turn_id FROM task_chain_checks WHERE turn_id IN (:a, :d)",
        a=f"approval:{approval}", d=f"dropped:{steer.id}").all()}
    assert staged == {"approval", "dropped"}


def test_a_release_event_wakes_each_card_waiting_on_releases_once(chain):
    chain.card(status="WAITING", waitingOn="RELEASE", waitingReason="ships with the next release")
    event = f"api:test-{uuid.uuid4().hex}"
    chain.sql("INSERT INTO task_chain_events (id, kind, note) VALUES (:id, 'release', 'prod release')", id=event)
    result = chain.checker.run_pass()
    assert {"event": event, "woken": [chain.short]} in result["events"]
    [wake] = chain.notices(chain.owner)
    assert wake["message_kind"] == "TASK_CHAIN_EVENT"
    assert _facts(wake)["event"]["id"] == event
    assert chain.activity[-1][1] == "task_chain.event_wake"
    chain.checker.run_pass()
    assert len(chain.notices(chain.owner)) == 1

    restart = f"api:test-{uuid.uuid4().hex}"
    chain.sql("INSERT INTO task_chain_events (id, kind) VALUES (:id, 'restart')", id=restart)
    result = chain.checker.run_pass()
    assert {"event": restart, "woken": []} in result["events"]


def test_a_pending_catalog_edit_chains_its_card_until_decided(chain):
    """TASK-2719: an ops catalog batch waiting on a person is the proposing card's next event."""
    from llm_bawt.ops import catalog_proposals

    catalog_proposals.ensure_schema(chain.engine)
    chain.card()
    turn = f"turn-cat-{uuid.uuid4().hex}"
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status,"
              " user_prompt, response_text, task_ref) VALUES (:id, now() - interval '5 minutes', now(),"
              " '/test', true, :b, 'operator', 'completed', '', '', :r)", id=turn, b=chain.owner, r=chain.short)
    batch = uuid.uuid4().hex
    chain.sql("INSERT INTO ops_catalog_proposals (id, batch_id, position, operation_slug, base_version,"
              " before_json, after_json, reason, status, proposed_by, created_at, proposer_turn_id)"
              " VALUES (:id, :batch, 0, 'test.op', 1, '{}', '{}', 'r', 'pending', :b, now(), :t)",
              id=uuid.uuid4().hex, batch=batch, b=chain.owner, t=turn)
    try:
        chain.turn_end()
        assert chain.checker.run_pass()["judged"] == {chain.short: "chained"}
        chain.sql("UPDATE ops_catalog_proposals SET status = 'approved', decided_at = now()"
                  " WHERE batch_id = :batch", batch=batch)
        chain.turn_end()
        assert chain.checker.run_pass()["judged"] == {chain.short: "broken"}
    finally:
        chain.sql("DELETE FROM ops_catalog_proposals WHERE batch_id = :batch", batch=batch)


def test_open_breaks_alone_read_the_board_only_on_the_timer(chain):
    chain.card()
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "broken"}
    reads, board = [], chain.checker.board
    chain.checker.board = lambda: reads.append(1) or board()
    assert chain.checker.run_pass(recheck_breaks=False) == {"checks": 0} and not reads
    chain.checker.run_pass()
    assert reads
