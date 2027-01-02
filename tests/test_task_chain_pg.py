"""TASK-2700: the chain check against a real database.

A turn end stages a check; a chainless card wakes its owner, then escalates
once by capability; a next event restores it; a release event wakes the
cards WAITING on releases. Deliveries are the real outbox rows.
"""
from __future__ import annotations

import itertools
import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg", "one_connection_at_a_time")]
CARD_NUMBERS = itertools.count(900001)


@pytest.fixture
def chain(private_app_pg):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.ops.store import OpsStore
    from tests.scheduler_tables import create_scheduler_tables
    from llm_bawt.task_chain.checker import ChainChecker

    deliveries = InterBotDeliveryStore(private_app_pg)
    engine = deliveries.engine
    OpsStore(private_app_pg)
    create_scheduler_tables(engine)
    from llm_bawt.approvals.models import ToolApprovalRequest

    ToolApprovalRequest.__table__.create(engine, checkfirst=True)
    tag = uuid.uuid4().hex[:10]
    owner, lead, other_lead = f"owner-{tag}", f"aa-lead-{tag}", f"ab-lead-{tag}"
    role = f"lead_{tag}"
    from tests.bot_tag_fixtures import create_tag_tables

    with engine.begin() as conn:
        create_tag_tables(conn)
        conn.execute(text("INSERT INTO bot_tag_catalog (slug, name, kind, capabilities)"
                          " VALUES (:s, :s, 'role', '[\"coordinate\"]'::jsonb)"), {"s": role})
        for bot in (owner, lead, other_lead):
            conn.execute(text("INSERT INTO bot_profile_tags (bot_slug, tag_slug) VALUES (:b, :t)"),
                         {"b": bot, "t": role})
    board: list[dict] = []
    activity: list[tuple[str, str, dict]] = []
    protected: set[str] = set()
    blocked: list[tuple[str, str]] = []
    latest: dict[str, dict] = {}  # a closed card leaves the board but can still be read

    # BawtHub picks the coordinator when asked for "automatic" (null).
    bawthub_pick = {"bot": lead}
    asked: list[str] = []

    def patch(ref, fields, expected):
        if any(latest[ref].get(name) != value for name, value in expected.items()):
            return False
        if "coordinatorBotId" in fields:
            asked.append(ref)
            fields = {**fields, "coordinatorBotId": fields["coordinatorBotId"] or bawthub_pick["bot"]}
        latest[ref].update(fields)  # the board holds the same row
        return True

    checker = ChainChecker(engine, deliveries, board=lambda: [dict(c) for c in board],
                           patch=patch, fetch=lambda ref: dict(latest[ref]) if ref in latest else None,
                           reviews=lambda ref: [],
                           activity=lambda ref, kind, meta: activity.append((ref, kind, meta)),
                           block=lambda ref, reason: blocked.append((ref, reason)),
                           protected=lambda bot: bot in protected)
    # Never reused: the tests share a database, and one leaves notices pending on its card.
    short = f"TASK-{next(CARD_NUMBERS)}"

    def card(**over):
        row = {"id": f"cuid-{tag}", "shortId": short, "title": "Sample card", "status": "IN_PROGRESS",
               "agentBotId": owner, "coordinatorBotId": None, "archivedAt": None, "waitingOn": None, "waitingReason": None}
        row.update(over)
        board[:] = [row]
        latest[short] = row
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
                          short=short, card=card, latest=latest, role=role, sql=sql, turn_end=turn_end, notices=notices,
                          handled=handled, activity=activity, protected=protected, blocked=blocked,
                          bawthub_pick=bawthub_pick, asked=asked)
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


@pytest.mark.parametrize("status", ["QUEUED", "IN_PROGRESS", "WAITING", "REVIEW"])
@pytest.mark.parametrize("had", [None, "stranger", "owner"])
def test_an_open_assigned_card_without_a_usable_coordinator_gets_bawthubs_pick_once(chain, status, had):
    """Older cards, and those whose coordinator was deleted, lost the role or took the work."""
    chain.bawthub_pick["bot"] = chain.other_lead
    chain.card(status=status, coordinatorBotId=getattr(chain, str(had), had), waitingOn="RELEASE")
    chain.checker.run_pass()
    chain.checker.run_pass()
    assert chain.latest[chain.short]["coordinatorBotId"] == chain.other_lead
    assert chain.asked == [chain.short]


@pytest.mark.parametrize("card", [{"agentBotId": None}, {"coordinatorBotId": "lead"}, {"status": "COMPLETED"}])
def test_no_coordinator_is_asked_for_when_none_is_needed(chain, card):
    chain.card(**{"status": "QUEUED", **{name: getattr(chain, str(value), value) for name, value in card.items()}})
    chain.checker.run_pass()
    assert chain.asked == []


def test_a_card_keeps_its_coordinator_when_that_bots_protection_cant_be_read(chain):
    chain.card(coordinatorBotId=chain.lead)
    chain.protected.add(chain.lead)  # what an unknown answers
    chain.checker.run_pass()
    assert chain.asked == []


def test_an_escalation_waits_for_the_cards_coordinator(chain):
    chain.bawthub_pick["bot"] = None  # BawtHub couldn't pick yet
    chain.card()
    chain.turn_end()
    chain.checker.run_pass()
    chain.handled(chain.owner)
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "deferred"}
    chain.bawthub_pick["bot"] = chain.other_lead
    assert chain.checker.run_pass()["judged"] == {chain.short: "escalated"}
    assert len(chain.notices(chain.other_lead)) == 1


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

    # Its idle owner handed the card to another bot: that delivery is the next event.
    chain.checker.deliveries.enqueue(
        sender_bot_id=chain.owner, target_bot_id=chain.lead, message="please review", task_id=chain.short,
        payload={"bot_id": chain.lead, "messages": [{"role": "user", "content": "please review"}]})
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "chained"}
    assert chain.notices() == []


def test_a_message_waiting_inside_a_restart_retry_is_its_cards_next_event(chain):
    """TASK-4706: the carried message's own row is FAILED; the retry has another card."""
    chain.card()

    def send(task_id):
        return chain.checker.deliveries.enqueue(
            sender_bot_id=chain.owner, target_bot_id=chain.lead, message="please review", task_id=task_id,
            payload={"bot_id": chain.lead, "messages": [{"role": "user", "content": "please review"}]})[0]

    carried, retry = send(chain.short), send("TASK-1")
    chain.sql("UPDATE inter_bot_deliveries SET status = 'FAILED', metadata_json = metadata_json"
              " || jsonb_build_object('batch_carried_by', CAST(:retry AS text)) WHERE id = :id",
              id=carried.id, retry=retry.id)
    chain.sql("UPDATE inter_bot_deliveries SET metadata_json = metadata_json"
              " || jsonb_build_object('batch_carried_ids', jsonb_build_array(CAST(:carried AS text)))"
              " WHERE id = :id", id=retry.id, carried=carried.id)
    chain.turn_end()
    assert chain.checker.run_pass()["judged"] == {chain.short: "chained"}
    assert chain.notices() == []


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
    from llm_bawt.approvals.models import ToolApprovalRequest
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


@pytest.mark.parametrize("slug, steps, state, wakes", [
    ("svc.recreate-app", None, "succeeded", True),
    ("svc.recreate-app", None, "failed", False),
    ("svc.operation-sequence", ["svc.restart-app", "svc.recreate-bridge"], "succeeded", True),
    ("svc.operation-sequence", ["svc.sync-config"], "succeeded", False),
])
def test_a_succeeded_restart_or_recreate_wakes_the_waiting_card_once(chain, slug, steps, state, wakes):
    from llm_bawt.ops.models import OpsJob

    chain.card(status="WAITING", waitingOn="RESTART", waitingReason="live after the next restart")
    job, now = uuid.uuid4().hex, datetime.now(timezone.utc)
    with Session(chain.engine) as session:
        session.add(OpsJob(
            id=job, operation_slug=slug, idempotency_key=job, state=state, submitted_at=now, finished_at=now,
            sequence_json=steps and json.dumps({"steps": [{"op": op, "state": state} for op in steps]})))
        session.commit()
    chain.checker.run_pass()
    chain.checker.run_pass()
    assert [_event_ids(n) for n in chain.notices(chain.owner)] == ([[f"ops:{job}"]] if wakes else [])


def _event(chain, kind="restart"):
    event = f"api:test-{uuid.uuid4().hex}"
    chain.sql("INSERT INTO task_chain_events (id, kind) VALUES (:id, :k)", id=event, k=kind)
    return event


def _queued(chain, bot=None):
    return [n for n in chain.notices(bot) if n["status"] == "QUEUED"]


def _event_ids(notice):
    from llm_bawt.task_chain.event_notices import events_in

    return [e["id"] for e in events_in(_facts(notice))]


def _drop(chain, bot=None, card=..., **kwargs):
    from llm_bawt.task_chain.event_notices import drop_stale

    return drop_stale(chain.checker.deliveries, bot or chain.owner, protected=lambda b: b in chain.protected,
                      fetch=kwargs.pop("fetch", lambda ref: chain.board[0] if card is ... else card))


@pytest.mark.parametrize("passes", [1, 2])
def test_two_events_before_delivery_make_one_notice(chain, passes):
    chain.card(status="WAITING", waitingOn="RESTART")
    events = [_event(chain)]
    if passes == 2:
        chain.checker.run_pass()
    events.append(_event(chain))
    chain.checker.run_pass()
    [notice] = chain.notices(chain.owner)
    assert _event_ids(notice) == events
    payload = chain.sql("SELECT payload_json FROM inter_bot_deliveries WHERE id = :i", i=notice["id"]).scalar()
    assert payload["messages"][-1]["content"] == notice["message"]  # what the turn is sent

    # A replay after a crash (the events unmarked again) adds nothing.
    chain.sql("UPDATE task_chain_events SET processed_at = NULL WHERE id = ANY(:e)", e=events)
    chain.checker.run_pass()
    assert [n["message"] for n in chain.notices(chain.owner)] == [notice["message"]]

    # Once it has been delivered, a later event is a new notice.
    chain.handled(chain.owner)
    later = _event(chain)
    chain.checker.run_pass()
    assert [_event_ids(n) for n in _queued(chain)] == [[later]]


def test_a_notice_that_may_have_started_is_never_rewritten(chain):
    chain.card(status="WAITING", waitingOn="RESTART")
    _event(chain)
    chain.checker.run_pass()
    chain.sql("UPDATE inter_bot_deliveries SET delivery_mode = 'turn', transport_accepted_at = now()"
              " WHERE target_bot_id = :b", b=chain.owner)
    second = _event(chain)
    chain.checker.run_pass()
    first, new = chain.notices(chain.owner)
    assert _event_ids(new) == [second] and second not in first["message"]


@pytest.mark.parametrize("moved,why", [
    ({"status": "REVIEW"}, "in REVIEW"),
    ({"status": "IN_PROGRESS"}, "no longer waiting on a restart"),
    ({"status": "WAITING", "waitingOn": "RELEASE"}, "no longer waiting on a restart"),
    ({"status": "WAITING", "waitingOn": "RESTART", "archivedAt": "2026-01-01"}, "archived"),
])
def test_a_notice_whose_card_moved_on_is_dropped_and_the_card_checked_again(chain, moved, why):
    chain.card(status="WAITING", waitingOn="RESTART")
    _event(chain)
    chain.checker.run_pass()
    chain.card(**moved)
    [dropped] = _drop(chain)
    assert dropped.status == "CANCELLED" and why in dropped.last_error
    assert _queued(chain) == []
    judged = chain.checker.run_pass()["judged"]  # no turn ended, yet a stranded card is found
    assert judged == ({chain.short: "broken"} if moved == {"status": "IN_PROGRESS"}
                      else {chain.short: "chained"} if moved.get("waitingOn") == "RELEASE" else {})


def test_a_card_still_waiting_or_unreadable_keeps_its_notice(chain):
    chain.card(status="WAITING", waitingOn="RESTART")
    _event(chain)
    chain.checker.run_pass()
    assert _drop(chain) == [] and _drop(chain, card=None) == []
    assert len(_queued(chain, chain.owner)) == 1


def test_a_busy_owner_is_not_checked(chain):
    chain.card(status="WAITING", waitingOn="RESTART")
    _event(chain)
    chain.checker.run_pass()
    chain.sql("INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now(), '/test', true, :b, 'operator', 'streaming', '', '')",
              id=f"turn-busy-{uuid.uuid4().hex}", b=chain.owner)
    assert _drop(chain, fetch=lambda ref: pytest.fail("read the card")) == []


def test_an_event_that_arrives_during_the_card_read_keeps_the_notice(chain):
    chain.card(status="WAITING", waitingOn="RESTART")
    _event(chain)
    chain.checker.run_pass()

    def fetch(_ref):
        read = dict(chain.board[0], status="IN_PROGRESS")
        _event(chain)  # the owner parked the card again and the next restart came
        chain.checker.run_pass()
        return read

    assert _drop(chain, fetch=fetch) == []
    assert len(_queued(chain, chain.owner)) == 1


def test_a_waiting_card_takes_its_notice_to_its_new_owner_and_back(chain):
    chain.card(status="WAITING", waitingOn="RESTART")
    event = _event(chain)
    chain.checker.run_pass()
    for old, new in ((chain.owner, chain.lead), (chain.lead, chain.owner)):
        chain.card(status="WAITING", waitingOn="RESTART", agentBotId=new)
        assert {(r.target_bot_id, r.status) for r in _drop(chain, old)} == {(old, "CANCELLED"), (new, "QUEUED")}
        [notice] = _queued(chain)
        assert notice["target_bot_id"] == new and _event_ids(notice) == [event]


def test_queued_duplicates_collapse_to_the_latest(chain):
    """Notices queued one per event, as before TASK-4062."""
    from llm_bawt.delivery.notice import send_system_notice, with_facts

    chain.card(status="WAITING", waitingOn="RESTART")
    for event in ("one", "two"):
        send_system_notice(
            chain.checker.deliveries, chain.owner,
            with_facts("Event.", {"event": {"id": event}, "task": chain.short, "waiting_on": "RESTART"}),
            key=f"task-chain-event:{event}:{chain.short}", kind="TASK_CHAIN_EVENT", user=None,
            task_id=chain.short, metadata={})
    [dropped] = _drop(chain)
    assert dropped.last_error.startswith("superseded")
    assert [_event_ids(n) for n in _queued(chain)] == [["two"]]


def test_the_dispatcher_drops_a_stale_notice_before_it_claims(chain, monkeypatch):
    import asyncio

    from llm_bawt.task_chain import wakeup_staleness
    from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher

    chain.card(status="WAITING", waitingOn="RESTART")
    _event(chain)
    chain.checker.run_pass()
    monkeypatch.setattr(wakeup_staleness, "fetch_task", lambda ref: dict(chain.board[0], status="COMPLETED"))
    emitted = []

    async def emit(record):
        emitted.append(record.status)

    dispatcher = InterBotDeliveryDispatcher.__new__(InterBotDeliveryDispatcher)
    dispatcher.store = chain.checker.deliveries
    dispatcher._emit = emit
    asyncio.run(dispatcher._drop_stale_task_notices(chain.owner))
    assert emitted == ["CANCELLED"]
    assert dispatcher.store.claim_next(chain.owner, claim_owner="test", steer_capable=False) is None


def test_a_pending_catalog_edit_chains_its_card_until_decided(chain):
    """TASK-2719: an ops catalog batch waiting on a person is the proposing card's next event."""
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


# -- a finished card goes to its coordinator (TASK-4685), with the answer a person waits for (TASK-4466) --

ANSWER = "1. A leather wallet, $40\n2. A bird feeder, $25"


def _handed_over(chain, *, asked_by="user", assigned_with="agent_bot_id"):
    """``lead`` gave ``owner`` the card, in a turn ``asked_by`` started; returns the handoff."""
    from llm_bawt.message_authorship import AuthorReference

    store = chain.checker.deliveries
    turn = f"turn-delivery-{uuid.uuid4().hex}"
    request, _ = store.enqueue(sender_bot_id="user", target_bot_id=chain.lead, message="find a present",
                               payload={"user": "sam"}, author=AuthorReference(asked_by, "sam"))
    chain.sql("UPDATE inter_bot_deliveries SET turn_id = :t, status = 'DELIVERED' WHERE id = :id",
              t=turn, id=request.id)
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now() - interval '1 hour', now(), '/test', true, :b, 'sam', 'completed',"
              " '', '')", id=turn, b=chain.lead)
    args = {"title": "A present", assigned_with: chain.owner}
    chain.sql("INSERT INTO tool_call_records (created_at, turn_id, bot_id, tool_name, arguments_json, result_text,"
              " iteration) VALUES (now(), :t, :b, :tool, :args, :result, 0)", t=turn, b=chain.lead,
              tool="mcp__bawthub__tasks_create", args=json.dumps(args), result=f'{{"shortId":"{chain.short}"}}')
    handoff, _ = store.enqueue(sender_bot_id=chain.lead, target_bot_id=chain.owner, message="yours now",
                               payload={"user": "sam"}, author=AuthorReference("bot", chain.lead),
                               task_id=chain.short, metadata={"card_event": "handoff"})
    chain.sql("UPDATE inter_bot_deliveries SET status = 'DELIVERED' WHERE id = :id", id=handoff.id)
    return handoff


def _finish(chain, handoff, status="REVIEW", **over):
    """The worker's turn ends with the card in ``status``; a completed card leaves the board.

    Returns every notice sent about it.
    """
    kept = chain.latest.get(chain.short, {}).get("coordinatorBotId")
    chain.card(status=status, **{"statusSince": "2026-01-01T00:00:00.000Z", "coordinatorBotId": kept, **over})
    if status == "COMPLETED":
        chain.board.clear()
    turn = f"turn-{handoff.id}"
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now(), now(), '/test', true, :b, 'sam', 'completed', '', :r)"
              " ON CONFLICT (id) DO NOTHING", id=turn, b=chain.owner, r=ANSWER)
    chain.sql("INSERT INTO task_chain_checks (turn_id, bot_id, task_ref) VALUES (:t, :b, :r)"
              " ON CONFLICT (turn_id) DO UPDATE SET processed_at = NULL", t=turn, b=chain.owner, r=chain.short)
    chain.checker.run_pass()
    return _told(chain)


def _told(chain):
    return chain.sql("SELECT target_bot_id AS bot, message_kind AS kind, message, payload_json, status"
                     " FROM inter_bot_deliveries WHERE task_id = :r AND status <> 'CANCELLED'"
                     " AND message_kind IN ('TASK_REVIEW', 'TASK_HANDOFF_RESULT') ORDER BY ordinal",
                     r=chain.short).mappings().all()


def _no_coordinators(chain):
    chain.sql("UPDATE bot_tag_catalog SET capabilities = '[]'::jsonb WHERE slug = :r", r=chain.role)


@pytest.mark.parametrize("status", ["REVIEW", "NEEDS_USER", "COMPLETED", "BLOCKED"])
def test_a_finished_card_brings_its_answer_back_once(chain, status):
    handoff = _handed_over(chain)
    [notice] = _finish(chain, handoff, status)
    assert (notice["bot"], notice["kind"]) == (chain.lead, "TASK_REVIEW")
    assert _facts(notice) == {"task": chain.short, "title": "Sample card", "status": status, "done_by": chain.owner,
                              "asked_by": "sam", "asked_bot": chain.lead, "answer": ANSWER}
    assert notice["payload_json"]["user"] == "sam"  # it runs in the conversation of whoever asked
    assert len(_finish(chain, handoff, status)) == 1


def test_the_cards_coordinator_is_told_and_learns_which_bot_was_asked(chain):
    [notice] = _finish(chain, _handed_over(chain), coordinatorBotId=chain.other_lead)
    assert notice["bot"] == chain.other_lead
    facts = _facts(notice)
    assert (facts["asked_by"], facts["asked_bot"]) == ("sam", chain.lead)


def test_a_card_finished_without_a_review_goes_to_the_bot_that_was_asked(chain):
    [notice] = _finish(chain, _handed_over(chain), "COMPLETED", coordinatorBotId=chain.other_lead)
    assert notice["bot"] == chain.lead


def test_a_card_moved_on_after_its_review_is_told_once(chain):
    handoff = _handed_over(chain)
    _finish(chain, handoff)
    assert len(_finish(chain, handoff, "COMPLETED")) == 1


@pytest.mark.parametrize("named", ["other_lead", None, "owner", "stranger"])
def test_a_reviewed_card_has_a_coordinator_who_is_told_once_per_entry(chain, named):
    """One is picked when the card has none, or one that can't check it: its own worker, or no coordinator."""
    named = getattr(chain, str(named), named)
    chain.card(status="REVIEW", statusSince="2026-01-01T00:00:00.000Z", coordinatorBotId=named,
               response="Pushed abc123.")
    chain.checker.run_pass()  # no turn ended: a person moved the card
    chain.checker.run_pass()
    [notice] = _told(chain)
    assert notice["bot"] == (chain.other_lead if named == chain.other_lead else chain.lead)
    assert chain.latest[chain.short]["coordinatorBotId"] == notice["bot"]
    assert _facts(notice) == {"task": chain.short, "title": "Sample card", "status": "REVIEW",
                              "done_by": chain.owner, "response": "Pushed abc123."}

    # Sent back, then finished again: a new entry, a new notice.
    chain.sql("UPDATE inter_bot_deliveries SET status = 'DELIVERED' WHERE task_id = :r", r=chain.short)
    coordinator = notice["bot"]
    chain.card(status="IN_PROGRESS", statusSince="2026-01-02T00:00:00.000Z", coordinatorBotId=coordinator)
    chain.checker.run_pass()
    chain.card(status="REVIEW", statusSince="2026-01-03T00:00:00.000Z", coordinatorBotId=coordinator)
    chain.checker.run_pass()
    assert [n["bot"] for n in _told(chain)] == [coordinator, coordinator]


@pytest.mark.parametrize("moved", [{"coordinatorBotId": "other_lead"}, {"statusSince": "2026-01-05T00:00:00.000Z"}])
def test_a_card_that_moved_since_the_board_was_read_waits_for_the_next_pass(chain, moved):
    """Its new coordinator, or its new entry into REVIEW, is told once; the old one never is."""
    moved = {name: getattr(chain, value, value) for name, value in moved.items()}
    row = chain.card(status="REVIEW", statusSince="2026-01-01T00:00:00.000Z", coordinatorBotId=chain.lead)
    chain.latest[chain.short] = {**row, **moved}
    chain.checker.run_pass()
    assert _told(chain) == []
    chain.board[:] = [chain.latest[chain.short]]
    chain.checker.run_pass()
    chain.checker.run_pass()
    [notice] = _told(chain)
    assert notice["bot"] == moved.get("coordinatorBotId", chain.lead)


@pytest.mark.parametrize("with_coordinators", [True, False])
def test_a_card_sent_back_since_the_board_was_read_is_left_alone(chain, with_coordinators):
    if not with_coordinators:
        _no_coordinators(chain)
    row = chain.card(status="REVIEW", statusSince="2026-01-01T00:00:00.000Z")
    fetch = chain.checker.fetch

    def fetch_then_sent_back(ref):
        found = fetch(ref)
        chain.latest[ref] = {**row, "status": "IN_PROGRESS"}
        return found

    if with_coordinators:
        chain.latest[chain.short] = {**row, "status": "IN_PROGRESS"}
    else:
        chain.checker.fetch = fetch_then_sent_back
    chain.checker.run_pass()
    assert chain.latest[chain.short]["status"] == "IN_PROGRESS"
    assert chain.latest[chain.short]["coordinatorBotId"] is None
    assert _told(chain) == []


@pytest.mark.parametrize("failing", ["send", "read"])
def test_a_finished_card_nobody_could_be_told_of_is_tried_again(chain, monkeypatch, failing):
    from llm_bawt.task_chain import review_notice

    handoff = _handed_over(chain)
    with monkeypatch.context() as broken:
        if failing == "send":
            broken.setattr(review_notice, "send_system_notice", lambda *a, **k: 1 / 0)
        else:
            broken.setattr(chain.checker, "fetch", lambda ref: None)
        assert _finish(chain, handoff, "COMPLETED") == []
    chain.checker.run_pass(recheck_breaks=False)
    [notice] = _told(chain)
    assert _facts(notice)["answer"] == ANSWER
    pending = chain.sql("SELECT count(*) FROM task_chain_checks WHERE turn_id = :t AND processed_at IS NULL",
                        t=f"turn-{handoff.id}").scalar()
    assert pending == 0


@pytest.mark.parametrize("missing", [True, False])
def test_only_a_card_that_doesnt_exist_is_given_up_on(chain, monkeypatch, missing):
    from llm_bawt.task_chain.wakeup_staleness import TaskMissing

    reads = []

    def fetch(ref):
        reads.append(ref)
        if missing:
            raise TaskMissing(ref)

    handoff = _handed_over(chain)
    monkeypatch.setattr(chain.checker, "fetch", fetch)
    assert _finish(chain, handoff, "COMPLETED") == []
    chain.checker.run_pass(recheck_breaks=False)
    assert reads.count(chain.short) == (1 if missing else 2)
    pending = chain.sql("SELECT count(*) FROM task_chain_checks WHERE turn_id = :t AND processed_at IS NULL",
                        t=f"turn-{handoff.id}").scalar()
    assert pending == (0 if missing else 1)
    assert _told(chain) == []


def test_a_notice_for_an_earlier_review_entry_is_dropped_and_the_new_one_told(chain):
    from llm_bawt.task_chain.review_notice import drop_stale_reviews

    chain.card(status="REVIEW", statusSince="2026-01-01T00:00:00.000Z", coordinatorBotId=chain.lead, response="First.")
    chain.checker.run_pass()
    chain.card(status="REVIEW", statusSince="2026-01-03T00:00:00.000Z", coordinatorBotId=chain.lead, response="Second.")
    assert len(drop_stale_reviews(chain.checker.deliveries, chain.lead, fetch=chain.checker.fetch)) == 1
    chain.checker.run_pass()
    assert drop_stale_reviews(chain.checker.deliveries, chain.lead, fetch=chain.checker.fetch) == []
    [notice] = _told(chain)
    assert _facts(notice)["response"] == "Second."


def test_a_coordinator_named_while_the_fallback_runs_keeps_the_card(chain):
    _no_coordinators(chain)
    row = chain.card(status="REVIEW", statusSince="2026-01-01T00:00:00.000Z")
    fetch = chain.checker.fetch

    def fetch_then_named(ref):
        found = fetch(ref)
        chain.latest[ref] = {**row, "coordinatorBotId": chain.lead}
        return found

    chain.checker.fetch = fetch_then_named
    chain.checker.run_pass()
    assert chain.latest[chain.short]["status"] == "REVIEW"


def test_a_new_coordinator_is_told_and_the_old_ones_notice_is_dropped(chain):
    from llm_bawt.task_chain.review_notice import drop_stale_reviews

    since = "2026-01-01T00:00:00.000Z"
    store = chain.checker.deliveries

    def drop(bot):
        return drop_stale_reviews(store, bot, fetch=chain.checker.fetch)

    chain.card(status="REVIEW", statusSince=since, coordinatorBotId=chain.lead)
    chain.checker.run_pass()
    assert drop(chain.lead) == []  # still its card
    chain.card(status="REVIEW", statusSince=since, coordinatorBotId=chain.other_lead)
    chain.checker.run_pass()
    assert len(drop(chain.lead)) == 1
    assert [n["bot"] for n in _told(chain)] == [chain.other_lead]
    # Handed back before the first one ever ran: it is told after all.
    chain.card(status="REVIEW", statusSince=since, coordinatorBotId=chain.lead)
    chain.checker.run_pass()
    assert {n["bot"] for n in _told(chain)} == {chain.lead, chain.other_lead}
    chain.card(status="IN_PROGRESS", coordinatorBotId=chain.lead)
    assert len(drop(chain.lead)) == 1


def test_a_review_waits_for_the_turn_still_on_the_card(chain):
    card = chain.card(status="REVIEW", statusSince="2026-01-01T00:00:00.000Z")
    turn = f"turn-open-{uuid.uuid4().hex}"
    chain.sql("INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text, task_ref) VALUES (:id, now(), '/test', true, :b, 'operator', 'streaming', '', '', :r)",
              id=turn, b=chain.owner, r=card["shortId"])
    chain.checker.run_pass()
    assert _told(chain) == []
    chain.sql("UPDATE turn_logs SET ended_at = now(), status = 'completed' WHERE id = :id", id=turn)
    chain.checker.run_pass()
    assert len(_told(chain)) == 1


@pytest.mark.parametrize("why", ["none exists", "the only ones are private"])
def test_with_no_usable_coordinator_the_user_checks_the_card(chain, why):
    if why == "none exists":
        _no_coordinators(chain)
    else:
        chain.sql("INSERT INTO bot_tag_catalog (slug, name, kind, capabilities) VALUES ('private', 'private',"
                  " 'behavior', '[]'::jsonb) ON CONFLICT DO NOTHING")
        chain.sql("INSERT INTO bot_profile_tags (bot_slug, tag_slug) SELECT unnest(CAST(:b AS text[])), 'private'",
                  b=[chain.lead, chain.other_lead])
    handoff = _handed_over(chain)
    [notice] = _finish(chain, handoff)  # the bot the person asked still gets the result
    assert (notice["bot"], notice["kind"]) == (chain.lead, "TASK_HANDOFF_RESULT")
    assert _facts(notice)["answer"] == ANSWER
    card = chain.latest[chain.short]
    assert card["status"] == "NEEDS_USER"
    assert card["checkLinks"][0]["path"] == f"/tasks/board?taskModal={chain.short}"
    assert len(_finish(chain, handoff, "NEEDS_USER")) == 1


def test_with_no_coordinator_a_completed_card_still_reports_back(chain):
    _no_coordinators(chain)
    [notice] = _finish(chain, _handed_over(chain), "COMPLETED")
    assert (notice["bot"], notice["kind"]) == (chain.lead, "TASK_HANDOFF_RESULT")


def test_a_break_escalates_to_the_cards_coordinator_after_its_owner(chain):
    chain.card(coordinatorBotId=chain.other_lead)
    chain.turn_end()
    chain.checker.run_pass()
    assert [n["target_bot_id"] for n in chain.notices()] == [chain.owner]
    chain.handled(chain.owner)
    chain.turn_end()
    chain.checker.run_pass()
    assert [n["target_bot_id"] for n in chain.notices()] == [chain.owner, chain.other_lead]


def test_a_new_card_given_away_with_bot_id_alone_counts(chain):
    assert len(_finish(chain, _handed_over(chain, assigned_with="bot_id"))) == 1


@pytest.mark.parametrize("notes, answer", [
    ({}, f"Two ideas so far.\n\n{ANSWER}"),  # nothing on the card: everything the worker said goes
    ({"response": "The list, with shops."}, ANSWER),
    ({"outcome": "You have two present ideas."}, ANSWER),
])
def test_an_earlier_answer_is_sent_only_when_the_card_has_no_notes(chain, notes, answer):
    handoff = _handed_over(chain)
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text, task_ref) VALUES (:id, now(), now(), '/test', true, :b, 'sam', 'completed', '',"
              " 'Two ideas so far.', :r)", id=f"turn-{uuid.uuid4().hex}", b=chain.owner, r=chain.short)
    [notice] = _finish(chain, handoff, "COMPLETED", **notes)
    facts = _facts(notice)
    assert facts["answer"] == answer
    assert notes.items() <= facts.items()


def test_a_long_answer_keeps_its_end(chain):
    from llm_bawt.task_chain.review_notice import ANSWER_CHARS

    handoff = _handed_over(chain)
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now(), now(), '/test', true, :b, 'sam', 'completed', '', :r)",
              id=f"turn-{handoff.id}", b=chain.owner, r="x" * ANSWER_CHARS + ANSWER)
    [notice] = _finish(chain, handoff)
    facts = _facts(notice)
    assert len(facts["answer"]) == ANSWER_CHARS and facts["answer"].endswith(ANSWER) and facts["cut_short"] is True


@pytest.mark.parametrize("progress, reply, answer", [
    ("Looking \U0001f50d now.", f"\n\n{ANSWER}", ANSWER),
    (f"{ANSWER}\n\nClosing the card.", "", f"{ANSWER}\n\nClosing the card."),  # nothing after the last call: keep it all
])
def test_the_answer_leaves_out_the_progress_lines(chain, progress, reply, answer):
    handoff = _handed_over(chain)
    turn = f"turn-{handoff.id}"
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now(), now(), '/test', true, :b, 'sam', 'completed', '', :r)",
              id=turn, b=chain.owner, r=progress + reply)
    units = len(progress.encode("utf-16-le")) // 2
    # The subagent's own call, further on, doesn't cut the worker's text.
    for offset, parent in ((0, None), (units, None), (units + 5, "agent-call")):
        chain.sql("INSERT INTO tool_call_records (created_at, turn_id, bot_id, tool_name, arguments_json, iteration,"
                  " text_offset, parent_tool_use_id) VALUES (now(), :t, :b, 'Bash', '{}', 0, :o, :p)",
                  t=turn, b=chain.owner, o=offset, p=parent)
    [notice] = _finish(chain, handoff)
    assert _facts(notice)["answer"] == answer


def test_an_unfinished_card_is_not_reported(chain):
    assert _finish(chain, _handed_over(chain), "IN_PROGRESS") == []


def test_work_no_person_asked_for_is_not_reported(chain):
    assert _finish(chain, _handed_over(chain, asked_by="bot"), "COMPLETED") == []
    [notice] = _finish(chain, _handed_over(chain, asked_by="bot"))  # its coordinator still checks it
    assert "asked_by" not in _facts(notice)


def _worker_turn(chain, *steps):
    """A turn of the worker, earlier than the one ``_finish`` ends. Each step is a status it
    sets on the card, or a ``(message, task_id)`` it sends to the assigner."""
    from llm_bawt.message_authorship import AuthorReference

    turn = f"turn-{uuid.uuid4().hex}"
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now(), now(), '/test', true, :b, 'sam', 'completed', '', '')",
              id=turn, b=chain.owner)
    for step in steps:
        if isinstance(step, str):
            chain.sql("INSERT INTO tool_call_records (created_at, turn_id, bot_id, tool_name, arguments_json,"
                      " result_text, iteration) VALUES (now(), :t, :b, 'mcp__bawthub__tasks_update', :a, '{}', 0)",
                      t=turn, b=chain.owner, a=json.dumps({"task_id": chain.short, "status": step}))
        else:
            message, task_id = step
            chain.checker.deliveries.enqueue(
                sender_bot_id=chain.owner, target_bot_id=chain.lead, message=message, payload={"user": "sam"},
                author=AuthorReference("bot", chain.owner), task_id=task_id)


def _reported(chain, how):
    """The worker's turns before a short last one, in which it says nothing to the assigner."""
    report, other = (ANSWER, chain.short), "TASK-1"
    return {
        "finished, then reported": [("REVIEW", report)],
        "reported, then finished": [(report, "REVIEW")],
        "reported a turn after finishing": [("REVIEW",), (report,)],
        "left the closing to the assigner": [("IN_PROGRESS",), (report,)],
        "never set a status": [(report,)],
        "reported two cards at once": [("REVIEW", (f"{other} and {chain.short} are done.", other))],
        "never reported": [("REVIEW",)],
        "progress only": [("IN_PROGRESS", ("Halfway. Is $40 too much?", chain.short)), ("REVIEW",)],
        "progress, then waited": [(("Two shops so far.", chain.short), "WAITING")],
        "another card": [("REVIEW", (f"{other} is done, which helps {chain.short}.", other))],
        "something else": [("REVIEW", ("Is the board slow for you too?", None))],
    }[how]


@pytest.mark.parametrize("how, notices", [
    ("finished, then reported", 0), ("reported, then finished", 0), ("reported a turn after finishing", 0),
    ("left the closing to the assigner", 0), ("never set a status", 0), ("reported two cards at once", 0),
    ("never reported", 1), ("progress only", 1), ("progress, then waited", 1), ("another card", 1),
    ("something else", 1),
])
def test_a_result_the_worker_reported_in_an_earlier_turn_is_not_repeated(chain, how, notices):
    handoff = _handed_over(chain)
    for steps in _reported(chain, how):
        _worker_turn(chain, *steps)
    assert len(_finish(chain, handoff, "COMPLETED")) == notices


@pytest.mark.parametrize("filed", [True, False])
def test_a_worker_that_reports_back_in_its_last_turn_is_not_repeated(chain, filed):
    from llm_bawt.message_authorship import AuthorReference

    handoff = _handed_over(chain)
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text) VALUES (:id, now(), now(), '/test', true, :b, 'sam', 'completed', '', :r)",
              id=f"turn-{handoff.id}", b=chain.owner, r=ANSWER)
    chain.checker.deliveries.enqueue(
        sender_bot_id=chain.owner, target_bot_id=chain.lead, message=ANSWER, payload={"user": "sam"},
        author=AuthorReference("bot", chain.owner), task_id=chain.short if filed else None)
    assert _finish(chain, handoff, "COMPLETED") == []


def test_only_the_person_who_asked_gets_the_answer(chain):
    """TASK-4689: what the worker told someone else neither counts as the report nor is passed on."""
    from llm_bawt.message_authorship import AuthorReference

    handoff = _handed_over(chain)
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text, task_ref) VALUES (:id, now(), now(), '/test', true, :b, 'alex', 'completed', '',"
              " 'Alex, yours is a kite.', :r)", id=f"turn-{uuid.uuid4().hex}", b=chain.owner, r=chain.short)
    chain.checker.deliveries.enqueue(
        sender_bot_id=chain.owner, target_bot_id=chain.lead, message=ANSWER, payload={"user": "alex"},
        author=AuthorReference("bot", chain.owner), task_id=chain.short)
    [notice] = _finish(chain, handoff)
    assert notice["payload_json"]["user"] == "sam"
    assert _facts(notice)["answer"] == ANSWER


def test_a_card_handed_over_for_someone_who_did_not_ask_is_not_reported(chain):
    handoff = _handed_over(chain)
    chain.sql("UPDATE inter_bot_deliveries SET payload_json = jsonb_set(payload_json::jsonb, '{user}', '\"alex\"')"
              " WHERE id = :id", id=handoff.id)
    assert _finish(chain, handoff, "COMPLETED") == []


@pytest.mark.parametrize("side", ["owner", "lead"])
def test_a_protected_bot_on_either_side_stays_out_of_it(chain, side):
    chain.protected.add(getattr(chain, side))
    assert _finish(chain, _handed_over(chain), "COMPLETED") == []


# -- the steps live in a skill; a notice carries them only for a bot that lacks them (TASK-4936) --

SECTION = "## Card checks\n\n**Card to check**: call `<mcp>tasks_update`."


@pytest.fixture
def skill(tmp_path, monkeypatch):
    """The installed agent-system skill, with another section after the steps."""
    from agent_bridge.skill_sources import AmbientSource
    from llm_bawt.task_chain import steps

    file = tmp_path / "agent-system" / "SKILL.md"
    file.parent.mkdir()
    file.write_text(f"---\nname: agent-system\ndescription: Cards.\n---\n# Tasks\n\n{SECTION}\n\n## Other\n\nMore.\n")
    monkeypatch.setattr(steps, "AmbientSource", lambda: AmbientSource((tmp_path,)))
    return file


def _conversation(chain, bot, prompt, *, user="sam", backend="claude-code"):
    """``bot``'s active conversation with ``user``, pinned to ``prompt``."""
    from llm_bawt.service.system_prompt_pin import PIN_KEY, prompt_sha256

    turn, pin = f"turn-{uuid.uuid4().hex}", {"sha256": prompt_sha256(prompt)}
    chain.sql("INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status, user_prompt,"
              " response_text, request_json) VALUES (:id, now(), now(), '/test', true, :b, :u, 'completed', '', '', :j)",
              id=turn, b=bot, u=user, j=json.dumps({PIN_KEY: {**pin, "text": prompt}}))
    chain.sql("INSERT INTO sessions (id, bot_id, user_id, status, started_at, session_metadata)"
              " VALUES (:id, :b, :u, 'active', now(), CAST(:m AS jsonb))",
              id=uuid.uuid4().hex, b=bot, u=user, m=json.dumps({PIN_KEY: {**pin, "turn_id": turn}}))
    _profile(chain, bot, backend)


def _profile(chain, bot, backend):
    from llm_bawt.runtime_settings import BotProfile

    with Session(chain.engine) as session:
        session.add(BotProfile(slug=bot, name=bot, description="", system_prompt="",
                                        bot_type="agent", harness=backend))  # a trigger sets agent_backend from it
        session.commit()


@pytest.mark.parametrize("prompt, user, backend, carried", [
    (f"You are a bot.\n\n{SECTION}\n\nMore.", "sam", "claude-code", False),
    ("You are a bot with that skill turned off.", "sam", "claude-code", True),
    (f"{SECTION[:-1]}, as it read before.", "sam", "claude-code", True),
    (SECTION, "sam", "codex", True),  # its first compaction drops the skill
    (SECTION, "alex", "claude-code", True),  # the notice runs in sam's conversation, not this one
])
def test_a_notice_carries_the_steps_only_for_a_bot_that_lacks_them(chain, skill, prompt, user, backend, carried):
    _conversation(chain, chain.lead, prompt, user=user, backend=backend)
    [notice] = _finish(chain, _handed_over(chain))
    assert notice["message"].startswith("[Card to check: ")
    assert ("**Card to check**: call `tasks_update`." in notice["message"]) is carried
    assert "## Other" not in notice["message"]
    assert _facts(notice)["answer"] == ANSWER


def test_a_bot_with_no_conversation_yet_gets_the_steps(chain, skill):
    [notice] = _finish(chain, _handed_over(chain))
    assert "**Card to check**" in notice["message"]


def test_a_chain_check_names_the_skill_and_carries_the_steps_when_needed(chain, skill, monkeypatch):
    monkeypatch.setattr("llm_bawt.task_chain.steps.resolve_delivery_user", lambda *a, **k: "sam")
    chain.card()
    chain.turn_end()
    chain.checker.run_pass()
    [without] = chain.notices(chain.owner)
    assert "Steps: agent-system skill, Card checks.]" in without["message"] and SECTION[:15] in without["message"]


def test_an_installed_skill_without_the_section_still_sends_the_line(chain, skill):
    skill.write_text("---\nname: agent-system\ndescription: Cards.\n---\n# Tasks\n")
    [notice] = _finish(chain, _handed_over(chain))
    assert notice["message"].splitlines()[0].endswith("Card checks.]") and len(notice["message"].splitlines()) == 2
