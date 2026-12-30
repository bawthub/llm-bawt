"""TASK-1754: which task each turn works on, on a private PostgreSQL.

Real turn_logs, tool_call_records and inter_bot_deliveries rows for fixture
bots only. Covers the source order (association > starting delivery >
mutation), ignored read-only/failed/steered records, ref normalization,
Claude and Codex tool names, the time window, and bot live state.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.bot_live_state import BotIdentity, BotLiveStateReader
from llm_bawt.turn_task import normalize_task_ref, resolve_turn_tasks
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def rig():
    from types import SimpleNamespace

    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.runtime_settings import BotProfileStore

    config = require_test_db_config()
    deliveries = InterBotDeliveryStore(config)
    profiles = BotProfileStore(config)
    assert deliveries.engine is not None
    tag = uuid.uuid4().hex[:12]
    ctx = SimpleNamespace(engine=deliveries.engine, deliveries=deliveries, bots=[])

    def bot():
        slug = f"test-tt-{tag}-{len(ctx.bots)}"
        profiles.upsert({"slug": slug, "name": slug, "bot_type": "agent",
                         "agent_backend": "claude-code"})
        ctx.bots.append(slug)
        return slug

    ctx.bot = bot
    yield ctx
    with ctx.engine.begin() as conn:
        for slug in ctx.bots:
            for sql in (
                "DELETE FROM tool_call_records WHERE bot_id=:b",
                "DELETE FROM inter_bot_deliveries WHERE target_bot_id=:b OR sender_bot_id=:b",
                "DELETE FROM turn_logs WHERE bot_id=:b",
                "DELETE FROM bot_profiles WHERE slug=:b",
            ):
                conn.execute(sa_text(sql), {"b": slug})


def _turn(engine, bot, *, turn_id=None, ended=False, age=timedelta(0)):
    turn_id = turn_id or f"turn-{uuid.uuid4().hex}"
    with engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status,
                                   user_prompt, response_text, ended_at)
            VALUES (:id, now() - :age, '/test', true, :bot, 'fixture-user',
                    CASE WHEN :ended THEN 'ok' ELSE 'streaming' END, '', '',
                    CASE WHEN :ended THEN now() - :age END)
        """), {"id": turn_id, "bot": bot, "ended": ended, "age": age})
    return turn_id


_SECONDS = iter(range(1, 10_000))


def _call(engine, bot, turn_id, tool, args, *, error=False):
    # Strictly increasing timestamps: "newest" must not depend on insert speed.
    at = datetime(2026, 11, 4, tzinfo=timezone.utc) + timedelta(seconds=next(_SECONDS))
    with engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO tool_call_records (created_at, tool_name, iteration, bot_id, turn_id,
                                           arguments_json, is_error)
            VALUES (:at, :tool, 0, :bot, :turn, :args, :error)
        """), {"at": at, "tool": tool, "bot": bot, "turn": turn_id,
               "args": json.dumps(args), "error": error})


def _deliver(rig, sender, target, task_id):
    record, _ = rig.deliveries.enqueue(
        sender_bot_id=sender, target_bot_id=target, message="work", task_id=task_id,
        payload={"messages": [{"role": "user", "content": "work"}], "bot_id": target,
                 "user": "fixture-user", "stream": True},
    )
    return record


def _resolve(rig, turn_id):
    with rig.engine.connect() as conn:
        found = resolve_turn_tasks(conn, turn_ids=[turn_id])
    return (found[0].task_ref, found[0].source) if found else None


def test_association_beats_delivery_beats_mutation(rig):
    sender, bot = rig.bot(), rig.bot()
    delivery = _deliver(rig, sender, bot, "TASK-11")
    turn = _turn(rig.engine, bot, turn_id=f"turn-{delivery.id}")
    _call(rig.engine, bot, turn, "mcp__bawthub__tasks_update", {"task_id": "TASK-12"})
    assert _resolve(rig, turn) == ("TASK-11", "delivery")

    _call(rig.engine, bot, turn, "mcp__bawthub__tasks_associate_current", {"task_id": "TASK-13"})
    assert _resolve(rig, turn) == ("TASK-13", "association")


def test_newest_mutation_wins_and_reads_never_count(rig):
    bot = rig.bot()
    turn = _turn(rig.engine, bot)
    _call(rig.engine, bot, turn, "mcp__bawthub__tasks_get_context", {"task_id": "TASK-20"})
    _call(rig.engine, bot, turn, "tasks_get", {"task_id": "TASK-21"})
    assert _resolve(rig, turn) is None

    _call(rig.engine, bot, turn, "mcp__bawthub__steps_update", {"task_id": "TASK-22"})
    _call(rig.engine, bot, turn, "tasks_reviews_add", {"task_id": "task-23"})  # Codex name
    _call(rig.engine, bot, turn, "mcp__bawthub__tasks_reviews_list", {"task_id": "TASK-24"})
    _call(rig.engine, bot, turn, "mcp__bawthub__tasks_update", {"task_id": "TASK-25"}, error=True)
    assert _resolve(rig, turn) == ("TASK-23", "mutation")


def test_link_flag_on_tasks_update_is_an_association(rig):
    bot = rig.bot()
    turn = _turn(rig.engine, bot)
    _call(rig.engine, bot, turn, "mcp__bawthub__tasks_update",
          {"task_id": "TASK-30", "associate_current_turn": True})
    _call(rig.engine, bot, turn, "mcp__bawthub__tasks_update", {"task_id": "TASK-31"})
    assert _resolve(rig, turn) == ("TASK-30", "association")


def test_steered_deliveries_do_not_assign_the_turn(rig):
    sender, bot = rig.bot(), rig.bot()
    start = _deliver(rig, sender, bot, "TASK-40")
    turn = _turn(rig.engine, bot, turn_id=f"turn-{start.id}")
    steered = _deliver(rig, sender, bot, "TASK-41")
    with rig.engine.begin() as conn:  # a later message steered into the same turn
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET target_turn_id=:t WHERE id=:d"),
                     {"t": turn, "d": steered.id})
    assert _resolve(rig, turn) == ("TASK-40", "delivery")


def test_a_delivery_without_a_task_falls_through_to_mutation(rig):
    sender, bot = rig.bot(), rig.bot()
    start = _deliver(rig, sender, bot, None)
    turn = _turn(rig.engine, bot, turn_id=f"turn-{start.id}")
    _call(rig.engine, bot, turn, "mcp__bawthub__steps_add", {"task_id": "cmabc123cuid"})
    assert _resolve(rig, turn) == ("cmabc123cuid", "mutation")


def test_only_the_turn_prefix_matches_a_delivery(rig):
    sender, bot = rig.bot(), rig.bot()
    start = _deliver(rig, sender, bot, "TASK-45")
    lookalike = _turn(rig.engine, bot, turn_id=f"xxxx-{start.id}")  # same length prefix
    assert _resolve(rig, lookalike) is None


def test_window_and_bot_filters(rig):
    one, two = rig.bot(), rig.bot()
    old = _turn(rig.engine, one, ended=True, age=timedelta(hours=30))
    fresh = _turn(rig.engine, one, ended=True)
    running_since_long = _turn(rig.engine, two, age=timedelta(hours=30))
    for bot, turn in ((one, old), (one, fresh), (two, running_since_long)):
        _call(rig.engine, bot, turn, "mcp__bawthub__tasks_update", {"task_id": "TASK-50"})
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    with rig.engine.connect() as conn:
        found = {t.turn_id for t in resolve_turn_tasks(conn, bots=[one, two], since=since)}
        only_two = resolve_turn_tasks(conn, bots=[two], since=since)
    assert found == {fresh, running_since_long}  # an open turn counts however old
    assert [t.turn_id for t in only_two] == [running_since_long]


def test_live_state_carries_the_running_and_last_turn_task(rig):
    busy, idle = rig.bot(), rig.bot()
    done = _turn(rig.engine, idle, ended=True)
    _call(rig.engine, idle, done, "mcp__bawthub__tasks_associate_current", {"task_id": "TASK-60"})
    running = _turn(rig.engine, busy)
    _call(rig.engine, busy, running, "steps_set", {"task_id": "TASK-61"})

    states = BotLiveStateReader(rig.engine).read(
        BotIdentity(slug, "agent", "claude-code") for slug in (busy, idle))

    assert states[busy]["turn"]["task"] == {"task_ref": "TASK-61", "source": "mutation"}
    assert states[idle]["turn"]["task"] is None
    assert states[idle]["last_turn"]["turn_id"] == done
    assert states[idle]["last_turn"]["task"] == {"task_ref": "TASK-60", "source": "association"}


@pytest.mark.parametrize(("raw", "ref"), [
    ("TASK-7", "TASK-7"), ("task-7", "TASK-7"), (" Task-007 ", "TASK-7"),
    ("cmvu3go2d00m80mt5n6z3f73t", "cmvu3go2d00m80mt5n6z3f73t"), ("", None), (None, None),
])
def test_normalize_task_ref(raw, ref):
    assert normalize_task_ref(raw) == ref


def test_task_snapshot_is_turn_scoped_and_explicit_association_wins(rig):
    from llm_bawt.sessions.turn_task_attribution import write_attribution

    bot = rig.bot()
    turn = _turn(rig.engine, bot)
    other = _turn(rig.engine, bot, ended=True)
    args = dict(turn_id=turn, bot_id=bot, user_id="fixture-user")
    write_attribution(rig.engine, **args, task_ref="cm-first", source="active_assignment")
    assert _resolve(rig, turn) == ("cm-first", "active_assignment")
    assert _resolve(rig, other) is None
    # An incidental mutation/read does not replace the admission snapshot.
    _call(rig.engine, bot, turn, "tasks_update", {"task_id": "TASK-123"})
    assert _resolve(rig, turn) == ("cm-first", "active_assignment")
    write_attribution(rig.engine, **args, task_ref="cm-explicit", source="association", explicit=True)
    write_attribution(rig.engine, **args, task_ref="cm-late", source="active_assignment")
    assert _resolve(rig, turn) == ("cm-explicit", "association")


def test_snapshot_scope_and_starting_delivery_exclude_steers(rig):
    from llm_bawt.sessions.turn_task_attribution import starting_delivery, write_attribution

    sender, bot = rig.bot(), rig.bot()
    start = _deliver(rig, sender, bot, "TASK-71")
    turn = _turn(rig.engine, bot, turn_id=start.turn_id)
    steer = _deliver(rig, sender, bot, "TASK-72")
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET target_turn_id=:t WHERE id=:d"),
                     {"t": turn, "d": steer.id})
    assert starting_delivery(rig.engine, turn, bot, "fixture-user") == "TASK-71"
    assert starting_delivery(rig.engine, turn, bot, "wrong-user") is None
    write_attribution(rig.engine, turn_id=turn, bot_id=bot, user_id="wrong-user",
                      task_ref="TASK-73", source="association", explicit=True)
    with rig.engine.connect() as conn:
        assert conn.execute(sa_text("SELECT task_ref FROM turn_logs WHERE id=:t"),
                            {"t": turn}).scalar_one() is None


def test_retro_read_exact_turn_union_deduplicates_and_never_returns_content(rig):
    from llm_bawt.service.task_retro_read import read_retro_turns
    from llm_bawt.sessions.turn_task_attribution import write_attribution

    sender, bot = rig.bot(), rig.bot()
    delivery = _deliver(rig, sender, bot, "TASK-2019")
    turn = _turn(rig.engine, bot, turn_id=delivery.turn_id, ended=True)
    write_attribution(rig.engine, turn_id=turn, bot_id=bot, user_id="fixture-user",
                      task_ref="cm-retro", source="active_assignment")
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET trigger_message_id='retro-trigger', "
                             "token_usage_json=:usage WHERE id=:turn"), {
            "turn": turn, "usage": json.dumps({"total_cost_usd": "1.23", "input_tokens": 999,
                "turn_request_totals": {"input_tokens": 100, "cache_read_tokens": 80,
                                        "cache_creation_tokens": 10, "requests": 2}})})
    link = {"bot_id": bot, "trigger_message_id": "retro-trigger", "task_ref": "cm-retro"}
    with rig.engine.connect() as conn:
        result = read_retro_turns(conn, links=[link, link], refs=["TASK-2019", "cm-retro"])
    [row] = [r for r in result["turns"] if r["bot_id"] == bot]
    assert result["truncated"] is False
    assert row["task_ref"] == "cm-retro" and row["attribution_source"] == "task_turn_link"
    assert row["fresh_input_tokens"] == 20 and row["cost_usd"] == "1.23"
    assert not (set(row) & {"user_prompt", "request_json", "response_text", "tool_calls_json"})


def test_retro_read_half_open_week_and_ambiguous_links(rig):
    from llm_bawt.service.task_retro_read import read_retro_turns

    bot = rig.bot()
    turn = _turn(rig.engine, bot, ended=True)
    theirs = _turn(rig.engine, bot, ended=True)
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=7)
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET created_at=:at, trigger_message_id='multi' WHERE id=:id"),
                     {"at": start, "id": turn})
        # Usage covers every user of the installation.
        conn.execute(sa_text("UPDATE turn_logs SET created_at=:at, user_id='other-user' WHERE id=:id"),
                     {"at": start + timedelta(days=1), "id": theirs})
    links = [{"bot_id": bot, "trigger_message_id": "multi", "task_ref": ref}
             for ref in ("cm-first", "cm-second")]
    with rig.engine.connect() as conn:
        result = read_retro_turns(conn, links=links, start=start, end=end)
        excluded = read_retro_turns(conn, links=links,
                                    start=start - timedelta(days=7), end=start)
    mine = [row for row in result["turns"] if row["bot_id"] == bot]
    assert [row["id"] for row in mine] == [turn, theirs]
    assert mine[0]["task_ref"] is None and mine[0]["attribution_source"] == "ambiguous"
    assert not [row for row in excluded["turns"] if row["bot_id"] == bot]


def test_quota_fleet_totals_match_whether_or_not_the_window_was_already_read(rig):
    from llm_bawt.service.task_retro_read import read_quota_fleet, read_retro_turns

    bot = rig.bot()
    week = datetime(2026, 11, 1, tzinfo=timezone.utc)
    path = {"vendor": "anthropic", "billing_mode": "subscription"}
    # (day, usage): before the week, in each part of it, and after its end.
    rows = [(-1, {"total_cost_usd": 1000, "access_path": path}),
            (0, {"total_cost_usd": 1, "access_path": path}),
            (2, {"total_cost_usd": "2.5", "access_path": path}),
            (3, {"access_path": path}),
            (3, {"total_cost_usd": 500, "access_path": {**path, "billing_mode": "api"}}),
            (3, None),
            (5, {"total_cost_usd": 4, "access_path": path}),
            (6, {"total_cost_usd": 1000, "access_path": path})]
    # A second subscription's work has its own weekly limit; an unnamed account can't be told.
    others = [("m@anthropic-oauth-2", {"total_cost_usd": 300, "access_path": path}),
              (None, {"total_cost_usd": 200, "access_path": path}),
              # Ran out here and finished on the second one: only the first part counts.
              ("m@anthropic-oauth-2", {"total_cost_usd": 100, "access_path": path, "route_switch": {
                  "from": {"ref": "m@anthropic-oauth", "access_path": path, "total_cost_usd": 0.5,
                           "turn_request_totals": {"requests": 1}}, "to": {"ref": "m@anthropic-oauth-2"}}})]
    for day, usage, model in [*((day, usage, "m@anthropic-oauth") for day, usage in rows),
                              *((2, usage, model) for model, usage in others)]:
        turn = _turn(rig.engine, bot, ended=True)
        with rig.engine.begin() as conn:
            conn.execute(sa_text("UPDATE turn_logs SET created_at=:at, model=:model, token_usage_json=:usage "
                                 "WHERE id=:id"),
                         {"at": week + timedelta(days=day), "id": turn, "model": model,
                          "usage": json.dumps(usage) if usage else "not json"})
    quota = {"start": week, "end": week + timedelta(days=6), "access_path": "anthropic-oauth"}
    expected = {"fleet": {"turns": 5, "priced_turns": 4, "cost_usd": "8.0"}, "truncated": False}
    with rig.engine.connect() as conn:
        assert read_quota_fleet(conn, **quota) == expected
        # Overlapping the start, inside, overlapping the end, and not at all.
        for first, last in ((-3, 3), (2, 4), (3, 10), (-9, -2)):
            start, end = week + timedelta(days=first), week + timedelta(days=last)
            read = read_retro_turns(conn, links=[], start=start, end=end)
            assert read_quota_fleet(conn, **quota, window=(start, end, read)) == expected


def test_a_turns_usage_summary_follows_its_record_and_an_unfilled_turn_reads_the_same(rig):
    from llm_bawt.service.task_retro_read import read_retro_turns

    turn = _turn(rig.engine, rig.bot(), ended=True)
    at = datetime(2031, 3, 5, tzinfo=timezone.utc)
    fields = {"access_path": {"billing_mode": "api", "vendor": "acme"}, "total_cost_usd": 0.1, "output_tokens": 7,
              "turn_request_totals": {"input_tokens": 9, "cache_read_tokens": 4, "cache_creation_tokens": 2},
              "cost_source": "catalog_pricing", "usage_status": "final",
              "route_switch": {"from": {"ref": "m@acme", "turn_request_totals": {"requests": 2}}, "to": {}}}
    summary = sa_text("SELECT usage_summary FROM turn_logs WHERE id=:id")
    window = {"links": [], "start": at, "end": at + timedelta(days=1)}
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET created_at=:at WHERE id=:id"), {"at": at, "id": turn})
        for raw, kept in ((json.dumps({**fields, "context": "long detail"}), fields),
                          (json.dumps({"context": "\x00", "output_tokens": 3}), None),
                          ("not json", None), ("[1]", None), (None, None),
                          (json.dumps({"output_tokens": 3}), {**dict.fromkeys(fields), "output_tokens": 3})):
            conn.execute(sa_text("UPDATE turn_logs SET token_usage_json=:raw WHERE id=:id"), {"raw": raw, "id": turn})
            assert conn.execute(summary, {"id": turn}).scalar() == kept
            filled = read_retro_turns(conn, **window)["turns"]
            conn.execute(sa_text("UPDATE turn_logs SET usage_summary=NULL WHERE id=:id"), {"id": turn})
            assert [t["id"] for t in filled] == [turn]
            assert (filled[0]["earlier"] or {}).get("model_requests") == (2 if kept is fields else None)
            assert read_retro_turns(conn, **window)["turns"] == filled


def test_retro_messages_include_structured_steers_from_every_user(rig):
    from llm_bawt.service.task_retro_read import read_retro_messages

    sender, target = rig.bot(), rig.bot()
    start = _deliver(rig, sender, target, "TASK-2019")
    steer = _deliver(rig, sender, target, "TASK-2019")
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET target_turn_id=:t WHERE id=:d"),
                     {"t": start.turn_id, "d": steer.id})
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET payload_json="
                             "jsonb_set(CAST(payload_json AS jsonb), '{user}', '\"other-user\"') WHERE id=:d"),
                     {"d": steer.id})
    with rig.engine.connect() as conn:
        found = read_retro_messages(conn, refs=["TASK-2019"])
    assert {row["id"] for row in found["messages"]} >= {start.id, steer.id}
    assert found["messages_truncated"] is False
