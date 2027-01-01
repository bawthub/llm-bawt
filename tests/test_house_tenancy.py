"""TASK-2118: a bot moves itself into a free house and out of its own.

The decision logic runs on a SQLite stand-in for the profile store; the real
store, the shared assignment lock and the races are in test_house_tenancy_pg.py.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import DateTime, bindparam, create_engine, text
from sqlalchemy.pool import StaticPool

from llm_bawt.houses import lease as house_lease, tenancy as house_tenancy
from llm_bawt.houses.retirement import RESERVATIONS
from llm_bawt.houses.tenancy import (
    HouseMoveRefused, HouseState, list_houses, move_in, move_out, read_house_state,
    set_pin,
)
from tests.bot_tag_fixtures import static_tags
from tests.service_stub import ServiceStub


class Store:
    """Just enough of BotProfileStore: get, upsert on a borrowed session, engine."""

    def __init__(self, **bots):
        self.engine = create_engine("sqlite://", poolclass=StaticPool,
                                    connect_args={"check_same_thread": False, "detect_types": 1})
        self.writes = []
        with self.engine.begin() as conn:
            conn.execute(text("CREATE TABLE bot_profiles (slug TEXT PRIMARY KEY, bot_type TEXT, "
                              "agent_backend TEXT, house TEXT, house_pinned BOOLEAN)"))
            conn.execute(text("CREATE TABLE computer_access (id INTEGER PRIMARY KEY, allowed BOOLEAN,"
                              " changed_by TEXT, changed_at TIMESTAMP)"))
            conn.execute(text("CREATE TABLE turn_logs (bot_id TEXT, ended_at TIMESTAMP)"))
            conn.execute(text("CREATE TABLE inter_bot_deliveries (target_bot_id TEXT, status TEXT)"))
            RESERVATIONS.create(conn)
            for slug, fields in bots.items():
                conn.execute(text("INSERT INTO bot_profiles VALUES (:slug, :bot_type, :backend, "
                                  ":house, :pinned)"), {
                    "slug": slug, "bot_type": fields.get("bot_type", "agent"),
                    "backend": fields.get("backend", "claude-code"),
                    "house": fields.get("house"), "pinned": fields.get("pinned", False)})

    def get(self, slug):
        with self.engine.connect() as conn:
            row = conn.execute(text("SELECT * FROM bot_profiles WHERE slug=:s"), {"s": slug}).first()
        return None if row is None else SimpleNamespace(**row._mapping)

    def upsert(self, payload, *, session, require_existing):
        assert require_existing
        self.writes.append(payload)
        session.connection().execute(
            text("UPDATE bot_profiles SET house=:h, house_pinned=:p WHERE slug=:s"),
            {"h": payload["house"], "p": payload["house_pinned"], "s": payload["slug"]})

    def set(self, slug, **fields):
        with self.engine.begin() as conn:
            for k, v in fields.items():
                conn.execute(text(f"UPDATE bot_profiles SET {k}=:v WHERE slug=:s"), {"v": v, "s": slug})

    def worked(self, slug, minutes_ago, *, queued=False):
        """Its last turn ended then; None means it is still running."""
        ended = None if minutes_ago is None else datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
        with self.engine.begin() as conn:
            conn.execute(text("INSERT INTO turn_logs VALUES (:s, :e)").bindparams(
                bindparam("e", type_=DateTime)), {"s": slug, "e": ended})
            if queued:
                conn.execute(text("INSERT INTO inter_bot_deliveries VALUES (:s, 'QUEUED')"), {"s": slug})

    def computer_access(self, allowed):
        with self.engine.begin() as conn:
            conn.execute(text("DELETE FROM computer_access"))
            conn.execute(text("INSERT INTO computer_access VALUES (1, :a, 'sam', '2026-01-01 00:00:00')"),
                         {"a": allowed})

    def house(self, slug):
        return self.get(slug).house


class FakeRedis:
    def __init__(self, groups=None, **values):
        self.values = {k.replace("__", ":"): v for k, v in values.items()}
        self.groups = groups or {}
        self.sets = []

    def exists(self, key):
        return key in self.groups

    def xinfo_groups(self, stream):
        return self.groups[stream]

    def scan_iter(self, match):
        import fnmatch

        return [k for k in self.values.keys() | self.groups.keys()
                if fnmatch.fnmatchcase(k, match)]

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value, ex=None):
        self.sets.append((key, value, ex))
        self.values[key] = value


POOL = {"h1": "claude-code", "h2": "claude-code", "h3": "claude-code", "c1": "codex"}


def state(**overrides):
    base = HouseState(leases={"h1": {"claude-code": "5"}, "h2": {"claude-code": "7"},
                              "c1": {"codex": "1"}, "h9": {"claude-code": "1"}},
                      pool=POOL)
    return lambda: HouseState(**{**base.__dict__, **overrides})


LIVE = state()


@pytest.fixture(autouse=True)
def tags(monkeypatch):
    monkeypatch.setattr("llm_bawt.bot_tags.BotTags", static_tags(private={"shy"}))


def test_read_house_state_reads_leases_recycle_markers_and_running_turns():
    client = FakeRedis(**{
        "agent:house:h1:lease:claude-code": "5", "agent:house:h1:epoch:claude-code": "5",
        "agent:house:h2:recycle:claude-code": "7", "agent:house:BAD!:lease:x": "1",
        "agent:turn:req:r1": "agent:commands:house:h2", "agent:turn:req:r2": "agent:commands",
    })
    got = read_house_state(client, [{"id": "h1", "harness": "claude-code"}])
    assert got.leases == {"h1": {"claude-code": "5"}}
    assert got.recycling == {("h2", "claude-code"): "7"}
    assert got.busy_streams == {"agent:commands:house:h2", "agent:commands"}
    assert got.pool == {"h1": "claude-code"}
    assert read_house_state(client).pool is None


def test_read_house_state_carries_origin_from_its_configured_pool_snapshot():
    got = read_house_state(FakeRedis(), [
        {"id": "h1", "harness": "claude-code", "preview_host": "https://h1.example.test"},
    ])
    assert got.preview_hosts == {"h1": "https://h1.example.test"}


@pytest.mark.parametrize("group,busy", [
    ({"lag": 0, "pending": 0}, False),
    ({"lag": 1, "pending": 0}, True),  # routed, nobody has read it yet
    ({"lag": 0, "pending": 1}, True),  # read, no turn record yet
    ({"lag": None, "pending": 0}, True),  # unknown lag is never drained
])
def test_an_unread_or_unacked_send_holds_the_house(group, busy):
    stream = "agent:commands:house:h1"
    client = FakeRedis(groups={stream: [group]}, **{"agent:house:h1:lease:claude-code": "5"})
    got = read_house_state(client, [{"id": "h1", "harness": "claude-code"}])
    assert got.status("h1", "claude-code", []) == ("draining" if busy else "free")


@pytest.mark.parametrize("groups", [[], [{"lag": 1, "pending": 0}],
                                   [{"lag": 0, "pending": 1}]])
def test_stopped_house_stream_is_not_forgotten_when_its_lease_expires(groups):
    stream = "agent:commands:house:h3"
    client = FakeRedis(groups={stream: groups})
    got = read_house_state(client, [])
    assert got.busy_streams == {stream}


@pytest.mark.parametrize("overrides,house,status", [
    ({}, "h1", "free"),
    ({}, "c1", "incompatible"),  # configured for codex
    ({}, "h3", "down"),  # configured, no bridge
    ({}, "h9", "unconfigured"),  # a live bridge outside the pool
    ({"pool": None}, "h1", "unconfigured"),
    ({"recycling": {("h1", "claude-code"): "5"}}, "h1", "recycling"),
    ({"recycling": {("h1", "claude-code"): "4"}}, "h1", "free"),  # restarted since
    ({"busy_streams": frozenset({"agent:commands:house:h1"})}, "h1", "draining"),
])
def test_status(overrides, house, status):
    assert state(**overrides)().status(house, "claude-code", []) == status


def test_named_move_in_claims_a_free_house_and_does_not_pin_unasked():
    store = Store(alpha={})
    result = move_in(store, "alpha", "h1", LIVE)
    assert (result.house, result.changed) == ("h1", True)
    assert store.house("alpha") == "h1"
    (write,) = store.writes
    assert write["house_pinned"] is False and write["_changed_by"] == "bot:alpha"
    assert write["expected_fields"] == {"house": None}
    assert result.as_dict()["effective"].startswith("next turn")


def test_move_in_can_pin_and_never_drops_a_pin():
    store = Store(alpha={})
    moved = move_in(store, "alpha", None, LIVE, True)
    assert (moved.house, moved.changed, moved.pinned) == ("h1", True, True)
    again = move_in(store, "alpha", "h1", LIVE)
    assert (again.changed, again.pinned, again.pin_changed) == (False, True, False)
    assert len(store.writes) == 1 and store.get("alpha").house_pinned
    assert store.writes[0]["change_note"].endswith("pinned it")


def test_move_in_with_pin_pins_the_house_it_already_lives_in():
    store = Store(alpha={"house": "h1"})
    pinned = move_in(store, "alpha", None, LIVE, True)
    assert (pinned.house, pinned.changed, pinned.pin_changed) == ("h1", False, True)
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "alpha", "h2", LIVE, True)
    assert refused.value.code == "already_housed" and store.house("alpha") == "h1"


def test_pin_and_unpin_touch_only_the_callers_own_tenancy():
    store = Store(alpha={"house": "h1"}, beta={"house": "h2", "pinned": True})
    assert set_pin(store, "alpha", True).as_dict() == {
        "bot": "alpha", "house": "h1", "changed": False, "pinned": True, "pin_changed": True}
    assert store.writes[-1]["expected_fields"] == {"house": "h1", "house_pinned": False}
    assert store.writes[-1]["_changed_by"] == "bot:alpha"
    assert set_pin(store, "alpha", True).pin_changed is False and len(store.writes) == 1
    assert set_pin(store, "alpha", False).pinned is False
    assert store.house("alpha") == "h1" and store.get("beta").house_pinned


def test_pinning_without_a_house_says_how_to_get_one():
    store = Store(alpha={}, other={"backend": "codex", "house": "c1"})
    with pytest.raises(HouseMoveRefused) as refused:
        set_pin(store, "alpha", True)
    assert refused.value.code == "not_housed" and "pin=true" in str(refused.value)
    assert set_pin(store, "alpha", False).changed is False
    with pytest.raises(HouseMoveRefused) as unsupported:
        set_pin(store, "other", True)
    assert unsupported.value.code == "unsupported_harness" and store.writes == []


def test_occupied_house_is_refused_and_any_free_skips_it():
    store = Store(alpha={"house": "h1"}, beta={})
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "beta", "h1", LIVE)
    assert refused.value.code == "occupied"
    assert store.house("alpha") == "h1" and store.house("beta") is None
    assert move_in(store, "beta", None, LIVE).house == "h2"


@pytest.mark.parametrize("overrides,code", [
    ({"recycling": {("h1", "claude-code"): "5"}}, "recycling"),
    ({"busy_streams": frozenset({"agent:commands:house:h1"})}, "draining"),
    ({"leases": {"h2": {"claude-code": "7"}}}, "house_unavailable"),
])
def test_a_house_that_is_not_free_is_refused_and_skipped(overrides, code):
    store = Store(alpha={})
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "alpha", "h1", state(**overrides))
    assert refused.value.code == code and store.writes == []
    assert move_in(store, "alpha", None, state(**overrides)).house == "h2"


def test_only_configured_compatible_houses_are_claimable():
    store = Store(alpha={})
    for house, code in (("h9", "unconfigured"), ("c1", "incompatible"), ("h3", "house_unavailable")):
        with pytest.raises(HouseMoveRefused) as refused:
            move_in(store, "alpha", house, LIVE)
        assert refused.value.code == code
    with pytest.raises(HouseMoveRefused) as none:
        move_in(store, "alpha", None, state(pool=None))
    assert none.value.code == "no_pool" and store.writes == []
    # Any-free never picks the live but unconfigured h9.
    only_h9 = state(leases={"h9": {"claude-code": "1"}})
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "alpha", None, only_h9)
    assert refused.value.code == "no_free_house"


def test_no_free_house_keeps_the_caller_where_it_is():
    store = Store(alpha={"house": "h1", "pinned": True}, beta={"house": "h2"}, gamma={})
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "gamma", None, LIVE)
    assert refused.value.code == "no_free_house"
    assert store.writes == [] and store.house("gamma") is None


def test_with_no_free_house_the_longest_idle_one_is_released_for_a_retry():
    store = Store(alpha={"house": "h1"}, beta={"house": "h2"}, gamma={})
    store.worked("alpha", 10)
    store.worked("beta", 20)
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "gamma", None, LIVE)
    assert refused.value.code == "recycling"
    assert refused.value.extra == {"house": "h2", "recycle": ["h2"], "released": ["beta"]}
    assert (store.house("alpha"), store.house("beta"), store.house("gamma")) == ("h1", None, None)
    (write,) = store.writes
    assert write["_location_reason"] == "idle_evict"
    assert write["expected_fields"] == {"house": "h2", "house_pinned": False}


def test_a_named_house_is_released_only_when_every_tenant_is_idle():
    store = Store(alpha={"house": "h1"}, beta={"house": "h1"}, gamma={})
    store.worked("alpha", 10)
    store.worked("beta", 2)
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "gamma", "h1", LIVE)
    assert refused.value.code == "occupied" and store.writes == []
    with store.engine.begin() as conn:
        conn.execute(text("DELETE FROM turn_logs WHERE bot_id='beta'"))
    store.worked("beta", 6)
    with pytest.raises(HouseMoveRefused) as released:
        move_in(store, "gamma", "h1", LIVE)
    assert released.value.extra["released"] == ["alpha", "beta"]
    assert store.house("alpha") is None and store.house("beta") is None


@pytest.mark.parametrize("tenant,minutes,queued", [
    ({"pinned": True}, 60, False), ({}, 60, True), ({}, None, False), ({}, 4, False),
])
def test_a_pinned_waited_on_working_or_recent_tenant_keeps_its_house(tenant, minutes, queued):
    store = Store(alpha={"house": "h1", **tenant}, beta={"house": "h2", "pinned": True}, gamma={})
    store.worked("alpha", 90)
    store.worked("alpha", minutes, queued=queued)
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "gamma", None, LIVE)
    assert refused.value.code == "no_free_house" and store.writes == []


def test_a_private_tenant_or_a_draining_house_is_never_released():
    store = Store(shy={"house": "h1"}, beta={"house": "h2"}, gamma={})
    store.worked("shy", 60)
    store.worked("beta", 60)
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "gamma", None, state(busy_streams=frozenset({"agent:commands:house:h2"})))
    assert refused.value.code == "no_free_house" and store.writes == []


def test_already_housed_is_idempotent_or_keeps_its_house():
    store = Store(alpha={"house": "h1"})
    assert move_in(store, "alpha", "h1", LIVE).changed is False
    assert move_in(store, "alpha", None, LIVE).house == "h1"  # retry leaks nothing
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "alpha", "h2", LIVE)  # A->B: refused, A kept
    assert refused.value.code == "already_housed"
    assert store.writes == [] and store.house("alpha") == "h1"


@pytest.mark.parametrize("fields,backend", [
    ({"backend": "codex"}, "codex"),
    ({"bot_type": "chat", "backend": None}, "chat"),
])
def test_unsupported_runtimes_are_refused_both_ways(fields, backend):
    store = Store(bot=fields)
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "bot", "h1", LIVE)
    assert refused.value.code == "unsupported_harness" and refused.value.status_code == 403
    assert backend in str(refused.value)
    assert list_houses(store, "bot", LIVE, frozenset())["you"]["eligible"] is False
    store.set("bot", house="h1")  # a manual tenancy can't be self-released either
    with pytest.raises(HouseMoveRefused) as out:
        move_out(store, "bot")
    assert out.value.code == "unsupported_harness" and store.house("bot") == "h1"
    assert store.writes == []


def test_eligibility_is_the_runtime_not_the_name():
    store = Store(codex={"backend": "claude-code"})  # e.g. a GPT model on claude-code
    assert move_in(store, "codex", "h1", LIVE).house == "h1"


def test_invalid_house_and_unknown_bot():
    store = Store(alpha={})
    with pytest.raises(HouseMoveRefused) as bad:
        move_in(store, "alpha", "H 1!", LIVE)
    assert bad.value.code == "invalid_house"
    with pytest.raises(HouseMoveRefused) as missing:
        move_in(store, "ghost", "h1", LIVE)
    assert missing.value.status_code == 404


def test_move_out_releases_only_the_callers_house():
    store = Store(alpha={"house": "h1"}, beta={"house": "h1"})
    result = move_out(store, "alpha")
    assert (result.changed, result.vacated, result.vacated_empty) == (True, "h1", False)
    assert store.house("alpha") is None and store.house("beta") == "h1"
    assert store.writes[-1]["expected_fields"] == {"house": "h1", "house_pinned": False}
    last = move_out(store, "beta")
    assert (last.vacated, last.vacated_empty) == ("h1", True)
    assert move_out(store, "beta").changed is False  # idempotent in the mansion


def test_a_pinned_bot_may_leave_and_its_pin_goes_with_the_tenancy():
    store = Store(alpha={"house": "h1", "pinned": True}, beta={"house": "h2", "pinned": True})
    move_out(store, "alpha")
    assert store.get("alpha").house is None and not store.get("alpha").house_pinned
    assert store.writes[-1]["expected_fields"] == {"house": "h1", "house_pinned": True}
    assert store.get("beta").house_pinned  # nobody else's pin


def test_list_shows_status_tenants_and_masks_private_bots():
    store = Store(alpha={"house": "h1", "pinned": True}, beta={}, shy={"house": "h2"},
                  gone={"house": "h7"})
    listed = list_houses(store, "beta", LIVE, frozenset({"shy"}))
    assert listed["you"] == {"bot": "beta", "house": None, "eligible": True}
    by_id = {h["house"]: h for h in listed["houses"]}
    assert listed["pool_configured"] is True
    assert by_id["h1"] == {"house": "h1", "configured": True, "harness": "claude-code",
                           "live": ["claude-code"],
                           "tenants": [{"bot": "alpha", "pinned": True}], "status": "occupied"}
    assert by_id["h2"]["tenants"] == [{"bot": house_tenancy.PRIVATE_TENANT}]
    assert by_id["c1"]["status"] == "incompatible"  # a codex house
    assert by_id["h3"]["status"] == "down"  # configured, listed though not live
    assert (by_id["h9"]["configured"], by_id["h9"]["status"]) == (False, "unconfigured")
    assert by_id["h7"] == {"house": "h7", "configured": False, "harness": None, "live": [],
                           "tenants": [{"bot": "gone"}], "status": "occupied"}
    # A private caller sees itself.
    mine = {h["house"]: h for h in list_houses(store, "shy", LIVE, frozenset({"shy"}))["houses"]}
    assert mine["h2"]["tenants"] == [{"bot": "shy"}]


@pytest.fixture
def recycler(monkeypatch):
    """request_recycle against a Store's engine and a fake Redis."""
    from llm_bawt.utils import db

    client = FakeRedis(**{"agent:house:h1:lease:claude-code": "5"})
    client.xadd = lambda stream, fields: client.sets.append(("xadd", stream, None))
    monkeypatch.setattr(house_lease, "_publish", lambda config, action: action(client))
    holder = SimpleNamespace(store=None)
    monkeypatch.setattr(db, "get_shared_engine", lambda config: holder.store.engine)
    def reader():
        return read_house_state(client, [{"id": "h1", "harness": "claude-code"}])

    return SimpleNamespace(client=client, holder=holder, read=reader)


def test_recycle_request_marks_the_epoch_before_asking(recycler):
    recycler.holder.store = Store(alpha={})
    assert house_lease.request_recycle(None, "h1") == ["claude-code"]
    assert recycler.client.sets[0] == ("agent:house:h1:recycle:claude-code", "5",
                                       house_tenancy.RECYCLE_MARKER_TTL_S)
    assert recycler.client.sets[1][0] == "xadd"
    assert recycler.read().status("h1", "claude-code", []) == "recycling"
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(recycler.holder.store, "alpha", "h1", recycler.read)
    assert refused.value.code == "recycling"


def test_a_claim_between_release_and_recycle_cancels_the_recycle(recycler):
    # Release, a claim lands, then the releaser's recycle runs: it must not
    # restart the new tenant's house.
    store = recycler.holder.store = Store(alpha={"house": "h1"}, beta={})
    assert move_out(store, "alpha").vacated_empty is True
    assert move_in(store, "beta", "h1", recycler.read).house == "h1"
    assert house_lease.request_recycle(None, "h1") == []
    assert recycler.client.sets == []


def test_unverifiable_tenancy_skips_the_recycle(recycler, monkeypatch):
    from llm_bawt.utils import db

    def broken(config):
        raise RuntimeError("db down")

    monkeypatch.setattr(db, "get_shared_engine", broken)
    assert house_lease.request_recycle(None, "h1") == []
    assert recycler.client.sets == []


def test_tools_take_no_bot_argument():
    import inspect

    from llm_bawt.mcp_server.house_tools import self_house

    assert set(inspect.signature(self_house).parameters) == {"action", "house", "pin"}
    for fn in (move_in, move_out, set_pin, list_houses):
        # The route passes only the signed caller's slug.
        assert list(inspect.signature(fn).parameters)[:2] == ["store", "slug"]
    assert house_tenancy.SELF_MOVE_BACKENDS == {"claude-code"}


# ------------------------------------------------------------------ route


@pytest.fixture
def api(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_bawt.service.routes import houses as routes
    from llm_bawt.task_turn_context import TaskTurnContextError

    store = Store(alpha={}, beta={"house": "h1"})
    calls = []

    def open_turn(token):
        if not (token or "").startswith("turn:"):
            raise TaskTurnContextError("no trusted turn")
        return SimpleNamespace(bot_id=token.removeprefix("turn:"))

    monkeypatch.setattr(routes, "open_task_turn_context", open_turn)
    monkeypatch.setattr(routes, "_store", lambda: store)
    monkeypatch.setattr(routes, "_state", LIVE)
    monkeypatch.setattr(house_tenancy, "_private_bots", lambda store: frozenset())
    monkeypatch.setattr(routes, "get_service", lambda: ServiceStub(config="cfg"))
    monkeypatch.setattr(house_lease, "_refresh_bot",
                        lambda service, llm, slug: calls.append(("refresh", slug)))
    monkeypatch.setattr(house_lease, "request_recycle",
                        lambda config, house: calls.append(("recycle", house)))
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app)

    def call(method, path, bot=None, **kw):
        headers = {"X-LLM-Bawt-Task-Turn-Context": f"turn:{bot}"} if bot else {}
        return client.request(method, f"/v1/houses/self{path}", headers=headers, **kw)

    return SimpleNamespace(call=call, store=store, calls=calls, routes=routes)


def test_route_needs_a_signed_turn(api):
    for method, path in (("GET", ""), ("POST", "/move-in"), ("POST", "/move-out"), ("POST", "/pin")):
        response = api.call(method, path, json={})
        assert response.status_code == 403 and response.json()["detail"]["code"] == "unauthorized"
    assert api.store.writes == []


def test_route_moves_only_the_signed_caller(api):
    # The body can't name another bot: unknown keys are refused.
    assert api.call("POST", "/move-in", "alpha", json={"bot_id": "beta"}).status_code == 422
    refused = api.call("POST", "/move-in", "alpha", json={"house": "h1"})
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "occupied"
    moved = api.call("POST", "/move-in", "alpha", json={})
    assert moved.status_code == 200 and moved.json()["house"] == "h2"
    assert api.calls == [("refresh", "alpha")]  # failures publish nothing
    listed = api.call("GET", "", "alpha").json()
    assert listed["you"]["house"] == "h2"


def test_route_move_out_recycles_an_emptied_house(api):
    out = api.call("POST", "/move-out", "beta")
    assert out.status_code == 200 and out.json()["vacated"] == "h1"
    assert api.calls == [("refresh", "beta"), ("recycle", "h1")]
    again = api.call("POST", "/move-out", "beta").json()
    assert again["changed"] is False and len(api.calls) == 2


def test_route_refuses_when_redis_is_unreadable(api, monkeypatch):
    def down():
        raise ConnectionError("redis down")

    monkeypatch.setattr(api.routes, "_state", down)
    response = api.call("POST", "/move-in", "alpha", json={})
    assert response.status_code == 503 and response.json()["detail"]["code"] == "unavailable"
    assert api.store.writes == []


def test_list_and_move_in_carry_each_houses_preview_url_and_branch(api, monkeypatch):
    previews = {"h1": {"preview_host": "https://fixture-one.example", "preview": None},
                "h2": {"preview_host": "https://fixture-three.example",
                       "preview": {"up": True, "branch": "fixture/TASK-1", "commit": "abc"}}}
    monkeypatch.setattr(api.routes, "_previews",
                        lambda houses: {h: previews[h] for h in houses if h in previews})

    listed = {row["house"]: row for row in api.call("GET", "", "alpha").json()["houses"]}
    assert listed["h2"]["preview_host"] == "https://fixture-three.example"
    assert listed["h2"]["preview"]["branch"] == "fixture/TASK-1"
    assert listed["h1"]["preview"] is None
    moved = api.call("POST", "/move-in", "alpha", json={}).json()
    assert moved["house"] == "h2" and moved["preview_host"] == "https://fixture-three.example"


def test_an_unreadable_preview_still_lists_houses(api, monkeypatch):
    def down(_houses):
        raise RuntimeError("pool unreadable")

    monkeypatch.setattr(api.routes, "_previews", down)
    response = api.call("GET", "", "alpha")
    assert response.status_code == 200 and response.json()["houses"]


def _versions(started, epoch=None):
    import json as _json

    record = {"versions": {"started_at": started}}
    if epoch is not None:
        record["epoch"] = epoch
    return _json.dumps(record)


def test_a_house_started_before_the_mansion_is_stale():
    """TASK-3069: h2's bridge predates the mansion's restart onto new code."""
    client = FakeRedis(**{
        "agent:house:h1:lease:claude-code": "5", "agent:house:h2:lease:claude-code": "7",
        "agent:house:h3:lease:claude-code": "2",
        "agent:mansion:versions:claude-code": _versions("2026-12-12T00:54:26+00:00"),
        "agent:house:h1:versions:claude-code": _versions("2026-12-12T01:29:44+00:00", "5"),
        "agent:house:h2:versions:claude-code": _versions("2026-12-11T03:38:00+00:00", "7"),
        # A report from an older epoch says nothing about the bridge now holding h3.
        "agent:house:h3:versions:claude-code": _versions("2026-12-01T00:00:00+00:00", "1"),
    })
    got = read_house_state(client, [{"id": h, "harness": "claude-code"} for h in ("h1", "h2", "h3")])
    assert got.stale == {("h2", "claude-code")}
    assert got.status("h2", "claude-code", []) == "stale"
    assert got.status("h1", "claude-code", []) == "free"
    assert got.status("h2", "claude-code", [("beta", False)]) == "occupied"
    del client.values["agent:mansion:versions:claude-code"]
    assert read_house_state(client).stale == frozenset()  # unknown: routing unchanged


def test_move_in_never_lands_on_a_stale_house_and_asks_it_to_recycle():
    store = Store(alpha={})
    stale = state(stale=frozenset({("h1", "claude-code")}))
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "alpha", "h1", stale)
    assert refused.value.code == "stale" and refused.value.extra["recycle"] == ["h1"]
    assert move_in(store, "alpha", None, stale).house == "h2"
    only_stale = state(stale=frozenset({("h1", "claude-code"), ("h2", "claude-code")}))
    with pytest.raises(HouseMoveRefused) as none:
        move_in(Store(beta={}), "beta", None, only_stale)
    assert none.value.code == "no_free_house" and none.value.extra["recycle"] == ["h1", "h2"]


def test_route_recycles_the_stale_house_it_refused(api, monkeypatch):
    monkeypatch.setattr(api.routes, "_state", state(stale=frozenset({("h2", "claude-code")})))
    refused = api.call("POST", "/move-in", "alpha", json={"house": "h2"})
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "stale"
    assert api.calls == [("recycle", "h2")] and api.store.writes == []


def test_route_restarts_an_idle_house_and_never_names_who_left(api):
    api.store.worked("beta", 30)
    refused = api.call("POST", "/move-in", "alpha", json={"house": "h1"})
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "recycling"
    assert "beta" not in refused.text
    assert api.calls == [("refresh", "beta"), ("recycle", "h1")]
    assert api.store.house("beta") is None


# --------------------------------------------- carrying on in the house (TASK-3935)


@pytest.fixture
def follow_up(api, monkeypatch):
    """Whether the route's follow-up is queued, and what it was asked for."""
    from llm_bawt.delivery import house_continuation

    state = SimpleNamespace(asked=[], queued=True)

    def enqueue(dispatcher, context, house):
        state.asked.append((context.bot_id, house))
        return object() if state.queued else None

    monkeypatch.setattr(house_continuation, "enqueue", enqueue)
    return state


def test_a_move_queues_the_next_turn_and_says_this_one_ends(api, follow_up):
    moved = api.call("POST", "/move-in", "alpha", json={}).json()
    assert moved["house"] == "h2" and moved["end_turn"] is True
    assert "Stop now" in moved["effective"] and "h2" in moved["effective"]
    assert follow_up.asked == [("alpha", "h2")]


def test_no_follow_up_when_refused_unchanged_or_moving_out(api, follow_up):
    assert api.call("POST", "/move-in", "alpha", json={"house": "h1"}).status_code == 409
    same = api.call("POST", "/move-in", "beta", json={}).json()
    assert same["changed"] is False and "end_turn" not in same
    assert "end_turn" not in api.call("POST", "/move-out", "beta").json()
    assert follow_up.asked == []


def test_a_move_whose_follow_up_was_not_queued_never_ends_the_turn(api, follow_up):
    follow_up.queued = False
    moved = api.call("POST", "/move-in", "alpha", json={}).json()
    assert moved["changed"] is True and "end_turn" not in moved
    assert moved["effective"].startswith("next turn")


def test_a_pin_refreshes_the_bot_but_never_moves_it_or_ends_the_turn(api, follow_up):
    for method, path, body in (("POST", "/pin", {"pinned": True}),
                               ("POST", "/pin", {"pinned": False}),
                               ("POST", "/move-in", {"pin": True})):
        got = api.call(method, path, "beta", json=body).json()
        assert got["house"] == "h1" and got["pin_changed"] is True and "end_turn" not in got
    assert api.calls == [("refresh", "beta")] * 3 and follow_up.asked == []
    assert api.call("POST", "/pin", "beta", json={"pinned": True}).json()["changed"] is False
    assert len(api.calls) == 3  # already pinned: nothing written
    assert api.call("POST", "/pin", "alpha", json={"pinned": True}).status_code == 409
    assert api.call("POST", "/pin", "beta", json={"pinned": True, "bot": "x"}).status_code == 422


def test_with_computer_access_off_moving_in_and_pinning_change_nothing(api, follow_up):
    """TASK-5091: a locked turn runs in the workspace, so a house would do nothing."""
    api.store.computer_access(False)
    for bot, path, body in (("alpha", "/move-in", {}), ("alpha", "/move-in", {"house": "h2", "pin": True}),
                            ("beta", "/move-in", {"pin": True}), ("beta", "/pin", {"pinned": True})):
        refused = api.call("POST", path, bot, json=body)
        assert refused.status_code == 409
        assert refused.json()["detail"] == {"code": "computer_access_off",
                                            "message": house_tenancy.ACCESS_OFF_MESSAGE}
    assert api.store.writes == [] and api.calls == [] and follow_up.asked == []
    api.store.computer_access(True)
    assert api.call("POST", "/move-in", "alpha", json={}).json()["house"] == "h2"
    assert follow_up.asked == [("alpha", "h2")]


def test_a_tenant_keeps_its_house_with_access_off_and_can_unpin_and_leave(api):
    api.store.set("beta", house_pinned=True)
    api.store.computer_access(False)
    you = api.call("GET", "", "beta").json()["you"]
    assert (you["house"], you["pinned"], you["eligible"]) == ("h1", True, False)
    assert you["reason"] == house_tenancy.ACCESS_OFF_MESSAGE
    assert "h1" in you["note"] and "isn't used" in you["note"]
    assert "note" not in api.call("GET", "", "alpha").json()["you"]  # it has no house
    assert api.call("POST", "/pin", "beta", json={"pinned": False}).json()["pin_changed"] is True
    assert api.call("POST", "/move-out", "beta").json()["vacated"] == "h1"


def test_move_in_with_pin_still_carries_on_in_the_house(api, follow_up):
    moved = api.call("POST", "/move-in", "alpha", json={"pin": True}).json()
    assert moved["pinned"] is True and moved["end_turn"] is True
    assert follow_up.asked == [("alpha", "h2")]


@pytest.mark.anyio
async def test_the_tool_forwards_pins_and_refuses_misplaced_arguments(monkeypatch):
    import json

    from llm_bawt.mcp_server import house_tools

    sent = []

    async def forward(method, path, body, *, unknown):
        sent.append((path.rsplit("/", 1)[-1], body))
        return "{}"

    monkeypatch.setattr(house_tools, "_forward", forward)
    await house_tools.self_house("move_in", pin=True)
    await house_tools.self_house("pin")
    await house_tools.self_house("unpin")
    assert sent == [("move-in", {"pin": True}), ("pin", {"pinned": True}), ("pin", {"pinned": False})]
    for args in ({"action": "pin", "house": "h1"}, {"action": "move_out", "pin": True},
                 {"action": "unpin", "pin": True}):
        assert json.loads(await house_tools.self_house(**args))["error"] == "invalid_request"
    assert len(sent) == 3
