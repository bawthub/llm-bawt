"""schedule_wakeup contracts (TASK-1719). No live app or production DB."""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet

from llm_bawt.integrations import notify
from llm_bawt.bot_access import BotAccessError
from llm_bawt.bot_access import service as service_codec
from llm_bawt.bot_access.service import SERVICE_HEADER, ServicePrincipal, open_service_capability
from llm_bawt.bot_tags import BehaviorTag
from llm_bawt.integrations.notify import RING_LIMITS
from llm_bawt.integrations.notify_store import Limits, NotifyStore
from llm_bawt.mcp_server import bot_access_identity, notify_tools, schedule_tools
from llm_bawt.service.scheduled_prompts.identity import CREATE_PURPOSE, create_invocation
from llm_bawt.service.scheduled_prompts.management import schedule_identifier
from tests.sqlite_support import fast_sqlite_engine
from tests.store_tables import create_store_tables

NOW = datetime(2026, 10, 29, 15, 0, tzinfo=timezone.utc)


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Tags:
    def __init__(self, known=("al", "byte", "mira"), private=("mira",), available=True):
        self.known_bots, self.private, self.available = frozenset(known), set(private), available

    def has(self, bot, tag):
        assert tag == BehaviorTag.PRIVATE
        return bot in self.private


@pytest.mark.parametrize("change", ["tool", "args", "purpose", "expired", "garbage"])
def test_service_proof_is_purpose_expiry_and_invocation_bound(monkeypatch, change):
    signer = Fernet(Fernet.generate_key())
    monkeypatch.setattr(service_codec, "_get_fernet", lambda: signer)
    name, arguments = "schedule", {"bot_id": "byte"}
    token = ServicePrincipal("byte", "owner").mint(name, arguments)
    assert open_service_capability(token, name, arguments).bot_id == "byte"
    if change == "tool":
        name = "other"
    elif change == "args":
        arguments = {"bot_id": "al"}
    elif change == "garbage":
        token = "not-a-proof"
    else:
        body = signer.decrypt(token.encode())
        if change == "purpose":
            token = signer.encrypt(json.dumps({**json.loads(body), "purpose": "task-turn"}).encode()).decode()
        else:
            token = signer.encrypt_at_time(body, int(time.time()) - 121).decode()
    with pytest.raises(BotAccessError, match="caller_unavailable"):
        open_service_capability(token, name, arguments)


class Response:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        return self._payload


@pytest.fixture
def rig(monkeypatch, tmp_path):
    signer = Fernet(Fernet.generate_key())
    monkeypatch.setattr(service_codec, "_get_fernet", lambda: signer)
    state = SimpleNamespace(caller=SimpleNamespace(bot_id="byte", user_id="owner"), tags=Tags(),
                            calls=[], schedules={})

    def trusted_caller():
        if isinstance(state.caller, Exception):
            raise state.caller
        return state.caller

    async def request(method, path, user, body=None, params=None, *, headers=None):
        state.calls.append((method, path, user, body, params))
        if method == "POST":
            caller = open_service_capability(headers[SERVICE_HEADER], CREATE_PURPOSE, create_invocation(user, body))
            assert caller.user_id == user
            identifier = schedule_identifier(user, body["idempotency_key"])
            row = {"id": identifier, "owner_user_id": user,
                   "creator_bot_id": caller.bot_id,
                   "bot_id": body["bot_id"], "name": body["name"],
                   "description": body["description"], "timing": body["timing"],
                   "for_user": body["for_user"], "ring": body["ring"],
                   "next_run_at": body["timing"].get("once_at", "2026-10-30T11:17:00Z"), "lifecycle": "active"}
            if row["id"] in state.schedules:
                return Response(409, {"detail": "Idempotency key already used for another request"})
            state.schedules[row["id"]] = row
            return Response(201, row)
        if method == "GET" and path == "/v1/prompt-schedules":
            bot = params["wakeup_bot_id"]
            assert "search" not in params
            return Response(200, {"schedules": [s for s in state.schedules.values()
                if s.get("creator_bot_id") and bot in {s["creator_bot_id"], s["bot_id"]}
                and s["lifecycle"] == params["lifecycle"]]})
        identifier = path.rsplit("/", 1)[-1]
        if identifier not in state.schedules:
            return Response(404, {"detail": "Schedule not found"})
        if method == "DELETE":
            state.schedules[identifier]["lifecycle"] = "cancelled"
        return Response(200, state.schedules[identifier])

    monkeypatch.setattr(bot_access_identity, "trusted_caller", trusted_caller)
    monkeypatch.setattr(schedule_tools, "BotTags", lambda: SimpleNamespace(snapshot=lambda: state.tags))
    monkeypatch.setattr(schedule_tools, "_request", request)
    monkeypatch.setattr(schedule_tools, "_now", lambda: NOW)
    state.zone = "America/New_York"
    monkeypatch.setattr(schedule_tools, "_user_zone", lambda user: state.zone)
    state.turn_task = None
    monkeypatch.setattr(schedule_tools, "current_turn_task", lambda: state.turn_task)
    state.asked, state.can_ring = "message-1", True
    state.notify = NotifyStore(create_store_tables(fast_sqlite_engine(tmp_path / "notify.db")))
    monkeypatch.setattr(schedule_tools, "_notify_store", lambda: state.notify)
    monkeypatch.setattr(schedule_tools, "_ring_asked", lambda bot, user: state.asked)

    async def can_ring(user):
        return state.can_ring

    monkeypatch.setattr(schedule_tools, "can_ring", can_ring)
    state.can_alert = True

    async def can_alert(config, user):
        assert user == "owner"
        return state.can_alert

    monkeypatch.setattr(notify, "can_alert", can_alert)
    state.owners = {}

    async def owner(task):
        return state.owners.get(task)

    monkeypatch.setattr(schedule_tools, "task_owner", owner)
    return state


def result(text):
    return json.loads(text)


async def wake(**kwargs):
    """A bot's own wake-up, unless the call says otherwise."""
    return await schedule_tools.schedule_wakeup(**{"for_user": False, **kwargs})


@pytest.mark.anyio
@pytest.mark.parametrize("caller", [None, BotAccessError("caller_unavailable"),
                                    SimpleNamespace(bot_id="byte", user_id="")])
async def test_unsigned_caller_is_refused_and_nothing_is_written(rig, caller):
    rig.caller = caller
    out = result(await wake(message="hi", in_minutes=5))
    assert out["error"] == "unauthorized" and rig.calls == []


@pytest.mark.anyio
async def test_create_uses_signed_owner_and_callback_defaults(rig):
    out = result(await wake(
        message="check the deploy", in_minutes=30, task_id="task-1713", idempotency_key="k1"))
    method, path, user, body, _ = [c for c in rig.calls if c[0] == "POST"][0]
    assert (method, path, user) == ("POST", "/v1/prompt-schedules", "owner")
    assert body["bot_id"] == "byte" and body["target_mode"] == "specific"
    assert body["timing"] == {"kind": "once", "once_at": "2026-10-29T15:30:00+00:00",
                              "timezone": "America/New_York"}
    assert (body["clear_context"], body["augment_memory"],
            body["missed_policy"]) == (True, False, "run_latest")
    # A wake-up missed by hours (outage, restart) still fires: the API max, not the 1h default.
    assert body["misfire_grace_seconds"] == 604800
    assert body["name"] == "check the deploy"
    assert body["description"] == "task_id=TASK-1713"
    assert body["task_id"] == "TASK-1713"
    assert body["prompt"].startswith("[Scheduled wake-up from byte, TASK-1713]\n\n")
    assert out["id"] in rig.schedules
    # TASK-1730: only invocation-bound signed caller proof sets the creator.
    assert rig.schedules[out["id"]]["creator_bot_id"] == "byte"


@pytest.mark.anyio
async def test_retry_with_same_key_returns_original_even_when_time_moved(rig, monkeypatch):
    first = result(await wake(message="a", in_minutes=5, idempotency_key="same"))
    monkeypatch.setattr(schedule_tools, "_now", lambda: NOW + timedelta(seconds=40))
    again = result(await wake(message="a", in_minutes=5, idempotency_key="same"))
    assert again["id"] == first["id"] and again["duplicate"] is True and len(rig.schedules) == 1
    rig.caller = SimpleNamespace(bot_id="al", user_id="owner")
    other = result(await wake(message="a", in_minutes=5, idempotency_key="same"))
    assert other["id"] != first["id"] and len(rig.schedules) == 2


@pytest.mark.anyio
@pytest.mark.parametrize("kwargs,timing,fires", [
    # No zone given: the user's own, for a one-time and a repeating reminder.
    ({"at": "2026-10-30T07:17"},
     {"kind": "once", "once_at": "2026-10-30T11:17:00+00:00", "timezone": "America/New_York"},
     "Friday, October 30, 2026 at 7:17 AM EDT"),
    ({"cron": "17 7 * * *"},
     {"kind": "cron", "cron_expression": "17 7 * * *", "timezone": "America/New_York"},
     "Friday, October 30, 2026 at 7:17 AM EDT"),
    # A named zone reads the time there; the answer is still in the user's words.
    ({"at": "2026-10-30T07:17", "timezone": "Europe/Paris"},
     {"kind": "once", "once_at": "2026-10-30T06:17:00+00:00", "timezone": "Europe/Paris"},
     "Friday, October 30, 2026 at 2:17 AM EDT"),
    ({"cron": "17 7 * * *", "timezone": "Europe/Paris"},
     {"kind": "cron", "cron_expression": "17 7 * * *", "timezone": "Europe/Paris"},
     "Friday, October 30, 2026 at 7:17 AM EDT"),
    # An explicit offset always wins.
    ({"at": "2026-10-30T07:17:00-04:00"},
     {"kind": "once", "once_at": "2026-10-30T07:17:00-04:00", "timezone": "America/New_York"},
     "Friday, October 30, 2026 at 7:17 AM EDT"),
    ({"at": "2026-10-30T07:17:00Z", "timezone": "America/New_York"},
     {"kind": "once", "once_at": "2026-10-30T07:17:00+00:00", "timezone": "America/New_York"},
     "Friday, October 30, 2026 at 3:17 AM EDT"),
])
async def test_times_are_the_users_and_said_back_in_words(rig, kwargs, timing, fires):
    out = result(await wake(message="a", **kwargs))
    assert rig.calls[0][3]["timing"] == timing
    assert out["fires"] == fires and "note" not in out
    listed = result(await schedule_tools.schedule_wakeup(action="list"))
    assert listed["wakeups"][0]["fires"] == fires


@pytest.mark.anyio
async def test_an_unknown_zone_is_said_never_read_as_utc(rig):
    rig.zone = None
    for kwargs in ({"at": "2026-10-30T07:17"}, {"cron": "17 7 * * *"}):
        out = result(await wake(message="a", **kwargs))
        assert out["error"] == "invalid_request" and "time zone is unknown" in out["message"]
    assert rig.calls == []
    # These need no zone; the result says the clock time still has to be checked.
    out = result(await wake(message="a", in_minutes=30))
    assert out["fires"].endswith("3:30 PM UTC") and "time zone is unknown" in out["note"]
    out = result(await wake(message="b", at="2026-10-30T07:17", timezone="Asia/Tokyo"))
    assert out["fires"] == "Friday, October 30, 2026 at 7:17 AM JST"


@pytest.mark.anyio
async def test_the_name_is_the_label_or_how_the_message_starts(rig):
    for kwargs in ({"message": "a", "label": " Call mom "}, {"message": "Water the plants\non the porch"},
                   {"message": "word " * 40}):
        await wake(in_minutes=5, **kwargs)
    names = [c[3]["name"] for c in rig.calls if c[0] == "POST"]
    assert names[:2] == ["Call mom", "Water the plants on the porch"]
    assert len(names[2]) <= 60 and names[2].endswith("word…")


@pytest.mark.anyio
@pytest.mark.parametrize("kwargs,needle", [
    ({"message": " "}, "message"),
    ({"message": "a"}, "exactly one"),
    ({"message": "a", "in_minutes": 5, "cron": "* * * * *"}, "exactly one"),
    ({"message": "a", "at": "2026-10-29T10:59"}, "already past. It is now Thursday, October 29, 2026 at 11:00 AM EDT"),
    ({"message": "a", "at": "2027-03-14T02:30"}, "does not exist"),
    ({"message": "a", "at": "2026-10-30T07:17", "timezone": "Nope"}, "unknown timezone 'Nope'"),
    # Everything missing is named at once.
    ({}, "message is required: the text you'll be told when it fires; also give exactly one of at"),
    ({"message": "a", "at": "tomorrow"}, "ISO"),
    ({"message": "a", "in_minutes": 5, "task_id": "1713"}, "TASK-"),
])
async def test_invalid_create_writes_nothing(rig, kwargs, needle):
    out = result(await wake(**kwargs))
    assert out["error"] == "invalid_request" and needle in out["message"] and rig.calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("target,tags,needle", [
    ("mira", Tags(), "'mira' is unknown or private;"),
    ("ghost", Tags(), "'ghost' is unknown or private;"),
    ("al", Tags(available=False), "unavailable"),
])
async def test_other_targets_are_checked(rig, target, tags, needle):
    rig.tags = tags
    out = result(await wake(message="a", in_minutes=5, target_bot_id=target))
    assert out["error"] == "refused" and needle in out["message"] and rig.calls == []


@pytest.mark.anyio
async def test_private_bot_may_schedule_itself(rig):
    rig.caller = SimpleNamespace(bot_id="mira", user_id="owner")
    out = result(await wake(message="a", in_minutes=5))
    assert out["bot_id"] == "mira"


@pytest.mark.anyio
async def test_list_and_cancel_see_only_own_or_targeting_wakeups(rig):
    def hand(identifier, name, bot):
        rig.schedules[identifier] = {"id": identifier, "owner_user_id": "owner", "bot_id": bot,
                                     "name": name, "lifecycle": "active"}

    hand("hand", "Morning digest", "byte")
    # The user renamed hand-made schedules to look like wake-ups (names are
    # editable, ids are derived): a claimed name is not provenance.
    hand("forged-own", "wakeup:byte:0123456789abcdef:x", "al")
    hand("forged-target", "wakeup:snark:0123456789abcdef:x", "byte")
    rig.caller = SimpleNamespace(bot_id="al", user_id="owner")
    al_own = result(await wake(message="a", in_minutes=5))["id"]
    rig.caller = SimpleNamespace(bot_id="snark", user_id="owner")
    for_me = result(await wake(message="a", in_minutes=5, target_bot_id="byte"))["id"]
    rig.caller = SimpleNamespace(bot_id="byte", user_id="owner")
    mine = result(await wake(message="a", in_minutes=5, target_bot_id="al"))["id"]
    rig.schedules[mine]["name"] = "A completely renamed real wake-up"
    listed = result(await schedule_tools.schedule_wakeup(action="list"))
    assert sorted(w["id"] for w in listed["wakeups"]) == sorted([for_me, mine])

    for blocked in ("hand", "forged-own", "forged-target", al_own):
        out = result(await schedule_tools.schedule_wakeup(action="cancel", schedule_id=blocked))
        assert out["error"] == "forbidden" and rig.schedules[blocked]["lifecycle"] == "active"
    # The creator is persisted at create (TASK-1790): renaming a real wake-up
    # moves it to no other creator, and its original creator keeps it.
    rig.schedules[mine]["name"] = rig.schedules[mine]["name"].replace("wakeup:byte:", "wakeup:snark:")
    rig.caller = SimpleNamespace(bot_id="snark", user_id="owner")
    assert result(await schedule_tools.schedule_wakeup(action="cancel", schedule_id=mine))["error"] == "forbidden"
    rig.caller = SimpleNamespace(bot_id="byte", user_id="owner")
    out = result(await schedule_tools.schedule_wakeup(action="cancel", schedule_id=mine))
    assert out["lifecycle"] == "cancelled"
    missing = result(await schedule_tools.schedule_wakeup(action="cancel", schedule_id="nope"))
    assert missing["error"] == "rejected" and missing["status_code"] == 404


@pytest.mark.anyio
async def test_app_rejection_and_outage_are_reported(rig, monkeypatch):
    async def rejected(*args, **kwargs):
        return Response(422, {"detail": "Use a valid IANA timezone"})

    monkeypatch.setattr(schedule_tools, "_request", rejected)
    out = result(await wake(message="a", cron="* * * * *", timezone="Asia/Tokyo"))
    assert out == {"error": "rejected", "message": "Use a valid IANA timezone", "status_code": 422}

    async def down(*args, **kwargs):
        raise OSError("down")

    monkeypatch.setattr(schedule_tools, "_request", down)
    out = result(await wake(message="a", in_minutes=5))
    assert out["error"] == "unavailable" and "unknown" in out["message"]


@pytest.mark.anyio
async def test_untagged_wakeup_inherits_the_current_turn_task(rig):
    """TASK-2056: so a stale one can skip itself when it fires."""
    rig.turn_task = "TASK-2056"
    await wake(message="check review", in_minutes=30)
    body = [c for c in rig.calls if c[0] == "POST"][-1][3]
    assert body["task_id"] == "TASK-2056"
    assert body["prompt"].startswith("[Scheduled wake-up from byte, TASK-2056]")
    # An explicit task wins over the turn's.
    await wake(message="other", in_minutes=31, task_id="TASK-1")
    assert [c for c in rig.calls if c[0] == "POST"][-1][3]["task_id"] == "TASK-1"


@pytest.mark.anyio
async def test_an_associated_turn_cuid_resolves_to_its_short_id(rig, monkeypatch):
    """Associations stamp the canonical cuid; the wake-up stores TASK-N."""
    from llm_bawt.mcp_server import task_api

    async def fake_get(path):
        return {"shortId": "TASK-2070"} if path == "/tasks/cmw492nry00gx0mp8d9kvwglt" else None

    monkeypatch.setattr(task_api, "api_get", fake_get)
    rig.turn_task = "cmw492nry00gx0mp8d9kvwglt"
    await wake(message="check", in_minutes=30)
    assert [c for c in rig.calls if c[0] == "POST"][-1][3]["task_id"] == "TASK-2070"


@pytest.mark.anyio
async def test_an_unknown_cuid_leaves_the_wakeup_untagged(rig, monkeypatch):
    from llm_bawt.mcp_server import task_api

    async def fake_get(path):
        raise RuntimeError("404")

    monkeypatch.setattr(task_api, "api_get", fake_get)
    rig.turn_task = "cmwunknown"
    await wake(message="check", in_minutes=30)
    assert [c for c in rig.calls if c[0] == "POST"][-1][3]["task_id"] is None


@pytest.mark.anyio
async def test_no_current_turn_task_leaves_the_wakeup_untagged(rig):
    await wake(message="ping", in_minutes=5)
    assert [c for c in rig.calls if c[0] == "POST"][-1][3]["task_id"] is None


def test_current_turn_task_fails_closed_without_a_turn():
    assert schedule_tools.current_turn_task() is None


@pytest.mark.anyio
@pytest.mark.parametrize("creator", [None, "al"])
async def test_duplicate_shortcut_refuses_unsigned_or_other_creator_row(rig, creator):
    import hashlib
    from llm_bawt.service.scheduled_prompts.management import wakeup_create_key

    nonce = hashlib.sha256(b"predictable").hexdigest()[:16]
    identifier = schedule_identifier("owner", wakeup_create_key("byte", nonce))
    rig.schedules[identifier] = {"id": identifier, "creator_bot_id": creator, "bot_id": "byte",
                                 "name": f"wakeup:byte:{nonce}:forged", "lifecycle": "active"}
    out = result(await wake(message="real", in_minutes=5, idempotency_key="predictable"))
    assert out["error"] == "rejected" and out["status_code"] == 409
    assert not any(c[0] == "POST" for c in rig.calls)
    assert rig.schedules[identifier]["creator_bot_id"] == creator


@pytest.mark.anyio
async def test_wakeup_records_the_task_owner_at_creation(rig):
    rig.owners = {"TASK-5": "caid"}
    await wake(message="check gate", in_minutes=10, task_id="TASK-5")
    body = [c for c in rig.calls if c[0] == "POST"][-1][3]
    assert body["task_owner_bot_id"] == "caid"
    await wake(message="ping", in_minutes=11)
    assert [c for c in rig.calls if c[0] == "POST"][-1][3]["task_owner_bot_id"] is None


@pytest.mark.anyio
async def test_a_create_must_say_who_the_wakeup_is_for(rig):
    out = result(await schedule_tools.schedule_wakeup(message="a", in_minutes=5))
    assert out["error"] == "invalid_request" and out["message"].startswith("for_user is required")
    out = result(await schedule_tools.schedule_wakeup())
    assert "message is required" in out["message"] and "for_user is required" in out["message"]
    assert rig.calls == []


@pytest.mark.anyio
async def test_a_reminder_the_user_asked_for_is_stored_as_theirs(rig):
    """TASK-4087: it isn't about the work this turn happens to be on."""
    rig.turn_task = "TASK-2056"
    out = result(await wake(message="Call the vet", in_minutes=30, for_user=True))
    assert out["error"] == "invalid_request" and "label is required" in out["message"] and rig.calls == []
    await wake(message="Call the vet", in_minutes=30, for_user=True, label="Call the vet")
    body = [c for c in rig.calls if c[0] == "POST"][-1][3]
    assert body["for_user"] is True and body["task_id"] is None
    assert body["prompt"].startswith("[Reminder the user asked byte for") and body["prompt"].endswith("\n\nCall the vet")
    await wake(message="check CI", in_minutes=30)
    assert [c for c in rig.calls if c[0] == "POST"][-1][3]["for_user"] is False


CALL = {"message": "They want to talk about the move", "in_minutes": 30, "for_user": True, "label": "Call about the move",
        "ring": True}


@pytest.mark.anyio
async def test_call_me_later_rings_when_it_fires(rig):
    """TASK-4242."""
    out = result(await wake(**CALL))
    body = [c for c in rig.calls if c[0] == "POST"][-1][3]
    assert body["ring"] is True and body["for_user"] is True and out["rings"] is True
    assert "the fires time" in out["ring_note"] and out["fires"]
    own = result(await wake(message="a", in_minutes=5))
    listed = result(await schedule_tools.schedule_wakeup(action="list"))["wakeups"]
    assert {w["id"]: (w["for_user"], w["ring"]) for w in listed} == {out["id"]: (True, True), own["id"]: (False, False)}
    assert body["prompt"].startswith("[Call the user asked byte for: their phone rings")
    rig.can_ring, rig.asked = False, "message-2"
    out = result(await wake(**CALL))
    assert out["rings"] is False and "normal notification" in out["ring_note"]


@pytest.mark.anyio
async def test_with_no_phone_the_bot_is_told_where_the_alert_will_show(rig):
    """TASK-5070: it promised a phone alert that could never arrive."""
    for reach in (True, None):  # a phone is connected, or nobody could check
        rig.can_alert = reach
        assert "phone_note" not in result(await wake(message="check the price", in_minutes=5))
    rig.can_alert = False
    note = result(await wake(message="check the price", in_minutes=5, target_bot_id="al"))["phone_note"]
    assert "message in al's chat, and offer once" in note and "/settings/phone-app" in note
    note = result(await wake(message="stretch", label="stretch", in_minutes=5, for_user=True))["phone_note"]
    assert "message in byte's chat and under the bell" in note
    rig.can_ring = False
    out = result(await wake(**CALL))
    assert out["rings"] is False and out["phone_note"] and "normal notification" not in out["ring_note"]


@pytest.mark.anyio
async def test_a_bot_nobody_asked_cannot_schedule_a_call(rig):
    out = result(await wake(**{**CALL, "for_user": False}))
    assert out["error"] == "invalid_request" and "ring needs for_user=true" in out["message"]
    out = result(await wake(**{**CALL, "in_minutes": None, "cron": "0 9 * * *"}))
    assert out["error"] == "invalid_request" and "can't repeat" in out["message"]
    rig.asked = None
    out = result(await wake(**CALL))
    assert out["error"] == "refused" and "only the user can ask" in out["message"]
    assert rig.calls == []


@pytest.mark.anyio
async def test_one_message_is_one_call_now_or_later(rig):
    ring = ("byte", "high", "now", notify_tools.ring_key("message-1"), RING_LIMITS)
    assert "error" not in result(await wake(**CALL))
    assert rig.notify.admit(*ring)[1] == "suppressed:dedupe"
    out = result(await wake(**CALL))
    assert out["error"] == "refused" and "already has its call" in out["message"]
    assert len(rig.schedules) == 1
    # A call set for later reached no phone, so it leaves the ordinary limits alone.
    assert rig.notify.admit("byte", "normal", "done", None, Limits(600, 1, 3600))[1] == "sending"


@pytest.mark.anyio
@pytest.mark.parametrize("failure, taken", [(422, False), (500, True), ("lost", True)])
async def test_a_call_that_was_not_set_gives_the_message_back(rig, monkeypatch, failure, taken):
    async def request(*args, **kwargs):
        if failure == "lost":
            raise OSError("gone")
        return Response(failure, {"detail": "no"})

    working = schedule_tools._request
    monkeypatch.setattr(schedule_tools, "_request", request)
    assert "error" in result(await wake(**CALL))
    monkeypatch.setattr(schedule_tools, "_request", working)
    assert ("error" in result(await wake(**CALL))) is taken
