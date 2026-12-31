"""TASK-2432: the per-turn assigned-cards block."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt import assigned_cards_notice as acn
from llm_bawt.prompts.synced_defaults import shipped_body
from llm_bawt.prompts.template_text import render_template

ASSIGNED_CARDS = shipped_body("agents.assigned_cards")


def row(n, status, bot="al", title="Do the thing", **extra):
    return {"shortId": f"TASK-{n}", "status": status, "agentBotId": bot, "title": title, **extra}


ROWS = [
    row(5, "QUEUED"),
    row(4, "REVIEW"),
    row(3, "WAITING", waitingOn="RELEASE"),
    row(2, "IN_PROGRESS"),
    row(1, "COMPLETED"),
    row(6, "WAITING", bot="vex"),
    row(7, "IN_PROGRESS", bot="vex"),
    row(8, "BLOCKED"),
    row(9, "QUEUED", archivedAt="2026-11-18T00:00:00Z"),
]


def test_card_lines_order_status_and_waiting_kind():
    assert acn.card_lines(ROWS, "al") == [
        "- TASK-2 IN_PROGRESS: Do the thing",
        "- TASK-3 WAITING RELEASE: Do the thing",
        "- TASK-8 BLOCKED: Do the thing",
        "- TASK-4 REVIEW: Do the thing",
        "- TASK-5 QUEUED: Do the thing",
    ]


def test_a_coordinator_sees_the_reviews_waiting_on_its_check():
    rows = [row(1, "REVIEW", bot="vex", coordinatorBotId="al"), row(2, "IN_PROGRESS", bot="vex", coordinatorBotId="al"),
            row(3, "REVIEW", bot="vex", coordinatorBotId="lead"), row(4, "NEEDS_USER")]
    cards, _ = acn.render(rows, "al", coordinator=False)
    assert cards.splitlines() == ["- TASK-4 NEEDS_USER: Do the thing",
                                  "- TASK-1 REVIEW, yours to check (done by vex): Do the thing"]


def test_card_lines_cap_and_title_trim():
    rows = [row(n, "QUEUED", title="x" * 200) for n in range(1, 20)]
    lines = acn.card_lines(rows, "al")
    assert len(lines) == acn.MAX_LINES + 1
    assert lines[-1] == f"- +{19 - acn.MAX_LINES} more"
    assert lines[0].endswith("…") and len(lines[0].split(": ", 1)[1]) == acn.TITLE_CHARS


def test_fleet_line():
    assert acn.fleet_line(ROWS, {"al": "idle", "vex": "reserved"}) == "al idle TASK-2 W1; vex reserved TASK-7 W1"
    waiting = [row(1, "WAITING", bot="worker")]
    assert acn.fleet_line(waiting, {"worker": "busy"}) == "worker busy — W1"
    assert acn.fleet_line(waiting, {}) == "worker unknown — W1"
    assert acn.fleet_line([], {}) == "no agent bots or open assigned cards"


def test_fleet_line_lists_idle_roster_bots_with_tags():
    """TASK-3037: an idle coder with no cards still shows; an untagged bot reads as untagged."""
    roster = {"al": frozenset({"coder"}), "idle-coder": frozenset({"coder"}),
              "plain": frozenset(), "lead": frozenset({"coordinator", "coder"})}
    line = acn.fleet_line(ROWS, {"al": "busy", "idle-coder": "idle"}, roster)
    assert line == ("al[coder] busy TASK-2 W1; idle-coder[coder] idle — W0; lead[coder,coordinator] unknown — W0; "
                    "plain[untagged] unknown — W0; vex unknown TASK-7 W1")


def test_fleet_line_shows_ops_jobs_and_never_idle_with_one():
    """TASK-3232: a bot running a gate isn't idle; its job, card and age show."""
    jobs = {"al": [{"operation": "bawthub.test-run", "state": "running", "age_seconds": 400, "task": "TASK-9"},
                   {"operation": "llm-bawt.restart-bridge", "state": "queued", "age_seconds": 30, "task": None}]}
    line = acn.fleet_line(ROWS, {"al": "idle", "vex": "idle"}, jobs=jobs)
    assert line == "al ops-job TASK-2 W1 job test-run TASK-9 6m, restart-bridge queued 0m; vex idle TASK-7 W1"
    assert acn.fleet_line(ROWS, {"al": "busy"}, jobs=jobs).startswith("al busy TASK-2 W1 job test-run")
    gate = {"op": [{"operation": "bawthub.test-run", "state": "running", "age_seconds": 61, "task": None}]}
    assert acn.fleet_line([], {"op": "idle"}, jobs=gate) == "op ops-job — W0 job test-run 1m"


def test_fleet_jobs_unreadable_is_empty():
    assert acn.fleet_jobs(object()) == {}


class _Conn:
    def __init__(self, profiles):
        self.profiles = profiles

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, _sql):
        return SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: self.profiles))


def test_fleet_roster_is_active_public_agent_bots(monkeypatch):
    from llm_bawt.bot_tags.facade import TagSnapshot

    tags = TagSnapshot(tags={
        "coder-a": frozenset({"coder"}), "untagged": frozenset(), "chatty": frozenset(),
        "secret": frozenset({"private", "coder"}), "retired": frozenset({"inactive", "coder"}),
    })
    profiles = [
        {"slug": "coder-a", "bot_type": None, "agent_backend": "claude-code"},
        {"slug": "untagged", "bot_type": "agent", "agent_backend": None},
        {"slug": "chatty", "bot_type": "chat", "agent_backend": None},
        {"slug": "secret", "bot_type": None, "agent_backend": "claude-code"},
        {"slug": "retired", "bot_type": None, "agent_backend": "claude-code"},
        {"slug": "brand-new", "bot_type": None, "agent_backend": "claude-code"},  # not in the snapshot
    ]
    monkeypatch.setattr("llm_bawt.bot_tags.facade.BotTags.snapshot", lambda _: tags)
    engine = SimpleNamespace(connect=lambda: _Conn(profiles))
    assert acn.fleet_roster(engine) == {"coder-a": frozenset({"coder"}), "untagged": frozenset()}


def test_fleet_roster_unreadable_is_empty(monkeypatch):
    def boom(_):
        raise RuntimeError("db down")
    monkeypatch.setattr("llm_bawt.bot_tags.facade.BotTags.snapshot", boom)
    assert acn.fleet_roster(object()) == {}


def test_render_default_body_coordinator_and_not():
    cards, fleet = acn.render(ROWS, "vex", coordinator=False)
    assert fleet == ""
    text = render_template(ASSIGNED_CARDS, {"cards": cards, "fleet": fleet})
    assert "- TASK-7 IN_PROGRESS" in text and "Fleet" not in text
    cards, fleet = acn.render([], "snark", coordinator=True)
    text = render_template(ASSIGNED_CARDS, {"cards": cards, "fleet": fleet})
    assert "- none\nFleet (bot[tags], live turn, IN_PROGRESS card, W=waiting, running ops job card age): no agent bots or open assigned cards\n" in text


@pytest.mark.parametrize("unavailable", [False, True])
def test_coordinator_reads_live_turns_for_visible_board_bots(stubs, monkeypatch, unavailable):
    from llm_bawt.bot_tags.facade import TagSnapshot
    from llm_bawt.delivery.turn_admission import TargetState

    rows = [row(12, "WAITING", bot="worker"), row(13, "QUEUED", bot="private-worker")]
    tags = TagSnapshot(tags={"worker": frozenset(), "private-worker": frozenset({"private"})})
    monkeypatch.setattr(acn, "board_rows", lambda: rows)
    monkeypatch.setattr(acn, "is_coordinator", lambda *_: True)
    monkeypatch.setattr("llm_bawt.bot_tags.facade.BotTags.snapshot", lambda _: tags)
    monkeypatch.setattr(acn, "render_block", lambda _bot, cards, fleet: cards + fleet)

    def peek(_engine, bots):
        assert bots == ["worker"]
        if unavailable:
            raise RuntimeError("turn log unavailable")
        return {"worker": TargetState(({"status": "streaming"},))}

    monkeypatch.setattr("llm_bawt.delivery.turn_admission.peek_targets", peek)
    out = acn.assigned_cards_notice(object(), bot_id="coordinator", session_id="s", decision=object())
    status = "unknown" if unavailable else "busy"
    assert out is not None and f"worker {status} — W1" in out
    assert "private-worker unknown — W0" in out


def test_own_card_after_many_others_is_kept():
    rows = [row(n, "QUEUED", bot="vex") for n in range(1, 61)] + [row(99, "QUEUED")]
    assert acn.card_lines(rows, "al") == ["- TASK-99 QUEUED: Do the thing"]


def test_other_open_statuses_trail():
    rows = [row(1, "BUG"), row(2, "REFINED"), row(3, "PLANNING"), row(4, "QUEUED"), row(5, "CANCELLED")]
    assert [line.split(":")[0] for line in acn.card_lines(rows, "al")] == [
        "- TASK-4 QUEUED", "- TASK-3 PLANNING", "- TASK-2 REFINED", "- TASK-1 BUG",
    ]


def test_board_request_has_no_row_limit(monkeypatch):
    seen = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"lanes": [{"rows": [row(1, "QUEUED")]}]}

    def get(url, params, auth, timeout):
        seen.update(params)
        return Resp()

    monkeypatch.setattr("httpx.get", get)
    monkeypatch.setattr("llm_bawt.bawthub_auth.service_auth", lambda: None)
    monkeypatch.setattr(acn, "_board_cache", None)
    assert acn.board_rows() == [row(1, "QUEUED")]
    assert "limit" not in seen and seen["updated"] == "all"
    seen.clear()
    assert acn.board_rows() and not seen  # cached
    assert acn.board_rows(fresh=True) and seen  # a caller acting on a card reads again


@pytest.fixture
def stubs(monkeypatch):
    calls = {}
    monkeypatch.setattr("llm_bawt.working_memory.policy.is_protected", lambda bot, engine: bot == "mira")
    monkeypatch.setattr(acn, "board_rows", lambda: ROWS)
    monkeypatch.setattr(acn, "is_coordinator", lambda engine, bot: False)
    def block(bot, cards, fleet):
        calls["rendered"] = calls.get("rendered", 0) + 1
        return f"BLOCK {cards}"
    monkeypatch.setattr(acn, "render_block", block)
    return calls


def test_notice_sends_block_every_turn(stubs):
    for _ in range(3):  # unchanged list, same session: still sent each turn
        out = acn.assigned_cards_notice(object(), bot_id="al", session_id="s", decision=SimpleNamespace(pin_turn_id="p"))
        now, block = out.split("\n", 1)
        assert now.startswith("[Now: ") and block.startswith("BLOCK - TASK-2 IN_PROGRESS")
    assert stubs["rendered"] == 3


def test_notice_clock_is_the_users(stubs):
    out = acn.assigned_cards_notice(object(), bot_id="al", session_id="s",
                                    decision=SimpleNamespace(pin_turn_id="p"), tz_name="Asia/Tokyo")
    assert " JST (" in out.split("\n", 1)[0]


@pytest.mark.parametrize("kwargs", [
    {"bot_id": "mira"}, {"eligible": False}, {"session_id": ""}, {"decision": None},
])
def test_notice_skips(stubs, kwargs):
    base = {"bot_id": "al", "session_id": "s", "decision": SimpleNamespace(pin_turn_id="p"), "eligible": True}
    assert acn.assigned_cards_notice(object(), **{**base, **kwargs}) is None
    assert "rendered" not in stubs


def test_notice_failure_is_swallowed(stubs, monkeypatch):
    def boom():
        raise RuntimeError("board down")
    monkeypatch.setattr(acn, "board_rows", boom)
    assert acn.assigned_cards_notice(object(), bot_id="al", session_id="s", decision=SimpleNamespace(pin_turn_id="p")) is None


def test_now_line_local_zone_and_utc():
    from datetime import datetime, timezone
    from llm_bawt.assigned_cards_notice import now_line

    now = datetime(2026, 12, 15, 2, 25, tzinfo=timezone.utc)
    assert now_line(now, "America/New_York") == "[Now: Mon Dec 14 2026 9:25 PM EST (02:25 UTC)]"


def test_now_line_falls_back_to_utc():
    from datetime import datetime, timezone
    from llm_bawt.assigned_cards_notice import now_line

    now = datetime(2026, 12, 15, 2, 25, tzinfo=timezone.utc)
    for name in ("", "UTC", "Not/AZone"):
        assert now_line(now, name) == "[Now: Tue Dec 15 2026 02:25 UTC]"


class _QueueConn:
    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, *_args, **_kwargs):
        return SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: self.rows))


def test_user_queue_line_counts_waiting_user_messages():
    """TASK-3257: a bot on a delivery turn sees the user is waiting."""
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)

    def row(message, seconds, author="operator", private=None):
        return {"message": message, "created_at": now - timedelta(seconds=seconds),
                "author_entity_id": author, "private": private, "session_id": None}

    rows = [row("first\n thing", 90), row("a secret", 60, private="yes"), row("not theirs", 50, author="visitor"),
            row("x" * 900, 40), row("third", 30), row("fourth", 20)]
    engine = SimpleNamespace(connect=lambda: _QueueConn(rows))
    line = acn.user_queue_line(engine, "coder-a")
    assert line.startswith("[User messages queued for you: 6, oldest ")
    assert "s." in line and line.endswith("]\n") and "first" not in line

    # TASK-4807: the turn's own user is quoted, up to three messages.
    said = acn.user_queue_line(engine, "coder-a", "operator").splitlines()[1:]
    assert [item.partition("ago: ")[2][:11] for item in said] == ["first thing", "x" * 11, "third"]
    assert len(said[1]) < 560

    empty = SimpleNamespace(connect=lambda: _QueueConn([]))
    assert acn.user_queue_line(empty, "coder-a") == ""

    def broken():
        raise RuntimeError("db down")

    assert acn.user_queue_line(SimpleNamespace(connect=broken), "coder-a") == ""


def test_a_message_bawthub_answers_itself_is_not_in_the_queue_line(monkeypatch):
    """TASK-5043: a small model answered it from this line, in place of its hello."""
    from datetime import datetime, timezone

    from llm_bawt.service import first_run

    def row(message, author="operator", session="chat"):
        return {"message": message, "created_at": datetime.now(timezone.utc), "author_entity_id": author,
                "private": None, "session_id": session}

    asked = []

    def ready(config, bot_id, user_id, message, *, session_id):
        asked.append((config, bot_id, user_id, session_id))
        return "ready" if message == "on my phone?" else None

    monkeypatch.setattr(first_run, "ready_reply", ready)

    def line(*rows):
        return acn.user_queue_line(SimpleNamespace(connect=lambda: _QueueConn(list(rows))), "coder-a", "operator", "cfg")

    assert line(row("on my phone?")) == ""
    assert asked == [("cfg", "coder-a", "operator", "chat")]
    both = line(row("on my phone?"), row("something else", session=None), row("on my phone?", author="visitor"))
    assert both.startswith("[User messages queued for you: 2, ") and "something else" in both and "phone" not in both


def test_turns_asking_together_share_one_board_request_and_its_failure(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    release, calls = threading.Event(), []

    def fetch(timeout):
        calls.append(timeout)
        release.wait(5)
        raise RuntimeError("board down")

    monkeypatch.setattr(acn, "_board_cache", None)
    monkeypatch.setattr(acn, "_fetch_board", fetch)
    with ThreadPoolExecutor(3) as pool:
        asks = [pool.submit(acn.board_rows) for _ in range(3)]
        time.sleep(0.1)
        release.set()
        assert [str(ask.exception(5)) for ask in asks] == ["board down"] * 3
    assert calls == [acn.BOARD_TIMEOUT_SECONDS]
    monkeypatch.setattr(acn, "_fetch_board", lambda timeout: ROWS)
    assert acn.board_rows() is ROWS  # a failure is not kept
