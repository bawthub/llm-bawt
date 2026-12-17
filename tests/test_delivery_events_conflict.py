"""TASK-2741: a second writer that agrees with the recorded evidence is quiet."""

import logging

from llm_bawt.delivery import events


class _Result:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class _Conn:
    """First INSERT wins; later ones conflict and read the stored body."""

    def __init__(self):
        self.stored = None

    def execute(self, clause, params):
        sql = str(clause)
        if "INSERT" in sql:
            if self.stored is None:
                import json

                self.stored = json.loads(params["body"])
                return _Result(1)
            return _Result(None)
        return _Result(self.stored)


def _record(conn, body):
    return events.record(conn, "d1", 1, events.EventKind.ACCEPTED, body)


def test_subset_body_is_quiet_and_real_conflict_warns(caplog):
    conn = _Conn()
    with caplog.at_level(logging.WARNING, logger=events.logger.name):
        assert _record(conn, {"generation": 1, "turn_id": "t1"}) is True
        assert _record(conn, {"turn_id": "t1"}) is False
        assert not caplog.records
        assert _record(conn, {"turn_id": "t2"}) is False
    assert len(caplog.records) == 1


def test_dispatcher_first_then_fence_with_generation_is_quiet(caplog):
    conn = _Conn()
    with caplog.at_level(logging.WARNING, logger=events.logger.name):
        assert _record(conn, {"turn_id": "t1"}) is True
        assert _record(conn, {"generation": 3, "turn_id": "t1"}) is False
        assert not caplog.records
        assert _record(conn, {"generation": 3, "turn_id": "t2"}) is False
    assert len(caplog.records) == 1


class _ClaimConn(_Conn):
    """Also applies the re-claim append UPDATE."""

    def execute(self, clause, params):
        import json

        if "UPDATE delivery_events" in str(clause):
            self.stored.setdefault("reclaims", []).extend(json.loads(params["item"]))
            return _Result(None)
        return super().execute(clause, params)


def test_reclaim_with_new_turn_is_appended_not_dropped(caplog):
    """TASK-3374: same attempt claimed again on a new turn keeps both claims."""
    conn = _ClaimConn()
    first = {"mode": "steer", "turn_id": "t1"}
    second = {"mode": "turn", "turn_id": "t2"}
    with caplog.at_level(logging.WARNING, logger=events.logger.name):
        assert events.record(conn, "d1", 1, events.EventKind.CLAIMED, first) is True
        assert events.record(conn, "d1", 1, events.EventKind.CLAIMED, second) is False
        assert events.record(conn, "d1", 1, events.EventKind.CLAIMED, second) is False
    assert not caplog.records
    assert conn.stored == {**first, "reclaims": [second]}
