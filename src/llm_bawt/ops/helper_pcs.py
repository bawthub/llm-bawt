"""The saved list of helper PCs: other computers that take this one's test runs (TASK-4948).

The row is what the person set; :func:`write_settings` copies that to
``helpers.json`` beside the job receipts, where every test worker reads it live
(:mod:`.test_host`). The ops service looks at each PC's Docker every few seconds
with :class:`HelperWatch` and stores only what changed: whether it answers, its
size and the runs on it. Each write wakes the app, which sends the list to open
pages.

A helper is not a Host access record: those give bots a login, and a helper
never does. Only its Docker is reachable, and only from here.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

from sqlalchemy import DateTime, MetaData, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlmodel import Session, select

from ..utils.commit_wake import notify_in_transaction
from . import job_protocol, test_host, test_run

logger = logging.getLogger(__name__)

SUITES = (test_host.FOCUSED, test_host.FULL)
MAX_NAME = 64
MIN_LIMIT_MB, MAX_LIMIT_MB = 2048, 1024 * 1024
#: How often the ops service looks. A PC that went away sends nothing.
WATCH_SECONDS = 5.0
#: Silent this many looks in a row before it counts as gone: one slow answer is not news.
MISSES = 3
#: "Only when idle" waits for this long without keyboard or mouse.
IDLE_SECONDS = 600


def _utcnow():
    return datetime.now(timezone.utc)


def _iso(value):
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()


class _Base(DeclarativeBase):
    #: Its own, not SQLModel's: only migration 0081 makes this table.
    metadata = MetaData()


class OpsHelperPc(_Base):
    __tablename__ = "ops_helper_pcs"
    id: Mapped[int] = mapped_column(primary_key=True)
    #: Names its folder and its ledger, so it never changes, whatever the PC is called.
    slug: Mapped[str] = mapped_column(String(32), unique=True)
    name: Mapped[str] = mapped_column(String(MAX_NAME), unique=True)
    enabled: Mapped[bool] = mapped_column(default=False)
    suites_json: Mapped[str] = mapped_column(Text, default='["focused"]')
    #: For all tests there together; None is everything but the system's share.
    memory_limit_mb: Mapped[int | None]
    only_when_idle: Mapped[bool] = mapped_column(default=False)
    #: Of the key only that PC has (:mod:`.helper_link`).
    key_sha256: Mapped[str] = mapped_column(String(64), unique=True)
    # What the ops service last saw.
    system: Mapped[str | None] = mapped_column(String(128))
    cpus: Mapped[int | None]
    memory_mb: Mapped[int | None]
    #: None until the first look.
    answering: Mapped[bool | None]
    answering_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    running_json: Mapped[str] = mapped_column(Text, default="[]")
    #: Someone used it in the last IDLE_SECONDS; None when it can't say.
    in_use: Mapped[bool | None]
    created_by: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    def to_api(self) -> dict:
        return {"id": self.id, "slug": self.slug, "name": self.name, "enabled": self.enabled,
                "suites": json.loads(self.suites_json), "memory_limit_mb": self.memory_limit_mb,
                "only_when_idle": self.only_when_idle, "in_use": self.in_use,
                "system": self.system, "cpus": self.cpus, "memory_mb": self.memory_mb,
                "answering": self.answering, "answering_since": _iso(self.answering_since)}


class HelperPcError(ValueError):
    pass


def receipt_root() -> Path:
    return Path(os.getenv("LLM_BAWT_OPS_RECEIPT_ROOT", "/var/lib/llm-bawt-ops"))


def _validate(fields: dict) -> dict:
    out = {}
    if "name" in fields:
        name = " ".join(fields["name"].split()) if isinstance(fields["name"], str) else ""
        if not 1 <= len(name) <= MAX_NAME or not name.isprintable():
            raise HelperPcError(f"Give the PC a name of up to {MAX_NAME} characters.")
        out["name"] = name
    if "enabled" in fields:
        if type(fields["enabled"]) is not bool:
            raise HelperPcError("enabled must be true or false")
        out["enabled"] = fields["enabled"]
    if "only_when_idle" in fields:
        if type(fields["only_when_idle"]) is not bool:
            raise HelperPcError("only_when_idle must be true or false")
        out["only_when_idle"] = fields["only_when_idle"]
    if "suites" in fields:
        suites = fields["suites"]
        if not isinstance(suites, list) or not suites or not set(suites) <= set(SUITES):
            raise HelperPcError("Choose at least one type of test. To pause all work, turn off New work.")
        out["suites_json"] = json.dumps([kind for kind in SUITES if kind in suites])
    if "memory_limit_mb" in fields:
        limit = fields["memory_limit_mb"]
        if limit is not None and (type(limit) is not int or not MIN_LIMIT_MB <= limit <= MAX_LIMIT_MB):
            raise HelperPcError(f"The memory limit must be at least {MIN_LIMIT_MB // 1024} GB.")
        out["memory_limit_mb"] = limit
    return out


def _slug(session: Session, name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:28].strip("-") or "helper"
    taken = set(session.exec(select(OpsHelperPc.slug)).all())
    return next(slug for n in range(1, 1000) if (slug := base if n == 1 else f"{base}-{n}") not in taken)


def write_settings(engine, root: Path | None = None) -> None:
    """Make ``helpers.json`` say what the rows say. The app and the ops service
    both call this, so the rows are read under the file's lock: the last writer
    always wrote the newest settings."""
    folder = (root or receipt_root()) / test_host.HELPERS_DIR
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(folder / ".lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with Session(engine) as session:
            rows = session.exec(select(OpsHelperPc).order_by(OpsHelperPc.id)).all()
        wanted = {"helpers": [
            {"slug": row.slug, "name": row.name, "enabled": row.enabled, "suites": json.loads(row.suites_json),
             **({"memory_mb": row.memory_limit_mb} if row.memory_limit_mb else {}),
             # Not knowing counts as in use: the person asked not to be disturbed.
             **({"in_use": True} if row.only_when_idle and row.in_use is not False else {})} for row in rows]}
        path = folder / test_host.SETTINGS
        try:
            if json.loads(path.read_text()) == wanted:
                return
        except (OSError, ValueError):
            pass
        job_protocol.atomic_json(path, wanted)


def _describe(job) -> dict:
    """What a page may show of a run: the same facts the jobs list shows everyone."""
    args, snapshot = json.loads(job.display_args_json or "{}"), json.loads(job.invocation_snapshot_json or "{}")
    return {"job_id": job.id, "repo": (snapshot.get("spec") or {}).get("repo"), "suite": args.get("suite"),
            "commit": args.get("commit"), "tests": args.get("tests") or [], "task": None,
            "started_at": _iso(job.started_at), "caller": {"turn_id": job.caller_turn_id}}


def list_helpers(engine) -> list[dict]:
    from .live_jobs import attach_caller_task
    from .models import OpsJob

    with Session(engine) as session:
        rows = session.exec(select(OpsHelperPc).order_by(OpsHelperPc.id)).all()
        ids = {job_id for row in rows for job_id in json.loads(row.running_json)}
        jobs = session.exec(select(OpsJob).where(OpsJob.id.in_(ids))).all() if ids else []
        runs = [_describe(job) for job in jobs]
        out = [(row.to_api(), json.loads(row.running_json)) for row in rows]
    for run in attach_caller_task(engine, runs):
        run["task"] = run.pop("caller").get("task")
    by_id = {run["job_id"]: run for run in runs}
    return [{**row, "running": [by_id[i] for i in running if i in by_id]} for row, running in out]


def _save(session: Session, row: OpsHelperPc | None = None) -> None:
    if row is not None:
        row.updated_at = _utcnow()
        session.add(row)
    notify_in_transaction(session.connection())
    session.commit()


def _require_free_name(session: Session, name: str, own_id: int | None = None) -> None:
    other = session.exec(select(OpsHelperPc).where(OpsHelperPc.name == name)).first()
    if other is not None and other.id != own_id:
        raise HelperPcError("Another helper PC already has that name.")


def slug_for_key(engine, key_sha256: str) -> str | None:
    with Session(engine) as session:
        return session.exec(select(OpsHelperPc.slug).where(OpsHelperPc.key_sha256 == key_sha256)).first()


def create_helper(engine, fields: dict, *, key_sha256: str, actor: str | None = None, root: Path | None = None) -> dict:
    """A new helper takes no work until the person turns it on."""
    if "name" not in fields or not set(fields) <= {"name", "suites", "memory_limit_mb", "only_when_idle"}:
        raise HelperPcError("a helper PC takes a name, and optionally suites, memory_limit_mb and only_when_idle")
    values = _validate(fields)
    with Session(engine) as session:
        _require_free_name(session, values["name"])
        row = OpsHelperPc(slug=_slug(session, values["name"]), created_by=actor, key_sha256=key_sha256, **values)
        _save(session, row)
        helper_id = row.id
    write_settings(engine, root)
    return next(row for row in list_helpers(engine) if row["id"] == helper_id)


def update_helper(engine, helper_id: int, fields: dict, *, root: Path | None = None) -> dict:
    if not fields or not set(fields) <= {"name", "enabled", "suites", "memory_limit_mb", "only_when_idle"}:
        raise HelperPcError("only name, enabled, suites, memory_limit_mb and only_when_idle can be changed")
    values = _validate(fields)
    with Session(engine) as session:
        row = session.get(OpsHelperPc, helper_id)
        if row is None:
            raise KeyError(helper_id)
        if "name" in values:
            _require_free_name(session, values["name"], helper_id)
        for key, value in values.items():
            setattr(row, key, value)
        _save(session, row)
    write_settings(engine, root)
    return next(row for row in list_helpers(engine) if row["id"] == helper_id)


def delete_helper(engine, helper_id: int, *, root: Path | None = None) -> bool:
    with Session(engine) as session:
        row = session.get(OpsHelperPc, helper_id)
        if row is None:
            return False
        session.delete(row)
        _save(session)
    write_settings(engine, root)
    return True


class HelperWatch:
    """Looks at every helper and stores what changed. One per ops service."""

    def __init__(self, engine, *, root: Path | None = None, connect=None, link=None):
        self.engine = engine
        self.link = link
        self.root = root or receipt_root()
        self.connect = connect or (lambda path: job_protocol.DockerAPI(test_host.PING_SECONDS, socket_path=path))
        self._missed: dict[str, int] = {}

    def _running(self, slug: str) -> list[str]:
        """Runs holding room there, from the ledger the workers keep here. Read
        only: the file is always replaced whole, so no lock is needed."""
        path = self.root / job_protocol.LOCKS_DIR / f"host-{slug}" / test_run.LEDGER_FILE
        try:
            units = json.loads(path.read_text())["units"].values()
            return sorted({unit["job"] for unit in units
                           if unit["granted"] and not test_run.job_finished(self.root, unit["job"])})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return []

    def look(self, row: OpsHelperPc) -> dict:
        """The seen values of ``row`` as they are now."""
        api = self.connect(str(self.root / test_host.HELPERS_DIR / row.slug / "docker.sock"))
        info = test_host._get(api, "/info")
        idle = self.link.idle(row.slug) if self.link else None
        seen = {"running_json": json.dumps(self._running(row.slug)),
                "in_use": None if idle is None else idle < IDLE_SECONDS}
        if info:
            self._missed.pop(row.slug, None)
            return {**seen, "answering": True, "system": (str(info.get("OperatingSystem") or "") or None),
                    "cpus": info.get("NCPU"), "memory_mb": (info.get("MemTotal") or 0) // (1024 * 1024) or None}
        self._missed[row.slug] = missed = self._missed.get(row.slug, 0) + 1
        return {**seen, "answering": False} if missed >= MISSES or row.answering is None else seen

    def tick(self) -> bool:
        """True when something changed."""
        with Session(self.engine) as session:
            rows = session.exec(select(OpsHelperPc)).all()
        if self.link:
            self.link.keep({row.slug: row.key_sha256 for row in rows})
        if rows or (self.root / test_host.HELPERS_DIR / test_host.SETTINGS).exists():
            write_settings(self.engine, self.root)  # Also after a restore of either one.
        changed = False
        for row in rows:
            seen = self.look(row)
            with Session(self.engine) as session:
                now = session.get(OpsHelperPc, row.id)
                if now is None or all(getattr(now, key) == value for key, value in seen.items()):
                    continue
                if seen.get("answering", now.answering) != now.answering:
                    now.answering_since = _utcnow()
                for key, value in seen.items():
                    setattr(now, key, value[:128] if key == "system" and value else value)
                _save(session, now)
                changed = True
        if changed:
            write_settings(self.engine, self.root)  # Whether someone is using a PC is in there too.
        return changed


def watch(engine_factory, stop: Event, link=None) -> None:
    """The ops service's thread. Its failures never touch the job pump."""
    watcher, failed = None, False
    while not stop.is_set():
        try:
            watcher = watcher or HelperWatch(engine_factory(), link=link)
            watcher.tick()
            failed = False
        except Exception:  # noqa: BLE001 - tried again on the next look
            if not failed:  # Once per outage, not every five seconds.
                logger.exception("helper PCs could not be checked; trying again")
            failed = True
        stop.wait(WATCH_SECONDS)
