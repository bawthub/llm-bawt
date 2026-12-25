"""A restart waits for a live call to end instead of cutting into it (TASK-4244).

A call runs through the web app that relays its socket, the voice server and
the chat server. Before a job stops or replaces one of those, the reconciler
asks the web apps how many calls they carry: the count dev autoload already
waits on (``GET /api/health/live-calls``, answered only inside the container).
While one is live the job stays undispatched and says so; it runs by itself
when the call ends and fails plainly after ``LIMIT_SECONDS``. A count that
can't be read never holds a job.

``ignore_live_call: true`` skips the wait. Every operation that would wait
takes it, whatever its catalog schema, so no row needs an edit. It never
reaches the worker: the snapshot records it and the approval card shows it.
"""
from __future__ import annotations

import json
from typing import Any

from . import actions, container_remove, sequence
from .actions import IGNORE_LIVE_CALL
from .release_spec import RELEASE_ACTION
from .worker import target_selector

LIMIT_SECONDS = 30 * 60
WAITING = "waiting for a call to end"
GAVE_UP = (f"live_call: a call was still running after {LIMIT_SECONDS // 60} minutes; no action submitted. "
           f"Run it again after the call, or with {IGNORE_LIVE_CALL}=true to cut the call off")
CARD_LINE = "IGNORES LIVE CALLS: a call in progress will be cut off."

#: Compose services that relay call sockets, so each can count its own.
FRONTENDS = frozenset({"frontend", "frontend-prod"})
#: Every Compose service a live call runs through.
SERVICES = FRONTENDS | {"app", "backend", "voice-backend"}
#: These find their target already stopped.
_TARGET_IS_DOWN = frozenset({"start", container_remove.ACTION})
_TARGET_KEYS = ("compose_service", "compose_service_from_arg", "container_name", "container_name_from_arg")


def _service(name: str) -> str | None:
    """The call-carrying service a Compose service or container name means."""
    base, _, number = name.rpartition("-")
    name = base if base and number.isdigit() else name
    return next((s for s in sorted(SERVICES, key=len, reverse=True) if name == s or name.endswith(f"-{s}")), None)


def target_service(spec: dict, args: dict) -> str | None:
    """The call-carrying service this spec stops or replaces, else None."""
    if (spec["action"] in _TARGET_IS_DOWN or not actions.find(spec["action"]).touches_container
            or not any(key in spec for key in _TARGET_KEYS)):
        return None
    try:
        name = spec.get("compose_service") or target_selector(spec, args)[0] or args[spec["compose_service_from_arg"]]
    except KeyError:
        return None
    return _service(str(name))


def _accepts_override(spec: dict, args: dict) -> bool:
    # A release hands it to the deploy it starts; a sequence covers all its steps.
    return spec["action"] in (RELEASE_ACTION, sequence.ACTION) or target_service(spec, args) is not None


def split_override(spec: dict, args: Any, defaults_json: str) -> tuple[Any, bool]:
    """``(args for the schema, override)``. An operation that never waits keeps
    the argument, so its closed schema refuses it."""
    if not isinstance(args, dict) or IGNORE_LIVE_CALL not in args:
        return args, False
    rest = {key: value for key, value in args.items() if key != IGNORE_LIVE_CALL}
    if not _accepts_override(spec, {**json.loads(defaults_json or "{}"), **rest}):
        return args, False
    if type(args[IGNORE_LIVE_CALL]) is not bool:
        raise ValueError(f"{IGNORE_LIVE_CALL} must be true or false")
    return rest, args[IGNORE_LIVE_CALL]


def interrupts(snapshot: dict) -> set[str]:
    """The call-carrying services a job may not touch during a call."""
    if snapshot.get(IGNORE_LIVE_CALL):
        return set()
    if steps := sequence.snapshots(snapshot):
        return set().union(*(interrupts(step) for step in steps))
    service = target_service(snapshot["spec"], snapshot["resolved_args"])
    return {service} if service else set()


def call_live(executor, snapshot: dict) -> bool:
    services = interrupts(snapshot)
    if not services:
        return False
    # A web app carries only its own calls; the servers behind them carry all.
    return executor.live_calls(services if services <= FRONTENDS else FRONTENDS) > 0


def card_lines(snapshot: dict) -> list[str]:
    if snapshot.get(IGNORE_LIVE_CALL):
        return [CARD_LINE]
    return [f"Step {index}: {CARD_LINE}" for index, step in enumerate(sequence.snapshots(snapshot), 1)
            if step.get(IGNORE_LIVE_CALL)]


def advertise(summary: dict, command_script: str) -> dict:
    """The operation's agent summary, with the override where it applies."""
    schema = summary["args_schema"]
    props = schema.get("properties") or {}
    try:
        spec = json.loads(command_script)
        named = next((spec[k] for k in ("compose_service_from_arg", "container_name_from_arg") if k in spec), None)
        choices = [{named: value} for value in props.get(named, {}).get("enum", [])] if named else [{}]
        accepts = any(_accepts_override(spec, args) for args in choices)
    except (ValueError, TypeError, KeyError):
        return summary
    if not accepts:
        return summary
    extra = {"type": "boolean", "description": "Emergency only: don't wait for a live call to end; cut it off."}
    return {**summary, "args_schema": {**schema, "properties": {**props, IGNORE_LIVE_CALL: extra}}}
