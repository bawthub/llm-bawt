"""GPU voice guard: no ops job starts a Moshi container outside a GPU handoff (TASK-1171).

Starting or recreating BawtHub's Moshi STT/TTS while the GPU belongs to video
would put both models on one card. Only the GPU handoff controller may
dispatch such a job, with a :class:`GpuHandoffFence` it built, and the job
dispatches only while the handoff row still admits its idempotency key.

The predicate is deny-by-default on action: every action is gated unless its
:mod:`.actions` entry says it starts no container, so an action added later is
gated until it is classified.
"""
from __future__ import annotations

from . import actions
from .executor_types import ExecutorError
from .sequence import ACTION as SEQUENCE_ACTION
from .worker import target_selector

#: The product's own GPU voice services, by Compose identity.
GPU_VOICE_PROJECT = "bawthub"
GPU_VOICE_SERVICES = frozenset({"stt", "tts"})
STOP_ACTION = "stop"
#: Actions the worker resolves with :func:`target_selector`; every other
#: action names its target by literal Compose identity plus container_name.
SELECTOR_ACTIONS = frozenset({"start", "restart"})


class GpuGuardUnverifiable(Exception):
    """The target's Compose identity could not be read; the guard fails closed."""


def _gated(project, service) -> bool:
    return project == GPU_VOICE_PROJECT and service in GPU_VOICE_SERVICES


def _complete(identity) -> bool:
    return (isinstance(identity, tuple) and len(identity) == 2
            and all(isinstance(part, str) and part for part in identity))


def _inspect(executor, spec, args) -> tuple[str, str]:
    """The named container's live Compose identity. A container without both
    labels could still be a voice service, so a missing or partial identity
    refuses like an unreadable one."""
    try:
        identity = executor.target_compose_identity(spec, args)
    except ExecutorError as exc:
        raise GpuGuardUnverifiable(f"cannot read the target's Compose identity: {exc}") from exc
    if not _complete(identity):
        raise GpuGuardUnverifiable(f"the target container carries no complete Compose identity: {identity!r}")
    return identity


def gpu_voice_target(spec: dict, resolved_args: dict, executor, *, live: bool = False,
                     step_targets: list[dict] | None = None) -> str | None:
    """The gated voice service this spec would start or recreate, else None.

    ``live`` is the dispatch-time re-check: it also reads the labels of a
    literally named container, so a container renamed or relabelled after the
    job was created still gates. Raises :class:`GpuGuardUnverifiable` when the
    identity cannot be established.

    A sequence names no container itself: it is gated exactly when one of its
    steps is. ``step_targets`` are the steps' bound specs; a sequence without
    them refuses.
    """
    action = spec.get("action")
    if not actions.find(action).starts_container:
        return None
    if action == SEQUENCE_ACTION:
        if not step_targets:
            raise GpuGuardUnverifiable("a sequence's steps are not bound")
        for target in step_targets:
            if target.get("action") == SEQUENCE_ACTION:
                raise GpuGuardUnverifiable("a sequence cannot contain another sequence")
            service = gpu_voice_target(target, {}, executor, live=live)
            if service is not None:
                return service
        return None
    if action in SELECTOR_ACTIONS:
        identities = _selector_identities(spec, resolved_args, executor)
    else:
        literal = (spec.get("compose_project"), spec.get("compose_service"))
        if _complete(literal):
            identities = [literal]
            if live and spec.get("container_name"):
                identities.append(_inspect(executor, spec, resolved_args))
        elif spec.get("container_name"):
            # A partial literal identity proves nothing: read the container's.
            identities = [_inspect(executor, spec, resolved_args)]
        else:
            raise GpuGuardUnverifiable(f"{action!r} names no Compose identity or container")
    return _gated_service(identities)


def gpu_voice_stop_target(spec: dict, resolved_args: dict, executor) -> str | None:
    """The gated voice service this spec would stop, else None (TASK-1707).

    A stop frees VRAM, so :func:`gpu_voice_target` leaves it ungated, but only
    a GPU handoff can start the service again. A stop outside one strands the
    service down, so it is admitted under the same fence as the start that
    restores it. The worker resolves a stop's container like a start's.
    """
    if spec.get("action") != STOP_ACTION:
        return None
    return _gated_service(_selector_identities(spec, resolved_args, executor))


class NoReads:
    """Stands in for an executor where no Docker read may happen: a target is
    then resolved only from the spec itself (TASK-1169 S3b)."""

    @staticmethod
    def target_compose_identity(spec, args):
        raise ExecutorError("no Docker read is available here")


def handoff_only_service(spec: dict, resolved_args: dict) -> str | None:
    """The GPU voice service an operation starts, recreates or stops, proven
    from its spec alone, else None (TASK-1707). Only a GPU handoff can run such
    an operation, so an agent's ``ops_run`` or approval card never can. A target
    the spec cannot prove returns None; the creation guard still decides it."""
    try:
        return (gpu_voice_target(spec, resolved_args, NoReads())
                or gpu_voice_stop_target(spec, resolved_args, NoReads()))
    except GpuGuardUnverifiable:
        return None


def snapshot_handoff_only(snapshot: dict) -> str | None:
    """:func:`handoff_only_service` for a prepared snapshot: its recorded
    classification (read from Docker where needed) or its spec's proof."""
    return (snapshot.get("gpu_target") or snapshot.get("gpu_stop_target")
            or handoff_only_service(snapshot.get("spec") or {}, snapshot.get("resolved_args") or {}))


def _selector_identities(spec: dict, resolved_args: dict, executor) -> list[tuple[str, str]]:
    try:
        name, filters = target_selector(spec, resolved_args)
    except (KeyError, TypeError) as exc:
        raise GpuGuardUnverifiable(f"cannot resolve the target: {exc}") from exc
    if name is not None:
        return [_inspect(executor, spec, resolved_args)]
    # The worker selects exactly the containers carrying these labels.
    labels = dict(item.split("=", 1) for item in filters["label"])
    identity = (labels.get("com.docker.compose.project"), labels.get("com.docker.compose.service"))
    if not _complete(identity):
        raise GpuGuardUnverifiable(f"the target selector names no complete Compose identity: {identity!r}")
    return [identity]


def _gated_service(identities) -> str | None:
    for identity in identities:
        if _gated(*identity):
            return identity[1]
    return None

