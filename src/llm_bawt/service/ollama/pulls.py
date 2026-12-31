"""Ollama downloads the server owns (TASK-3733).

One asyncio task per access and model, independent of any browser request:
only :meth:`OllamaPulls.remove` cancels one. The records live in one global
runtime setting, written when a download starts, ends or is removed, so an app
restart sends the unfinished pulls again and Ollama resumes from the parts it
has. Every change goes to open windows as an ``ollama_pulls_changed`` event
carrying the whole (short) list.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import asdict, dataclass, fields
from typing import Any

from . import huggingface
from .bot_fit import disk_here
from .hf_import import NoSpace, import_lines, missing_bytes, require_space
from .library import LibraryNotFound, LibraryUnavailable, download_size
from .pull import OllamaCantFollow, OllamaPullFailed, pull_lines, readable_name
from ...providers.ollama import ACCESS_PATH_KEY, AGENT_ACCESS_PATH_KEY, OllamaAccessError, access_server

log = logging.getLogger(__name__)

EVENT_TYPE = "ollama_pulls_changed"
SETTING_KEY = "ollama_pulls"
RUNNING, DONE, FAILED = "running", "done", "failed"

#: Progress goes out at most this often, and only when the shown numbers moved.
PROGRESS_SECONDS = 1.0
KEEP_ENDED_MS = 7 * 24 * 3600 * 1000
KEEP_ENDED_COUNT = 20


@dataclass
class Pull:
    id: str
    access: str
    model: str
    context_length: int | None = None
    state: str = RUNNING
    error: str | None = None
    total: int | None = None
    completed: int = 0
    started_at: int = 0
    ended_at: int | None = None
    #: The person was told the disk looks full, so trying again goes ahead.
    space_checked: bool = False

    @property
    def percent(self) -> int:
        return min(100, int(self.completed * 100 / self.total)) if self.total else 0

    def view(self) -> dict[str, Any]:
        return {**asdict(self), "name": readable_name(self.model), "percent": self.percent}


def _now() -> int:
    return int(time.time() * 1000)


def _same_server(a: str, b: str) -> bool:
    """One Ollama server has a chat and an agent route; a download serves both."""
    return a == b or {a, b} <= {ACCESS_PATH_KEY, AGENT_ACCESS_PATH_KEY}


def _same_model(a: str, b: str) -> bool:
    """Ollama stores an untagged name as ``name:latest``."""
    return (a if ":" in a else f"{a}:latest") == (b if ":" in b else f"{b}:latest")


class Progress:
    """One number from Ollama's per-layer reports."""

    def __init__(self, expected: int | None) -> None:
        self._expected = expected or 0
        self._layers: dict[str, tuple[int, int]] = {}

    def add(self, line: dict[str, Any]) -> tuple[int, int] | None:
        """``(completed, total)`` over every layer, or None for a line without sizes."""
        digest, total = line.get("digest"), line.get("total")
        if not digest or not isinstance(total, int) or total <= 0:
            return None
        completed = line.get("completed")
        self._layers[str(digest)] = (min(completed, total) if isinstance(completed, int) else 0, total)
        done = sum(layer[0] for layer in self._layers.values())
        return done, max(self._expected, sum(layer[1] for layer in self._layers.values()))


class OllamaPulls:
    def __init__(self, service: Any, *, store: Any = None, transport: Any = None) -> None:
        self._service = service
        self._store = store
        self._transport = transport
        self._pulls: dict[str, Pull] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._save_lock = asyncio.Lock()
        self._as_of = _now()

    def snapshot(self) -> dict[str, Any]:
        return {"as_of": self._as_of, "pulls": [pull.view() for pull in self._pulls.values()]}

    async def start(self, access: str, model: str, context_length: int | None = None) -> dict[str, Any]:
        """Start the download, or join the one already running; returns the snapshot."""
        space_checked = False
        for pull in list(self._pulls.values()):
            if _same_server(pull.access, access) and _same_model(pull.model, model):
                if pull.state == RUNNING:
                    return self.snapshot()
                space_checked = pull.space_checked
                del self._pulls[pull.id]
        pull = Pull(id=uuid.uuid4().hex, access=access, model=model, context_length=context_length, started_at=_now(),
                    space_checked=space_checked)
        self._pulls[pull.id] = pull
        self._spawn(pull)
        await self._changed(save=True)
        return self.snapshot()

    async def remove(self, pull_id: str) -> dict[str, Any]:
        """Cancel a running download or clear an ended one; returns the snapshot."""
        if self._pulls.pop(pull_id, None) is not None:
            task = self._tasks.pop(pull_id, None)
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await self._changed(save=True)
        return self.snapshot()

    async def resume(self) -> None:
        """At startup: load the records and send the unfinished pulls again."""
        try:
            self._store = self._store or await asyncio.to_thread(self._open_store)
            rows = await asyncio.to_thread(self._store.get_value, "global", "*", SETTING_KEY)
        except Exception:  # noqa: BLE001 - downloads must not stop the app from starting
            log.warning("ollama downloads could not be loaded", exc_info=True)
            return
        known = {field.name for field in fields(Pull)}
        for row in rows if isinstance(rows, list) else []:
            try:
                pull = Pull(**{key: value for key, value in row.items() if key in known})
            except (TypeError, AttributeError):
                continue
            self._pulls[pull.id] = pull
            if pull.state == RUNNING:
                log.info("resuming ollama download %s on %s", pull.model, pull.access)
                self._spawn(pull)

    async def stop(self) -> None:
        """At shutdown: stop the requests but keep the records running, so they resume."""
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if tasks:
            await self._save()

    def _open_store(self) -> Any:
        from ...runtime_settings import RuntimeSettingsStore  # noqa: PLC0415

        return RuntimeSettingsStore(self._service.config)

    def _spawn(self, pull: Pull) -> None:
        task = asyncio.create_task(self._run(pull), name=f"ollama-pull-{pull.id}")
        self._tasks[pull.id] = task

        def finished(done: asyncio.Task) -> None:
            if self._tasks.get(pull.id) is done:
                del self._tasks[pull.id]

        task.add_done_callback(finished)

    async def _run(self, pull: Pull) -> None:
        try:
            await self._download(pull)
        except (OllamaPullFailed, OllamaAccessError, LibraryNotFound, LibraryUnavailable) as exc:
            pull.state, pull.error = FAILED, str(exc)
            pull.space_checked = pull.space_checked or isinstance(exc, NoSpace)
        except Exception:
            log.exception("ollama download %s failed", pull.model)
            pull.state, pull.error = FAILED, f"Couldn't download {readable_name(pull.model)}. The app log has the details."
        else:
            pull.state, pull.completed = DONE, pull.total or pull.completed
        pull.ended_at = _now()
        await self._changed(save=True)

    async def _source(self, pull: Pull, root: str, headers: dict[str, str]) -> tuple[int | None, AsyncGenerator[dict[str, Any], None]]:
        """The model's size, and the progress lines of whichever way gets it onto the server."""
        if huggingface.needs_import(pull.model):
            return await self._import(pull, root, headers)
        return await download_size(pull.model, transport=self._transport), self._pull_or_import(pull, root, headers)

    async def _pull_or_import(self, pull: Pull, root: str, headers: dict[str, str]) -> AsyncGenerator[dict[str, Any], None]:
        try:
            async with aclosing(pull_lines(root, headers, pull.model, transport=self._transport)) as lines:
                async for line in lines:
                    yield line
        except OllamaCantFollow:
            # Ollama keeps the parts it finished, so only the rest is sent.
            log.info("ollama can't pull %s by name; importing its files", pull.model)
            async with aclosing((await self._import(pull, root, headers))[1]) as lines:
                async for line in lines:
                    yield line

    async def _import(self, pull: Pull, root: str, headers: dict[str, str]) -> tuple[int, AsyncGenerator[dict[str, Any], None]]:
        via = {"transport": self._transport}
        plan = await huggingface.plan(pull.model, **via)
        if disk_here(root) and not pull.space_checked:
            require_space(await missing_bytes(root, headers, plan, **via))
        return plan.version.size, import_lines(root, headers, pull.model, plan, **via)

    async def _download(self, pull: Pull) -> None:
        root, headers = await asyncio.to_thread(access_server, self._service.config, pull.access)
        expected, lines = await self._source(pull, root, headers)
        progress = Progress(expected)
        shown: tuple[int, int] | None = None
        sent = 0.0
        # Closing the lines stops the transfer itself, so a cancel is over when this task is.
        async with aclosing(lines):
            async for line in lines:
                numbers = progress.add(line)
                if numbers is None:
                    continue
                pull.completed, pull.total = numbers
                view = (pull.percent, pull.completed // 100_000_000)
                finishing = pull.completed == pull.total
                if view != shown and (finishing or time.monotonic() - sent >= PROGRESS_SECONDS):
                    shown, sent = view, time.monotonic()
                    await self._changed()

    async def _changed(self, *, save: bool = False) -> None:
        self._prune()
        if save:
            await self._save()
        # Stamped with the snapshot it labels: windows drop an older one.
        self._as_of = max(self._as_of + 1, _now())
        subscriber = self._service._redis_subscriber
        if subscriber is None:
            return
        try:
            await subscriber.publish_global_config_event({"_type": EVENT_TYPE, **self.snapshot()})
        except Exception:  # noqa: BLE001 - windows re-read on resync
            log.warning("ollama download event failed", exc_info=True)

    async def _save(self) -> None:
        # The lock keeps an earlier list from landing after a later one.
        async with self._save_lock:
            rows = [asdict(pull) for pull in self._pulls.values()]
            try:
                self._store = self._store or await asyncio.to_thread(self._open_store)
                await asyncio.to_thread(self._store.set_value, "global", "*", SETTING_KEY, rows)
            except Exception:  # noqa: BLE001 - the download itself is unaffected
                log.warning("ollama downloads could not be saved", exc_info=True)

    def _prune(self) -> None:
        ended = sorted((pull for pull in self._pulls.values() if pull.state != RUNNING),
                       key=lambda pull: pull.ended_at or 0, reverse=True)
        cutoff = _now() - KEEP_ENDED_MS
        for index, pull in enumerate(ended):
            if index >= KEEP_ENDED_COUNT or (pull.ended_at or 0) < cutoff:
                del self._pulls[pull.id]
