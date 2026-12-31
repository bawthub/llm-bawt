"""Stands in for the Claude or Codex program, which runs in the workspace instead.

The bridge starts this with the program's own arguments. It passes them on and carries
input, output, signals and the exit code, so the bridge keeps talking to "the CLI".
The bridge says what may cross: only the variables named in ``BAWT_WORKSPACE_ENV``.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .link import CHUNK, ENDED, ERRORS, HUB_SOCKET, INPUT, OUTPUT, SESSION, SIGNAL, START, receive, send

PROGRAM = "BAWT_WORKSPACE_PROGRAM"
SESSION_KEY = "BAWT_WORKSPACE_KEY"
PASSED = "BAWT_WORKSPACE_ENV"
#: A session file on this side, and where in the user's home it goes first.
SESSION_FROM = "BAWT_WORKSPACE_SESSION_FROM"
SESSION_TO = "BAWT_WORKSPACE_SESSION_TO"

#: Any user can read a program's arguments, so these go over as files instead.
#: The second name is the option that takes a file.
_AS_FILES = {
    "--system-prompt": "--system-prompt-file",
    "--append-system-prompt": "--append-system-prompt-file",
    "--mcp-config": "--mcp-config",
    "--settings": "--settings",
}
#: These hold either the settings or the path of a file on this side.
_MAY_BE_PATHS = {"--mcp-config", "--settings"}
#: The exit code for "the workspace isn't there".
UNAVAILABLE = 75


def private_arguments(argv: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """``argv`` with private values moved to files, named ``{file:NAME}`` in their place."""
    out: list[str] = []
    files: dict[str, str] = {}
    rest = iter(argv)
    for arg in rest:
        option, joined, value = arg.partition("=")
        if option not in _AS_FILES:
            out.append(arg)
            continue
        if not joined:
            value = next(rest, "")
        if option in _MAY_BE_PATHS and value and not value.lstrip().startswith("{"):
            value = Path(value).read_text()
        name = f"{len(files)}{option.replace('--', '-')}"
        files[name] = value
        out += [_AS_FILES[option], f"{{file:{name}}}"]
    return out, files


def start_message(argv: Sequence[str], environ: Mapping[str, str]) -> dict[str, Any]:
    arguments, files = private_arguments(argv)
    names = [name for name in environ.get(PASSED, "").split(",") if name]
    return {
        "program": environ[PROGRAM],
        "key": environ[SESSION_KEY],
        "argv": arguments,
        "files": files,
        "env": {name: environ[name] for name in names if name in environ},
        "session": environ.get(SESSION_TO) if environ.get(SESSION_FROM) else None,
    }


async def _run(argv: Sequence[str], socket: Path) -> int:
    try:
        reader, writer = await asyncio.open_unix_connection(str(socket))
    except OSError:
        print("The bots' workspace isn't running.", file=sys.stderr)
        return UNAVAILABLE
    loop = asyncio.get_running_loop()
    # One writer at a time: input and signals share the connection.
    turn = asyncio.Lock()

    async def pass_on(kind: bytes, payload: bytes) -> None:
        async with turn:
            await send(writer, kind, payload)

    tasks: set[asyncio.Task[None]] = set()

    def on_signal(number: int) -> None:
        task = loop.create_task(pass_on(SIGNAL, str(number).encode()))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def pass_input() -> None:
        stdin = asyncio.StreamReader(limit=CHUNK)
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(stdin), sys.stdin)
        while data := await stdin.read(CHUNK):
            await pass_on(INPUT, data)
        await pass_on(INPUT, b"")

    try:
        await send(writer, START, json.dumps(start_message(argv, os.environ)).encode())
        if source := os.environ.get(SESSION_FROM):
            with open(source, "rb") as file:
                while data := file.read(CHUNK):
                    await send(writer, SESSION, data)
            await send(writer, SESSION)
        for number in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(number, on_signal, number)
        feeding = loop.create_task(pass_input())
        try:
            while frame := await receive(reader):
                kind, payload = frame
                if kind == OUTPUT:
                    await asyncio.to_thread(_write, 1, payload)
                elif kind == ERRORS:
                    await asyncio.to_thread(_write, 2, payload)
                elif kind == ENDED:
                    return int(payload)
        finally:
            feeding.cancel()
    except ConnectionError:
        pass
    finally:
        writer.close()
    print("The bots' workspace stopped before the program ended.", file=sys.stderr)
    return UNAVAILABLE


def _write(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(descriptor, view):]


def main() -> None:
    code = asyncio.run(_run(sys.argv[1:], HUB_SOCKET))
    if code < 0:  # ended by a signal: end the same way, so the bridge sees it
        signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    os._exit(code)  # a reader thread may still be waiting on stdin


if __name__ == "__main__":
    main()
