"""Whether a local model can really run a bot, checked before setup says so (TASK-4419).

A bot reads about :data:`FIRST_PROMPT_TOKENS` of instructions and tools before
its first word. Stock Ollama gives every model 4096 tokens and silently cuts the
rest away, so a model can pass a short test and still never see a real message.
Setup therefore gives an Ollama model enough context itself, and measures how
fast the computer reads: a model on a plain processor can need minutes. It also
says when a model is too small to follow a bot's instructions (TASK-4438).
"""
from __future__ import annotations

import math
import os
import uuid
from collections.abc import Mapping
from typing import Any

import httpx

from .context import set_size, sized_name, try_size, window_of
from ..setup_models import GB, WORKING_ROOM, Connection, measured_limit

#: The coordinator's instructions, tools and first message, as Ollama counted them (13-15k).
FIRST_PROMPT_TOKENS = 15_000
#: Below this the first message already fills the window.
MIN_WINDOW = 32 * 1024
#: Tried smallest first. Under 64k a bot has to summarise after a few messages.
WINDOWS = (MIN_WINDOW, 48 * 1024, 64 * 1024)
#: Slower than this and the person decides, knowing how long the first answer takes.
SLOW_SECONDS = 120
#: Slower than this and a turn's own limit (600 s) would end it before the first word.
HOPELESS_SECONDS = 540
#: Reading slows as the prompt grows: against the probe, a whole first prompt was read
#: 1.5 times slower on one plain processor and 2 times slower on another.
_SLOWDOWN = 1.8
#: Loaded size to peak size: a model that loaded at 5.0 GB was killed at 5.9 GB, still growing.
_GROWTH = 1.3
#: Ollama also keeps earlier conversations in memory, up to this much, and doesn't count them in the
#: model's size. Only a setting on the Ollama server itself changes it (TASK-4876).
_KEPT_CONVERSATIONS = 8 * GB
#: What BawtHub and the system use without a model: 2.8 GB on a plain Linux computer, and some to spare.
_REST = 3.25 * GB
#: Models with fewer parameters than this get a warning. Behind a bot's instructions, every
#: model tried from 1.2B to 3.4B failed simple requests, such as listing three fruits, that
#: the 4.0B and 8.8B ones got right each time.
SMALL_PARAMETERS = 3_500_000_000
#: What a model takes once loaded at :data:`MIN_WINDOW`, at the least, to be of use to a bot.
#: Measured on a 3.4B one, just under the line above.
USEFUL_BYTES = 5_000_000_000
_PROBE_LINE = "The quick brown fox jumps over the lazy dog while the band plays on. "
_PROBE_LINES = 64  # about a thousand tokens


class Unfit(RuntimeError):
    """Setup shouldn't connect this model by itself. ``status`` and ``more`` go to the page.

    With ``can_continue`` it is a warning the person may accept; ``small`` says the
    model is also likely to answer badly.
    """

    def __init__(self, status: str, model: str, detail: str | None = None, **more: Any) -> None:
        super().__init__(status)
        self.status, self.detail, self.more = status, detail, {"model_id": model, **more}


def _probe() -> str:
    # Starts differently every time: a server skips the part it has read before.
    return f"{uuid.uuid4().hex}\n{_PROBE_LINE * _PROBE_LINES}\nSay hello."


def is_small(row: Mapping[str, Any]) -> bool:
    """An unknown size is not a small one."""
    return 0 < (row.get("parameters") or 0) < SMALL_PARAMETERS


def processor_room(memory_gb: float) -> float:
    """The most bytes a loaded model may take without a graphics card.

    BawtHub and the system need the other half, and the conversations Ollama keeps must fit too.
    """
    return max(0.0, min(memory_gb / 2 * GB / _GROWTH, memory_gb * GB - _KEPT_CONVERSATIONS - _REST))


def _in_virtual_machine() -> bool:
    """Under Docker Desktop and WSL a container sees a virtual machine's share, and Ollama runs outside it."""
    return any(name in os.uname().release.lower() for name in ("linuxkit", "microsoft"))


def disk_here(root: str) -> bool:
    """Whether the free disk space BawtHub sees is likely the one the Ollama server at ``root`` saves to."""
    from ..model_failure import on_this_computer

    return on_this_computer(root) and not _in_virtual_machine()


def _memory_here() -> int | None:
    """This computer's memory in GB, rounded as the installer does, for an install that never recorded it."""
    if _in_virtual_machine():
        return None
    try:
        return round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / GB)
    except (OSError, ValueError):
        return None


def room_on(root: str, facts: Mapping[str, Any]) -> float | None:
    """:func:`processor_room` of the computer the Ollama server at ``root`` runs on, or None when unknown.

    A model on that computer's graphics card isn't held to it; :func:`card_runs_a_model` answers for the card.
    """
    from ..model_failure import on_this_computer

    memory_gb = (facts.get("memory_gb") or _memory_here()) if on_this_computer(root) else None
    return processor_room(memory_gb) if memory_gb else None


def card_runs_a_model(facts: Mapping[str, Any]) -> bool:
    """Whether a model big enough to be useful fits the graphics card, the only place a bot on it is quick.

    Without one, a bot took 7 to 10 minutes to start an answer (TASK-4650). A card
    whose size the installer couldn't read is not a small one.
    """
    card = facts.get("graphics_memory_gb")
    return bool(facts.get("graphics_usable")) and (not card or card * GB >= USEFUL_BYTES)


def mark_fits(versions: list[dict[str, Any]], root: str, facts: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Library versions with ``fits`` (this computer's graphics card) and ``suggested`` on the largest that does.

    Unchanged when the card isn't known: Ollama doesn't say what another computer has.
    """
    from ..model_failure import on_this_computer

    card = facts.get("graphics_memory_gb") if facts.get("graphics_usable") and on_this_computer(root) else None
    if not card:
        return versions
    marked = [{**row, "fits": row["size_bytes"] * WORKING_ROOM <= card * GB} if row.get("size_bytes") else dict(row)
              for row in versions]
    best = max((row for row in marked if row.get("fits")), key=lambda row: row["size_bytes"], default=None)
    if best is not None:
        best["suggested"] = True
    return marked


def _require_size(row: Mapping[str, Any], accepted: bool) -> None:
    """Asked last, so a model that is also slow gets one warning that says both."""
    if is_small(row) and not accepted:
        raise Unfit("very_small", row["id"], measured_limit(row["id"]), small=True, can_continue=True)


def _require_speed(row: Mapping[str, Any], tokens_per_second: float | None, accepted: bool) -> None:
    """Unknown speed passes: the test message still has to be answered."""
    seconds = FIRST_PROMPT_TOKENS * _SLOWDOWN / tokens_per_second if tokens_per_second else 0
    if seconds > (HOPELESS_SECONDS if accepted else SLOW_SECONDS):
        raise Unfit("too_slow", row["id"], measured_limit(row["id"]), minutes=math.ceil(seconds / 60),
                    small=is_small(row), can_continue=seconds <= HOPELESS_SECONDS)


def sizes_of(model: str) -> set[str]:
    """The names setup gives this model's sized versions."""
    return {sized_name(model, window) for window in WINDOWS}


def without_sized_bases(rows: Mapping[str, dict]) -> dict[str, dict]:
    """The list without models that already have a version sized for bots."""
    return {model: row for model, row in rows.items()
            if model in sizes_of(model) or sizes_of(model).isdisjoint(rows)}


def _fit_ollama(root: str, headers: dict[str, str], row: dict, room: float | None,
                accepted: bool = False) -> dict:
    model = row["id"]
    # The model's own setting only: a window reported by a loaded model ends when it unloads.
    own = window_of(root, headers, model) or 0
    most = row.get("context_max")
    sizes = [own] if own >= MIN_WINDOW else [size for size in WINDOWS if not most or size <= most]
    if not sizes:
        raise Unfit("no_room", model, f"It can work with {most // 1024}K of text at a time, and your bots need "
                                      f"at least {MIN_WINDOW // 1024}K.")
    best = None
    for size in sizes:
        got = try_size(root, headers, model, size, prompt=_probe())
        too_big = not got["loaded"] or bool(
            got["cpu"] and room is not None and got["bytes"] and got["bytes"] > room)
        # Spilling out of the graphics card is only worth it for the smallest size, which was fast enough.
        if too_big or (best is not None and got["spilled"] and not got["cpu"]):
            break
        _require_speed(row, got["read_speed"], accepted)
        best = size
    if best is None:
        raise Unfit("no_room", model, f"This computer may not have enough memory to run {model} with your bots.")
    _require_size(row, accepted)
    return {**row, "id": set_size(root, headers, model, best), "context_length": best, "context_estimated": False}


def _fit_llama_server(root: str, row: dict, accepted: bool = False) -> dict:
    window = row.get("context_length")
    if window and window < MIN_WINDOW:
        raise Unfit("no_room", row["id"], (
            f"llama-server gives it {window // 1024}K of context, and your bots need at least "
            f"{MIN_WINDOW // 1024}K. Restart llama-server with -c {WINDOWS[-1]}, then try again."))
    try:
        response = httpx.post(f"{root}/v1/chat/completions", timeout=240.0, json={
            "model": row["id"], "messages": [{"role": "user", "content": _probe()}], "max_tokens": 1})
        speed = response.json()["timings"]["prompt_per_second"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        speed = None  # the test message reports a server that doesn't answer
    _require_speed(row, speed if isinstance(speed, (int, float)) else None, accepted)
    _require_size(row, accepted)
    return row


def fit(config: Any, connection: Connection, row: dict, facts: Mapping[str, Any], *,
        accepted: bool = False) -> dict:
    """The row to run bots on, or :class:`Unfit`. An Ollama model may come back as its sized version.

    ``accepted``: the person saw the warning and wants the model anyway.
    """
    if connection.billing != "local" or row.get("remote"):
        return row
    if connection.provider_id != "ollama":
        from ...providers.llama_server import LlamaServerAdapter

        root = LlamaServerAdapter(config).server_root()
        return _fit_llama_server(root, row, accepted) if root else row
    from ...providers.ollama import access_server

    root, headers = access_server(config, connection.access_key)
    return _fit_ollama(root, headers, row, room_on(root, facts), accepted)
