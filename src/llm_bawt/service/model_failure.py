"""Plain words for a turn that failed because its model didn't answer (TASK-3843).

The raw error stays in the turn log, where other code classifies it. What chat,
the delivery toast and a blocked task show is one of the messages built here.
The title is the contract: BawtHub shows its "pick another model" card for a
line that starts with one of them (``ModelFailureCard.tsx``), and
:func:`failure_in` finds the message again in a saved reply.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import httpx

from agent_bridge.subscriber import INACTIVITY_TIMEOUT_MARKER

from ..agent_backends.registry import list_backends
from ..memory.cut_off_text import MODEL_FAILURE_TITLES, NEW_CHAT_MAY_HELP, PICK_ANOTHER_MODEL, RESEND, failure_note
from .logging import get_service_logger

log = get_service_logger(__name__)

#: OFFLINE: a server the user runs isn't there, so they start it or change model.
#: TOO_SLOW: it is there, but the reply never started in time.
#: UNAVAILABLE: a provider's fault, usually over in minutes.
#: NO_ROOM: the conversation, or just the bot's instructions, is bigger than the model can read.
OFFLINE, TOO_SLOW, UNAVAILABLE, NO_ROOM = MODEL_FAILURE_TITLES
TITLES = MODEL_FAILURE_TITLES

_PROBE_TIMEOUT = 3.0
_BRIDGE_DETAIL = re.compile(r"\s*\[bridge abort: [^\]]*\]")
#: Which program ran the turn, put before its error (``bridge_run_events``).
_DRIVER = re.compile(rf"(?:^|(?<=: ))(?:{'|'.join(map(re.escape, list_backends()))}) error: (?:upstream API: )?")
_TOO_LONG = re.compile(r"prompt is too long|automatic compaction failed|exceed_context_size|context_length_exceeded",
                       re.IGNORECASE)
# The bridge or the app gave up on a silent model.
_SILENT = re.compile(rf"{re.escape(INACTIVITY_TIMEOUT_MARKER)} (\d+)|No SDK messages for (\d+)")
_SERVER_FAULT = re.compile(r"HTTP 5\d\d\b|Proxy retry budget exhausted")
# Errors that already say what to do, and have their own card.
_EXPLAINED = re.compile(r"\[credential_expired:|HTTP 4(?:0[0-3]|29)\b", re.IGNORECASE)
_LINE = re.compile(rf"^⚠️ \*\*({'|'.join(map(re.escape, TITLES))})\*\* — (.+)$", re.MULTILINE)


@dataclass(frozen=True)
class ModelFailure:
    title: str
    message: str

    @property
    def needs_user(self) -> bool:
        """Nothing changes until the user starts the server or picks another model."""
        return self.title in (OFFLINE, TOO_SLOW, NO_ROOM)

    @property
    def task_message(self) -> str:
        """The message for a blocked task, which has no message to resend: leaving Blocked hands it back to its bot."""
        return self.message.replace(
            RESEND, "then change this task's status to In Progress so its bot starts again.")

    @property
    def line(self) -> str:
        return failure_note(self.title, self.message)


def failure_in(response_text: str | None) -> ModelFailure | None:
    """The message a failed turn ended with, read back from its saved reply."""
    matches = _LINE.findall(response_text or "")
    return ModelFailure(*matches[-1]) if matches else None


def shown_error(error_text: str | None) -> str:
    """A turn's error for the user, without the parts only its log needs."""
    silent = _SILENT.search(error_text or "")
    if silent:
        return f"Nothing new happened for {_waited(silent)}, so this reply was stopped."
    return _DRIVER.sub("", _BRIDGE_DETAIL.sub("", error_text or "").strip())


def turn_route(llm_bawt: Any) -> dict[str, Any]:
    """The catalog route this turn's model runs on ({} when it has none)."""
    bot, client = getattr(llm_bawt, "bot", None), getattr(llm_bawt, "client", None)
    model_def = getattr(client, "model_definition", None)
    endpoint = model_def.get("endpoint_id") if isinstance(model_def, dict) else None
    endpoint = endpoint or getattr(bot, "endpoint_id", None)
    if endpoint is None:
        return {}
    route = llm_bawt.config.resolve_model(endpoint, harness=getattr(bot, "harness", None), default={})
    return route if isinstance(route, dict) else {}


def is_self_hosted(route: dict[str, Any]) -> bool:
    """A model server the user runs, rather than a provider's."""
    return route.get("access_vendor") in ("local", "custom")


def _server(config: Any, route: dict[str, Any]) -> tuple[str, str, dict[str, str]] | None:
    """``(root, URL to probe, headers)`` of a self-hosted route's server."""
    from ..providers.ollama import ACCESS_PATH_KEY, AGENT_ACCESS_PATH_KEY, access_server

    key = route.get("access_path")
    if route.get("engine_kind") == "ollama" or key in (ACCESS_PATH_KEY, AGENT_ACCESS_PATH_KEY):
        root, headers = access_server(config, key)
        return root, f"{root}/api/version", headers
    base = str(route.get("base_url") or "").strip().rstrip("/")
    return (base, f"{base}/models", {}) if base else None


def _answers(url: str, headers: dict[str, str]) -> bool:
    """Whether anything answers there; any HTTP status counts."""
    try:
        httpx.get(url, headers=headers, timeout=_PROBE_TIMEOUT)
    except (httpx.TimeoutException, httpx.NetworkError):
        return False
    except httpx.HTTPError:
        return True
    return True


def on_this_computer(root: str) -> bool:
    from ..providers.ollama import HOST_ALIAS

    return urlsplit(root).hostname == HOST_ALIAS


def _place(root: str) -> str:
    return "this computer" if on_this_computer(root) else root


def _waited(silent: re.Match[str]) -> str:
    """How long a :data:`_SILENT` match waited."""
    seconds = int(silent[1] or silent[2])
    count, unit = (seconds, "second") if seconds < 60 else (round(seconds / 60), "minute")
    return f"{count} {unit}{'' if count == 1 else 's'}"


def classify(config: Any, route: dict[str, Any], bot_name: str, error_text: str, *,
             tool_running: bool = False, compacting: bool = False) -> ModelFailure | None:
    if tool_running and _SILENT.search(error_text):
        return None  # The turn was waiting for its tool, not for the model.
    model = route.get("upstream_model_id") or route.get("model_key")
    name = f" ({model})" if model else ""
    if _TOO_LONG.search(error_text):
        return ModelFailure(NO_ROOM, (
            f"{bot_name}'s model{name} didn't answer. There's more text than it can read at once. "
            f"Pick a model that can read more, {RESEND} {NEW_CHAT_MAY_HELP}"))
    if _EXPLAINED.search(error_text):
        return None
    silent = _SILENT.search(error_text)
    waited = f" for {_waited(silent)}" if silent else ""
    unavailable = ModelFailure(UNAVAILABLE, (
        f"{bot_name}'s model{name} didn't answer{waited}. This is usually temporary. "
        f"Send your message again in a few minutes, {PICK_ANOTHER_MODEL}."))
    if not is_self_hosted(route):
        return unavailable if silent or _SERVER_FAULT.search(error_text) else None
    server = _server(config, route)
    app = "Ollama" if route.get("engine_kind") == "ollama" or "ollama" in str(route.get("access_path")) else None
    if server is not None and not _answers(server[1], server[2]):
        where = f"{app or 'the model server'} {'on' if _place(server[0]) == 'this computer' else 'at'} {_place(server[0])}"
        return ModelFailure(OFFLINE, (
            f"{bot_name}'s model ({where}) isn't answering. Start {app or 'the model server'}, "
            f"{PICK_ANOTHER_MODEL}, {RESEND}"))
    if silent and compacting:
        return ModelFailure(NO_ROOM, (
            f"{bot_name}'s model{name} couldn't shorten this chat to make room for a reply. "
            f"The chat is too long for it. Start a new chat, {PICK_ANOTHER_MODEL}, {RESEND}"))
    if silent:
        return ModelFailure(TOO_SLOW, (
            f"{bot_name}'s model ({model}) didn't answer{waited}. It may be too slow for the computer "
            f"it runs on. Pick a smaller or faster model, {RESEND}"))
    if _SERVER_FAULT.search(error_text):
        if str(model).endswith((":cloud", "-cloud")):
            return unavailable  # Ollama only passes it on; it runs elsewhere
        # The server is there, but its model failed: often the system ended it to free memory.
        return ModelFailure(OFFLINE, (
            f"{bot_name}'s model{name} didn't answer. The computer running it may have run out of memory. "
            f"Close other programs on that computer or pick a smaller model, {RESEND}"))
    return None


def explain(llm_bawt: Any, error_text: str, *, tool_running: bool = False,
            compacting: bool = False) -> ModelFailure | None:
    """The plain message for a failed turn, or None when the model isn't the cause.

    May spend a few seconds asking the user's model server whether it is there,
    so call it from the turn's worker thread. Never raises.
    """
    try:
        bot = getattr(llm_bawt, "bot", None)
        name = getattr(bot, "name", None) or getattr(bot, "slug", None) or "This bot"
        return classify(llm_bawt.config, turn_route(llm_bawt), name, error_text,
                        tool_running=tool_running, compacting=compacting)
    except Exception:  # noqa: BLE001 - the raw error is still shown
        log.warning("Could not explain a failed turn", exc_info=True)
        return None


def explain_recovered(config: Any, bot_id: str, model: str | None, error_text: str, *,
                      tool_running: bool = False, compacting: bool = False) -> ModelFailure | None:
    """:func:`explain` for a turn whose worker is gone, from what its row recorded."""
    try:
        from ..bots import BotManager

        turn = SimpleNamespace(
            config=config, bot=BotManager(config).get_bot(bot_id),
            client=SimpleNamespace(model_definition={"endpoint_id": model}),
        )
    except Exception:  # noqa: BLE001 - the raw error is still shown
        log.warning("Could not look up the bot of a failed turn", exc_info=True)
        return None
    return explain(turn, error_text, tool_running=tool_running, compacting=compacting)


__all__ = ["ModelFailure", "NO_ROOM", "OFFLINE", "TITLES", "TOO_SLOW", "UNAVAILABLE", "classify", "explain",
           "explain_recovered", "failure_in", "is_self_hosted", "on_this_computer", "shown_error", "turn_route"]
