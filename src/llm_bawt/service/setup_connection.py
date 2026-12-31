"""Setup's "connected" step: pick a model, prove it answers, remember it (TASK-4077).

"Connected" means a model replied over the route bots use, not that a key was
saved. The chosen model becomes the automatic one for the bots setup creates.
"""
from __future__ import annotations

import logging
import re
import threading
import uuid
from collections import deque
from typing import Any

from sqlalchemy import text

from ..agent_backends.bridge_command import route_config
from ..agent_backends.bridge_run_events import AgentTurnError
from ..model_catalog import ProtocolCompatibility, resolve_model_config
from ..seeding import FIRST_BOT_AGENT_BACKEND
from . import first_run
from .dependencies import get_runtime_settings_store
from .maintenance_default import _DEFAULT_CONTEXT_WINDOW, _reload_catalog, reset_cache
from .ollama.bot_fit import Unfit, card_runs_a_model, fit, is_small, room_on, sizes_of, without_sized_bases
from .setup_models import CONNECTIONS, Connection, display_name, recommend

log = logging.getLogger(__name__)

#: What the last successful check answered; its ``endpoint_id`` is the bots' model.
SETTING_KEY = "setup.chat_model"
#: No bot has this id, so the check leaves no chat, memory or bot behind.
CHECK_BOT = "setup-check"
_REPLY_SECONDS = 90
#: A local server may first have to load the model from disk.
_LOCAL_REPLY_SECONDS = 300
#: Anthropic reports an empty API account as a refused request, in words only.
_NO_CREDIT = re.compile(r"credit balance is too low|insufficient (?:credits|balance|quota)|\bHTTP 402\b", re.IGNORECASE)
_REFUSED = re.compile(r"\bHTTP 40[13]\b|invalid[ _](?:api[ _]key|authentication)", re.IGNORECASE)
#: What an empty Ollama is told to download. This is the smallest model that got every request
#: right in our trial (TASK-4438).
_STARTER = {"model_id": "qwen3:4b", "download": "2.5 GB"}
#: The same without a graphics card, where six threads of a desktop processor needed 14 minutes to
#: start an answer with the one above and 12 with granite4.1:3b, both refused, but 6 with this one (TASK-4867).
_PROCESSOR_STARTER = {"model_id": "granite4:tiny-h", "download": "4.2 GB"}
#: What that one takes once loaded at the smallest window a bot can use, as Ollama 0.40 reported it.
_PROCESSOR_STARTER_BYTES = 4_728_375_211

# The newest check decides; one that finishes after a newer one began, or that
# the person gave up, saves nothing. Checks are given up by id, because that request
# can arrive before the check itself. The app is one process, and a restart ends every running check.
_choice_lock = threading.Lock()
_newest_check = 0
_given_up: deque[str] = deque(maxlen=1000)


class UnknownChoice(ValueError):
    """The requested connection or model isn't one setup can use."""


def _failure(status: str, connection: Connection, detail: str | None = None, **more: Any) -> dict[str, Any]:
    return {"status": status, "provider_id": connection.provider_id, "detail": detail, **more}


def _starter(config: Any, connection: Connection, facts: dict[str, Any]) -> dict[str, str] | None:
    """The model to download for an empty Ollama, held to the limit :func:`fit` checks it with later.

    None when this computer can't hold one.
    """
    from ..providers.ollama import access_server

    root, _headers = access_server(config, connection.access_key)
    room = None if card_runs_a_model(facts) else room_on(root, facts)
    if room is None:
        return _STARTER
    return _PROCESSOR_STARTER if _PROCESSOR_STARTER_BYTES <= room else None


def _listed(config: Any, connection: Connection) -> dict[str, dict]:
    from .model_discovery import claude_code_slugs, discover_models

    if connection.provider_id == "claude-setup-token":
        from .curated_models import curated_claude_rows

        rows = claude_code_slugs(curated_claude_rows())
    else:
        rows = discover_models(connection.listing, config)
    return {row["id"]: row for row in rows}


def _register(config: Any, connection: Connection, row: dict) -> int:
    from ..seeding.engine import TenantSeeder
    from .ollama.routes import PAIR, add_twin

    local = connection.billing == "local"
    seeder = TenantSeeder(config)
    endpoint_id = seeder.register_model(
        vendor=connection.vendor, model_id=row["id"], access_path_key=connection.access_key,
        display_name=display_name(row["id"], row, local=local),
        context_window=int(row.get("context_length") or _DEFAULT_CONTEXT_WINDOW),
        serving_config={"context_estimated": True} if row.get("context_estimated") else None,
    )["endpoint_id"]
    if connection.access_key in PAIR:
        with seeder.engine.begin() as conn:
            add_twin(conn, conn.execute(text("SELECT model_id FROM model_endpoints WHERE id = :id"),
                                        {"id": endpoint_id}).scalar_one())
    _reload_catalog(config)
    return int(endpoint_id)


def _agent_route(config: Any, endpoint_id: int):
    """The endpoint and the harness a new bot would run it on."""
    from .backend_harness import harness_for_agent_backend

    catalog = config.ensure_model_catalog()
    endpoint = next((e for e in catalog.endpoints() if e.id == endpoint_id), None) if catalog else None
    harness = harness_for_agent_backend(FIRST_BOT_AGENT_BACKEND, endpoint.access_path) if endpoint else None
    if harness is None:
        raise UnknownChoice("That model can't run a bot on this install.")
    return endpoint, harness


#: The chat route behind the same key as setup's own route.
_CHAT_ACCESS = {"xai-responses": "xai-chat"}


def chat_endpoint(config: Any, endpoint_id: int) -> int | None:
    """The endpoint a chat bot runs this model on, over the same connection, or None when it has none.

    A plan sign-in only runs agents. So does an OpenAI key here: its newest models haven't been
    tried with tools over the chat route.
    """
    from ..seeding.engine import TenantSeeder
    from ..utils.db import get_shared_engine
    from .ollama.routes import ACCESS_PATH_KEY, twin_of

    catalog = config.ensure_model_catalog()
    endpoint = next((e for e in catalog.endpoints() if e.id == endpoint_id), None) if catalog else None
    if endpoint is None:
        raise UnknownChoice("That model isn't in the library any more.")
    path = endpoint.access_path
    if path.key in _CHAT_ACCESS:
        found = TenantSeeder(config).register_model(
            vendor=path.vendor, model_id=endpoint.model.key, access_path_key=_CHAT_ACCESS[path.key],
            display_name=endpoint.model.display_name,
            context_window=endpoint.model.default_context_window or _DEFAULT_CONTEXT_WINDOW)["endpoint_id"]
        _reload_catalog(config)
        return int(found)
    with get_shared_engine(config).connect() as conn:
        twin = twin_of(conn, endpoint_id)
    if twin and twin[1] == ACCESS_PATH_KEY:
        return twin[0]
    return endpoint_id if ProtocolCompatibility.is_compatible("chat", path) else None


def test_reply(config: Any, endpoint_id: int, *, local: bool) -> None:
    """Get one short answer over the route bots use, or raise what went wrong."""
    from ..agent_backends.registry import get_backend

    _endpoint, harness = _agent_route(config, endpoint_id)
    model = resolve_model_config(config, endpoint_id, harness=harness, default={})
    answered = False
    for item in get_backend(FIRST_BOT_AGENT_BACKEND).stream_raw("Say hello.", {
        # A new user id each time, so a retry never resumes the failed conversation.
        "bot_id": CHECK_BOT, "user_id": f"setup-{uuid.uuid4().hex[:12]}", "model": model["model_id"], **route_config(model),
        "context_window": model.get("context_window"),
        "system_prompt": "Reply with one short sentence. Use no tools.", "system_prompt_pinned": True,
        # A small model may reach for a tool first, as it can in a chat; that isn't "no answer".
        "max_turns": 3, "timeout_seconds": _LOCAL_REPLY_SECONDS if local else _REPLY_SECONDS,
    }):
        answered = answered or (isinstance(item, str) and bool(item.strip()))
    if not answered:
        raise AgentTurnError("The model sent back an empty reply.")


test_reply.__test__ = False  # not a pytest test


def _why_failed(connection: Connection, error: Exception) -> dict[str, Any]:
    """Classify the error. Its own words can quote the request, so they are neither shown nor logged."""
    if isinstance(error, Unfit):
        log.warning("setup check: %s %s %s", connection.provider_id, error.status, error.more)
        return _failure(error.status, connection, error.detail, **error.more)
    message = str(error)
    code = getattr(error, "error_code", None)
    if code == "usage_exhausted" or _NO_CREDIT.search(message):
        status = "no_credit"
    elif code == "credential_expired" or _REFUSED.search(message):
        status = "refused"
    else:
        status = "no_answer"
    log.warning("setup check: %s %s (%s, code %s)", connection.provider_id, status, type(error).__name__, code)
    return _failure(status, connection)


def _option(row: dict, reason: str, *, local: bool) -> dict[str, Any]:
    """One model on the short list. ``remote`` (it runs on Ollama's servers) is left out when the list doesn't say."""
    option = {"model_id": row["id"], "name": display_name(row["id"], row, local=local), "reason": reason}
    return {**option, "remote": row["remote"]} if "remote" in row else option


def _with_choice(options: list[dict[str, Any]], model_id: str) -> list[dict[str, Any]]:
    """The short list once ``model_id`` is the one that fits: it stands in for the model it was made from."""
    def is_it(option: dict[str, Any]) -> bool:
        return option["model_id"] == model_id or model_id in sizes_of(option["model_id"])

    chosen = next((option for option in options if is_it(option)), {"reason": "It fits this computer.", "remote": False})
    return [{**chosen, "model_id": model_id, "name": display_name(model_id, local=True)},
            *(option for option in options if not is_it(option))]


def _small_jobs(config: Any) -> bool:
    """Whether titles, summaries and memory have a model that can run them."""
    from ..runtime_settings import resolve_job_model

    try:
        reset_cache()  # an earlier miss predates this connection
        return bool(resolve_job_model(config, "maintenance_model"))
    except Exception as error:  # noqa: BLE001 - chat works either way
        log.warning("setup check: background model lookup failed: %s", type(error).__name__)
        return False


def _first_fit(config: Any, connection: Connection, rows: list[dict], facts: dict[str, Any],
               accepted: bool) -> dict:
    """The first of these models this computer can run a bot on; a model that can't is followed only by smaller ones.

    A slow model that still answers is a better offer than one too small to answer well.
    """
    unfit: Unfit | None = None
    tried = 0
    for row in rows:
        if unfit and (row.get("size_bytes") or 0) >= tried:
            continue
        try:
            return fit(config, connection, row, facts, accepted=accepted)
        except Unfit as error:
            if error.more.get("small") and unfit and unfit.more.get("can_continue"):
                break
            unfit, tried = error, row.get("size_bytes") or 0
    raise unfit


def check(config: Any, provider_id: str, *, check_id: str, model_id: str | None = None,
          endpoint_id: int | None = None, accept_slow: bool = False) -> dict[str, Any]:
    """Pick (or take) a model on this connection, test it and make it setup's choice.

    ``accept_slow``: the person was warned that this model is slow, very small or both, and wants it anyway.
    """
    from .model_discovery import ModelDiscoveryError

    connection = CONNECTIONS.get(provider_id)
    if connection is None:
        raise UnknownChoice("Setup can't use that connection.")
    global _newest_check
    with _choice_lock:
        if check_id in _given_up:  # nobody is waiting for it, and it must not outrank a check that counts
            return _failure("no_answer", connection)
        _newest_check = mine = _newest_check + 1
    local = connection.billing == "local"
    try:
        rows = _listed(config, connection)
    except ModelDiscoveryError as error:
        return _why_failed(connection, error)
    facts = first_run.install_facts(config)
    picks = recommend(connection, without_sized_bases(rows) if local else rows, facts)
    options = [_option(rows[p.model_id], p.reason, local=local) for p in picks
               if p is picks[0] or not is_small(rows[p.model_id])]  # tried if need be, never suggested
    candidates: list[str] = []
    if endpoint_id is not None:
        endpoint, _harness = _agent_route(config, endpoint_id)
        if endpoint.access_path.key != connection.access_key:
            raise UnknownChoice("That model belongs to another connection.")
        model_id = endpoint.upstream_model_id or endpoint.model.key
        if model_id not in rows:
            rows = {**rows, model_id: {"id": model_id}}
    elif model_id is None:
        if not picks:
            more = {"starter": _starter(config, connection, facts)} if provider_id == "ollama" else {}
            return _failure("no_models", connection, **more)
        model_id = picks[0].model_id
        candidates = [pick.model_id for pick in picks] if local else []
    elif model_id not in rows:
        raise UnknownChoice("That model isn't on this connection's list.")
    if all(option["model_id"] != model_id for option in options):
        options.append(_option(rows[model_id], "You picked this one.", local=local))
    try:
        row = _first_fit(config, connection, [rows[i] for i in candidates or [model_id]], facts, accept_slow)
        if row["id"] != model_id:
            # A smaller model, or this one's version with room for a bot.
            endpoint_id, model_id = None, row["id"]
            options = _with_choice(options, model_id)
        if endpoint_id is None:
            endpoint_id = _register(config, connection, row)
        test_reply(config, endpoint_id, local=local)
    except Exception as error:  # noqa: BLE001 - every failure is an answer the page explains
        return _why_failed(connection, error)
    result = {
        "status": "ready", "provider_id": provider_id, "access_key": connection.access_key,
        "endpoint_id": endpoint_id, "model_id": model_id, "options": options,
        "model_count": sum("[" not in i and ":" not in i for i in rows) if not local else len(rows),
        "billing": connection.billing, "small_jobs": _small_jobs(config),
    }
    with _choice_lock:
        if mine != _newest_check or check_id in _given_up:
            return _failure("no_answer", connection)  # never "ready" for a choice that wasn't saved
        get_runtime_settings_store(config).set_value("global", "*", SETTING_KEY, result)
    return result


def give_up(config: Any, check_id: str) -> dict[str, Any] | None:
    """The person gave up this check: it saves nothing, even if it arrives later. Returns the choice that holds."""
    with _choice_lock:
        _given_up.append(check_id)
    return saved(config)


def saved(config: Any) -> dict[str, Any] | None:
    """The last choice, while its model still exists."""
    value = get_runtime_settings_store(config).get_value("global", "*", SETTING_KEY)
    if not isinstance(value, dict) or not isinstance(value.get("endpoint_id"), int):
        return None
    try:
        _agent_route(config, value["endpoint_id"])
    except UnknownChoice:
        return None
    return {**value, "small_jobs": _small_jobs(config)}


def chosen_endpoint_id(config: Any) -> int | None:
    """The endpoint setup's bots use unless a bot was given another."""
    try:
        value = get_runtime_settings_store(config).get_value("global", "*", SETTING_KEY)
    except Exception:  # noqa: BLE001 - unknown: the automatic choice still works
        return None
    found = value.get("endpoint_id") if isinstance(value, dict) else None
    return found if isinstance(found, int) else None
