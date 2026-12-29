"""Which model may serve a bot's background jobs (TASK-4773).

BawtHub fills an unset ``maintenance_model`` by itself, often from an API key added
for another bot. That pick never sends two kinds of chats anywhere new:

* a bot on a local model: its jobs use its own model or another local one;
* a bot tagged private: only a company that already gets its chats, or a local model.

When nothing allowed works the job is skipped and a health row says why. A model the
user chose is theirs to decide and serves every bot.

A pick from before choices were recorded counts as BawtHub's own.

A bot can also be set to do its jobs on its own model (TASK-4776). That comes before
all of the above, and nothing ever stands in for it.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

LOCAL, ONLINE, UNKNOWN = "local", "online", "unknown"
HEALTH_ROW = "job_model"
#: Stands for the model of a bot that has none, so its jobs are skipped, not shared.
_NO_MODEL = "(no model)"
_LOCAL_VENDORS = ("local", "custom")
_ENGINE_TYPES = ("gguf", "vllm", "ollama")
#: Ollama serves these names from its own cloud, through the server on this machine.
_CLOUD_NAME = re.compile(r"[:-]cloud$", re.IGNORECASE)
_TAILNET = ipaddress.ip_network("100.64.0.0/10")
_TTL_SECONDS = 60.0

_lock = threading.Lock()
_hosts: dict[str, tuple[float, str]] = {}
_picks: dict[tuple, tuple[float, str | None]] = {}


@dataclass(frozen=True)
class JobModel:
    """What serves a job. ``ref`` is None when the job must be skipped; ``guarded``
    jobs never switch to the backup model."""

    ref: str | None
    guarded: bool = False


def reset_cache() -> None:
    with _lock:
        _hosts.clear()
        _picks.clear()


def _cached(cache: dict, key: Any, make: Any) -> Any:
    with _lock:
        found = cache.get(key)
    if found and time.monotonic() - found[0] < _TTL_SECONDS:
        return found[1]
    value = make()
    with _lock:
        cache[key] = (time.monotonic(), value)
    return value


def _own_network(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    return ip.is_private or ip.is_loopback or ip.is_link_local or (ip.version == 4 and ip in _TAILNET)


def _look_up(host: str) -> str:
    try:
        found = {str(info[4][0]) for info in socket.getaddrinfo(host, None)}
    except OSError:
        return UNKNOWN
    return LOCAL if found and all(_own_network(address) for address in found) else ONLINE


def _host_location(host: str) -> str:
    try:
        return LOCAL if _own_network(host) else ONLINE
    except ValueError:
        pass  # a name
    if "." not in host or host.endswith((".local", ".internal", ".localhost")):
        return LOCAL
    if host == "ollama.com" or host.endswith(".ollama.com"):
        return ONLINE
    return _cached(_hosts, host, lambda: _look_up(host))


def model_location(config: Any, model_def: dict) -> str:
    """Where a resolved model runs. UNKNOWN when its address can't be placed."""
    vendor, engine = model_def.get("access_vendor"), model_def.get("type")
    if vendor not in _LOCAL_VENDORS and not (vendor is None and engine in _ENGINE_TYPES):
        return ONLINE
    if any(_CLOUD_NAME.search(str(model_def.get(key) or "")) for key in ("upstream_model_id", "model_id")):
        return ONLINE
    base = model_def.get("base_url") or (getattr(config, "OLLAMA_URL", None) if engine == "ollama" else None)
    if not base:
        return UNKNOWN if vendor == "custom" else LOCAL
    host = (urlsplit(str(base)).hostname or "").rstrip(".").lower()
    if not host:
        return UNKNOWN
    location = _host_location(host)
    if location == ONLINE and vendor != "custom" and not host.endswith("ollama.com"):
        return UNKNOWN  # the user's own engine on a public address: theirs, but not this network
    return location


def _company(model_def: dict) -> str:
    """Who gets what an online model reads. Two servers the user added are two companies."""
    vendor = model_def.get("access_vendor") or model_def.get("type") or ""
    return f"custom:{model_def.get('base_url')}" if vendor in _LOCAL_VENDORS else str(vendor)


def _resolve(config: Any, ref: str | None, harness: str | None = None) -> dict | None:
    from ...model_catalog import resolve_model_config

    if not ref:
        return None
    try:
        return resolve_model_config(config, ref, harness=harness, default=None)
    except Exception as error:  # noqa: BLE001 - a model that no longer resolves can't be placed
        log.debug("job model: %s does not resolve: %s", ref, error)
        return None


def _local_endpoints(config: Any) -> list[str]:
    from ..maintenance_default import _NOT_CHAT, _catalog

    catalog = _catalog(config)
    if catalog is None:
        return []
    return [e.ref for e in catalog.endpoints()
            if e.access_path.vendor in _LOCAL_VENDORS and not _NOT_CHAT.search(e.model.key.lower())]


def _bot_ref(config: Any, bot: Any) -> str | None:
    from ...model_catalog import bot_model_ref

    try:
        return bot_model_ref(config, bot)
    except Exception as error:  # noqa: BLE001
        log.debug("job model: %s has no usable model: %s", getattr(bot, "slug", "?"), error)
        return None


def _is_private(config: Any, slug: str) -> bool:
    from ...sessions.private_attachments import bot_is_private
    from ...utils.db import get_shared_engine

    return bot_is_private(slug, get_shared_engine(config))


def allowed_companies(config: Any, bot: Any, *, private: bool = False) -> frozenset[str] | None:
    """The online companies that may do this bot's jobs: None for any, empty for local only.

    A bot whose model can't be placed counts as local, unless this install has no
    local model at all.
    """
    model_def = _resolve(config, _bot_ref(config, bot), getattr(bot, "harness", None))
    location = model_location(config, model_def) if model_def else UNKNOWN
    if location == ONLINE:
        return frozenset({_company(model_def)}) if private else None
    if location == UNKNOWN and not private and not _local_endpoints(config):
        return None
    return frozenset()


def _candidates(config: Any, own: str | None, others: list[Any], companies: frozenset[str]) -> Iterator[str]:
    """The bot's own model, the same model on another route, a small model from a company
    that already has its chats, local models other bots run, then any other local model."""
    from ..maintenance_default import _catalog, small_models_anywhere

    if own:
        yield own
        catalog = _catalog(config)
        key = own.split("@", 1)[0]
        yield from (e.ref for e in (catalog.endpoints() if catalog else ()) if e.model.key == key)
    if companies:
        yield from small_models_anywhere(config)
    yield from filter(None, (_bot_ref(config, bot) for bot in others))
    yield from _local_endpoints(config)


def _find_allowed(config: Any, own: str | None, others: list[Any], companies: frozenset[str]) -> str | None:
    from ..background_clients import resolve_background_model
    from ..maintenance_default import _usable

    tried: set[str] = set()
    for ref in _candidates(config, own, others, companies):
        if ref in tried:
            continue
        tried.add(ref)
        try:
            model_def = resolve_background_model(config, ref)
        except Exception:  # noqa: BLE001 - this route can't serve jobs
            continue
        # The bot's own model already has these chats, wherever its server is.
        if model_def and (ref == own or _allowed(config, model_def, companies)) \
                and _usable(config, ref, "job model"):
            return ref
    return None


def _allowed(config: Any, model_def: dict, companies: frozenset[str]) -> bool:
    location = model_location(config, model_def)
    return location == LOCAL or (location == ONLINE and _company(model_def) in companies)


def find_local_model(config: Any, bots: list[Any]) -> str | None:
    """A working local model for jobs about no one bot."""
    return _find_allowed(config, None, bots, frozenset())


def _find_bot(config: Any, bot_id: str | None) -> Any | None:
    from ..maintenance_default import _candidate_bots

    return next((bot for bot in _candidate_bots(config) if bot_id and bot.slug == bot_id), None)


def bot_model(config: Any, bot_id: str) -> tuple[bool, str | None]:
    """Whether the bot exists, and the model it chats with."""
    bot = _find_bot(config, bot_id)
    return bot is not None, _bot_ref(config, bot) if bot is not None else None


def own_choice(config: Any, bot_id: str | None) -> str | None:
    """The bot's own model when the user set its background jobs to run there, else None.

    Callers put it ahead of every other job model setting.
    """
    from ...runtime_settings import RuntimeSettingsStore, uses_own_job_model

    if not bot_id or not uses_own_job_model(RuntimeSettingsStore(config), bot_id):
        return None
    return _bot_ref(config, _find_bot(config, bot_id)) or _NO_MODEL


def own_model_problem(config: Any, bot_id: str) -> str | None:
    """Why the bot's own model can't do its background jobs, or None when it can."""
    from ..background_clients import has_background_client

    bot = _find_bot(config, bot_id)
    name = getattr(bot, "name", None) or bot_id
    ref = _bot_ref(config, bot) if bot is not None else None
    if not ref:
        return f"{name} has no model of its own"
    if has_background_client(config, ref):
        return None
    if (_resolve(config, ref, getattr(bot, "harness", None)) or {}).get("auth_mechanism") == "oauth":
        return f"{name}'s model uses a subscription sign-in, which can't do background jobs"
    return f"{name}'s model can't do background jobs"


def job_model(config: Any, ref: str, bot_id: str | None) -> JobModel:
    """The model that may serve a job whose settings resolved to ``ref``; a skipped
    job's reason goes on a health row."""
    from ..health.maintenance import maintenance_health

    row = f"{HEALTH_ROW}:{bot_id}" if bot_id and _find_bot(config, bot_id) else HEALTH_ROW
    own = own_choice(config, bot_id)
    if own is None:
        picked, reason = shared_job_model(config, ref, bot_id)
    elif problem := own_model_problem(config, bot_id):
        picked, reason = JobModel(None, guarded=True), (
            f"{problem}. They are skipped, and nothing was sent to the shared job model. "
            "Change the bot's model, or set its background jobs to the shared one")
    else:
        picked, reason = JobModel(own, guarded=True), None
    if reason:
        maintenance_health().record_unconfigured(row, reason)
    else:
        maintenance_health().clear(row)
    return picked


def shared_job_model(config: Any, ref: str, bot_id: str | None) -> tuple[JobModel, str | None]:
    """What serves a bot's jobs from the shared settings, and why they are skipped if they are.

    A job about no particular bot can hold any bot's chats, so one local bot is enough
    to keep it local. Private bots don't count there: those jobs leave their chats out.
    """
    from ...runtime_settings import AutoPick
    from ..maintenance_default import _candidate_bots

    if not isinstance(ref, AutoPick):
        return JobModel(ref), None  # the user chose it, or the caller named it
    ref = str(ref)
    bots = _candidate_bots(config)
    own = next((bot for bot in bots if bot_id and bot.slug == bot_id), None)
    private = own is not None and _is_private(config, own.slug)
    if own is not None:
        companies = allowed_companies(config, own, private=private)
    else:
        companies = frozenset() if any(allowed_companies(config, bot) is not None for bot in bots) else None
    if companies is None:
        return JobModel(ref), None
    model_def = _resolve(config, ref)
    if model_def and _allowed(config, model_def, companies):
        found = ref
    else:
        own_ref = _bot_ref(config, own) if own is not None else None
        found = _cached(_picks, (own.slug if own is not None else None, own_ref, companies),
                        lambda: _find_allowed(config, own_ref, bots, companies))
    return JobModel(found, guarded=True), None if found else _skip_reason(own, companies)


def _skip_reason(bot: Any, companies: frozenset[str]) -> str:
    name = (getattr(bot, "name", None) or bot.slug) if bot is not None else None
    if companies:
        return (f"{name} is private, and no model from the company that already gets its chats can do background "
                "jobs. They are skipped, and nothing was sent to another company. Choose a default job model in "
                "Settings to turn them on")
    whose = f"{name} runs on a local model" if name else "Some of your bots run on a local model"
    return (f"{whose}, and no local model can do background jobs right now. They are skipped, and nothing was "
            "sent to an online model. Start your local model, or choose a default job model in Settings")
