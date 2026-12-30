"""Fill an unset ``maintenance_model`` from a bot's background-capable model (TASK-3161).

First-run setup creates a bot but never picks a background job model, so a
fresh install ran with summaries, titles and recall off. When the global
``maintenance_model`` is empty, the first bot whose model resolves to an
API-key (with a connected key) or no-auth endpoint picks the default: that
connection's small model (Haiku, a "mini", Flash...) when it lists one, else
the bot's own model. When no bot qualifies, a usable small model on any other
connection (e.g. an API key added during setup) is used. When no small model is
registered (a fresh install: setup's Add key only saves the credential), the
connected keys' live model lists are fetched with the normal provider
discovery and the best small model, else the cheapest chat model (a vendor
like xAI names no small tier, TASK-3814), is registered with the setup
wizard's ``TenantSeeder.register_model`` and used. It is written to the global setting. Subscription (OAuth) endpoints never qualify:
background jobs do not run on subscription logins.

The lookup runs lazily from :func:`runtime_settings.resolve_job_model`, so it
covers a fresh setup and an existing install after an update with no extra
step. ``job_model`` decides which bots' jobs this pick may serve (TASK-4773). A miss is cached briefly so an install with nothing usable doesn't walk
the bot list on every job call.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from types import SimpleNamespace
from typing import Any

log = logging.getLogger(__name__)

SETTING_KEY = "maintenance_model"
#: The models this module registered for itself, so Setup never makes one every
#: bot's chat model by default (TASK-3524). A list, or one ref on older installs.
AUTO_REGISTERED_KEY = "setup.jobs_only_model"
_MISS_TTL_SECONDS = 60.0

_lock = threading.Lock()
_last_miss_at: float | None = None


def reset_cache() -> None:
    global _last_miss_at
    with _lock:
        _last_miss_at = None


def _candidate_bots(config: Any) -> list[Any]:
    """Bots in preference order: the configured default bot first, then by slug."""
    from ..bots import BotManager

    manager = BotManager(config)
    bots = list(manager.list_bots())
    try:
        default = manager.get_default_bot()
    except Exception:
        default = None
    if default is not None:
        bots = [default] + [b for b in bots if b.slug != default.slug]
    return bots


def _usable(config: Any, ref: str, label: str) -> bool:
    """True when background jobs can actually serve ``ref``."""
    from .background_clients import endpoint_api_key, factory_for, resolve_background_model

    try:
        model_def = resolve_background_model(config, ref)
        if not model_def or factory_for(model_def) is None:
            return False
        endpoint_api_key(config, model_def)  # raises when an api-key path has no key
    except Exception as error:
        log.debug("maintenance default: %s (%s) not usable: %s", label, ref, error)
        return False
    if model_def.get("auth_mechanism") != "api-key" and not _answers(config, model_def):
        # A no-auth endpoint (local Ollama, say) that is down would leave jobs
        # silently failing; fall through to a connected keyed provider instead.
        log.info("maintenance default: %s (%s) does not answer; skipped", label, ref)
        return False
    return True


_PROBE_TIMEOUT_SECONDS = 2.0


def _probe_url(config: Any, model_def: dict) -> str | None:
    base = model_def.get("base_url")
    if not base and model_def.get("type") == "ollama":
        base = f"{str(getattr(config, 'OLLAMA_URL', '') or '').rstrip('/')}/v1"
    return f"{str(base).rstrip('/')}/models" if base and str(base).startswith("http") else None


def _answers(config: Any, model_def: dict) -> bool:
    """True when a no-auth endpoint answers HTTP at all (any status) within a short timeout.

    Runs only while choosing a default, never per job call. An endpoint with no
    probeable URL is assumed reachable, as before.
    """
    import httpx

    url = _probe_url(config, model_def)
    if url is None:
        return True
    try:
        httpx.get(url, timeout=_PROBE_TIMEOUT_SECONDS)
    except httpx.HTTPError:
        return False
    return True


def background_ref_for_bot(config: Any, bot: Any) -> str | None:
    """The bot's model ref if background jobs can actually serve it, else None."""
    from ..model_catalog import bot_model_ref

    try:
        ref = bot_model_ref(config, bot)
    except Exception:
        ref = getattr(bot, "default_model", None)
    if not ref or not _usable(config, ref, getattr(bot, "slug", "?")):
        return None
    return ref


# Name markers of a provider's small, cheap tier, best first. Matched against
# the models the connection actually lists, so no model IDs are hardcoded.
_SMALL_MARKERS = ("haiku", "mini", "flash-lite", "flash", "nano", "small", "lite")
# Not plain chat models, so never a job model, whatever tier or price they name.
_NOT_CHAT = re.compile(
    r"(realtime|audio|transcribe|tts|image|imagine|video|search|embed|vision|moderation|multi-agent)")
#: OpenRouter's job model when it has one: in our test it did every job at least as well
#: as Haiku, most for less (TASK-4911). A full match, so no dated or special version.
DEEPSEEK_FLASH = r"deepseek/deepseek-v[\d.]+-flash"
#: OpenRouter's slow, sealed, free and experimental versions of a model.
_ROUTER_VARIANT = re.compile(r":|(?:^|[-_])exp(?:erimental)?(?:[-_]|$)")
_PREMIUM = {"pro", "max", "ultra", "opus", "heavy"}  # only decides between models without a price


def _version_key(key: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", key) if len(n) < 8)  # skip date stamps


def _catalog(config: Any) -> Any:
    ensure_catalog = getattr(config, "ensure_model_catalog", None)
    return ensure_catalog() if callable(ensure_catalog) else None


def _rank_small(endpoints: Any) -> list[str]:
    """Small-tier refs among ``endpoints``: OpenRouter's DeepSeek Flash, then the best marker, newest version first."""
    ranked = []
    for other in endpoints:
        name = other.model.key.lower()
        if "[" in name:
            # A bracketed variant ("claude-haiku-5-5[1m]") is a context alias of
            # the same model; its "1" read as a newer version and won (TASK-3161).
            continue
        if _NOT_CHAT.search(name):
            continue
        if other.access_path.vendor == "openrouter":
            upstream = (other.upstream_model_id or name).lower()
            if _ROUTER_VARIANT.search(upstream):
                continue
            if re.fullmatch(DEEPSEEK_FLASH, upstream):
                ranked.append((-1, _version_key(upstream), other.ref))
                continue
        tokens = re.split(r"[^a-z0-9]+", name)
        joined = "-".join(tokens)
        for rank, marker in enumerate(_SMALL_MARKERS):
            if marker in tokens or f"-{marker}-" in f"-{joined}-":
                ranked.append((rank, _version_key(name), other.ref))
                break
    # Newest first: (5, 4) beats (5,); negating then ascending would put (5,) first.
    ranked.sort(key=lambda r: r[1], reverse=True)
    ranked.sort(key=lambda r: r[0])  # stable: marker rank wins, version order kept within it
    return [r for *_x, r in ranked]


def small_siblings(config: Any, ref: str) -> list[str]:
    """Small-tier models on the same connection as ``ref``, best (newest) first."""
    catalog = _catalog(config)
    if catalog is None:
        return []
    try:
        endpoint = catalog.resolve_endpoint(ref, harness="background")
    except Exception:
        return []
    path_key = endpoint.access_path.key
    return _rank_small(e for e in catalog.endpoints() if e.access_path.key == path_key)


def small_models_anywhere(config: Any) -> list[str]:
    """Small-tier models on any connection, best first (for when no bot's connection can serve jobs)."""
    catalog = _catalog(config)
    if catalog is None:
        return []
    try:
        return _rank_small(catalog.endpoints())
    except Exception:
        return []


def find_background_model(config: Any) -> str | None:
    """Prefer the small model on the first usable bot's connection, else that bot's model.

    When no bot's connection can serve background jobs (every bot is on a
    subscription login, say, and an API key was added separately), fall back to
    a usable small model on any other connection, unless every bot is local.
    """
    from .jobs.job_model import allowed_companies, find_local_model

    bots = _candidate_bots(config)
    for bot in bots:
        ref = background_ref_for_bot(config, bot)
        if ref:
            for small in small_siblings(config, ref):
                if small == ref or _usable(config, small, "small sibling"):
                    return small
            return ref
    if bots and all(allowed_companies(config, bot) is not None for bot in bots):
        return find_local_model(config, bots)  # nobody here uses an online model (TASK-4773)
    for small in small_models_anywhere(config):
        if _usable(config, small, "other connection"):
            return small
    return register_model_from_live_lists(config)


# access_paths.vendor -> discovery provider alias (service.model_discovery).
_DISCOVERY_ALIAS = {"openrouter": "openrouter", "openai": "openai", "anthropic": "anthropic",
                    "xai": "grok", "kimi": "kimi",
                    "moonshot": "moonshot", "zai": "zai"}
_DEFAULT_CONTEXT_WINDOW = 128_000  # only when discovery omits a context length


def _keyed_paths(config: Any) -> list[tuple[str, str]]:
    """(access path key, vendor) of api-key routes with discovery: those without models first, then chat-completions."""
    from sqlalchemy import text

    from .dependencies import get_model_catalog_engine

    engine = get_model_catalog_engine(config)
    if engine is None:
        return []
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT a.key, a.vendor FROM access_paths a
            WHERE a.auth_mechanism = 'api-key'
            ORDER BY EXISTS (SELECT 1 FROM model_endpoints e WHERE e.access_path_id = a.id),
                     (a.protocol = 'chat-completions') DESC, a.key
        """)).all()
    return [(r[0], r[1]) for r in rows if r[1] in _DISCOVERY_ALIAS]


def _connected(config: Any, path_key: str) -> bool:
    from ..providers.registry import access_path_connections

    connection = access_path_connections(config, [path_key]).get(path_key)
    return bool(connection and connection.get("connected"))


def _reload_catalog(config: Any) -> None:
    try:
        from .model_catalog_reload import reload_model_catalog

        reload_model_catalog()  # also refreshes the running service's model list
    except Exception:
        from ..model_catalog import ModelCatalogStore
        from .dependencies import get_model_catalog_engine

        config.install_model_catalog(ModelCatalogStore(get_model_catalog_engine(config)).load())


def auto_registered(value: Any) -> set[str]:
    """The refs in a stored ``AUTO_REGISTERED_KEY``."""
    refs = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    return {ref for ref in refs if isinstance(ref, str)}


def _mark_auto_registered(config: Any, ref: str) -> None:
    try:
        from ..runtime_settings import RuntimeSettingsStore

        store = RuntimeSettingsStore(config)
        known = auto_registered(store.get_value("global", "*", AUTO_REGISTERED_KEY))
        store.set_value("global", "*", AUTO_REGISTERED_KEY, sorted(known | {ref}))
    except Exception as error:
        log.warning("could not record %s as jobs-only: %s", ref, error)


def _live_rows(config: Any, path_key: str, vendor: str) -> dict[str, dict]:
    """The connection's live model list by id, or empty when it can't be read."""
    from .model_discovery import discover_models

    try:
        listed = discover_models(_DISCOVERY_ALIAS[vendor], config)
    except Exception as error:
        log.info("maintenance default: could not list %s models: %s", path_key, error)
        return {}
    # Skip variant ids (":free", ":beta"...): rate-limited or preview tiers.
    return {r["id"]: r for r in listed if r.get("id") and ":" not in r["id"]}


def _small_ids(rows: dict[str, dict], vendor: str) -> list[str]:
    path = SimpleNamespace(vendor=vendor)
    return _rank_small(SimpleNamespace(ref=i, model=SimpleNamespace(key=i), upstream_model_id=i, access_path=path)
                       for i in rows)


def _cheapest_ids(rows: dict[str, dict]) -> list[str]:
    """Chat models by listed price, unpriced ones last; ties go to a non-reasoning model, then the newest."""
    ids = [i for i in rows if not _NOT_CHAT.search(i.lower())]
    ids.sort(key=lambda i: _version_key(i.lower()), reverse=True)

    def cost(model_id: str) -> tuple:
        name = model_id.lower()
        price = rows[model_id].get("text_price")
        premium = bool(_PREMIUM & set(re.split(r"[^a-z0-9]+", name)))
        return (price is None, price or 0, premium, "non-reasoning" not in name)

    return sorted(ids, key=cost)  # stable: newest first within a tie


def _register(config: Any, path_key: str, vendor: str, row: dict) -> str | None:
    from ..seeding.engine import TenantSeeder

    model_id = row["id"]
    result = TenantSeeder(config).register_model(
        vendor=vendor, model_id=model_id, access_path_key=path_key,
        display_name=row.get("description") or model_id,
        context_window=int(row.get("context_length") or _DEFAULT_CONTEXT_WINDOW),
    )
    _reload_catalog(config)
    ref = f"{model_id}@{path_key}"
    if result["endpoints"]["created"]:
        # One the owner already had stays offered as a chat model.
        log.info("maintenance default: registered %s from the live model list", ref)
        _mark_auto_registered(config, ref)
    return ref if _usable(config, ref, "live list model") else None


def _register_haiku(config: Any, path_key: str, vendor: str, rows: dict[str, dict], small: list[str]) -> None:
    """Narrator only ever picks a Haiku by itself, so one listed beside the job model is added too."""
    haiku = next((i for i in small if "haiku" in i.lower()), None)
    if haiku is None:
        return
    try:
        _register(config, path_key, vendor, rows[haiku])
    except Exception as error:  # the jobs have their model either way
        log.warning("could not register %s for Narrator: %s", haiku, error)


def register_model_from_live_lists(config: Any) -> str | None:
    """Register and return a job model from the connected keys' live lists.

    A small model on any connection wins; else the cheapest chat model on the
    first connection that has one.
    """
    try:
        paths = _keyed_paths(config)
    except Exception as error:
        log.debug("maintenance default: access path lookup failed: %s", error)
        return None
    lists = []
    for path_key, vendor in paths:
        if not _connected(config, path_key):
            continue
        rows = _live_rows(config, path_key, vendor)
        small = _small_ids(rows, vendor)
        for model_id in small[:1]:
            ref = _register(config, path_key, vendor, rows[model_id])
            if ref:
                if "haiku" not in model_id.lower():
                    _register_haiku(config, path_key, vendor, rows, small)
                return ref
        lists.append((path_key, vendor, rows))
    for path_key, vendor, rows in lists:
        for model_id in _cheapest_ids(rows)[:1]:
            ref = _register(config, path_key, vendor, rows[model_id])
            if ref:
                log.info("maintenance default: %s names no small model; using its cheapest, %s", path_key, ref)
                return ref
    return None


def ensure_default_maintenance_model(config: Any) -> str | None:
    """Return a usable model ref after storing it globally, or None when none exists."""
    global _last_miss_at
    with _lock:
        if _last_miss_at is not None and time.monotonic() - _last_miss_at < _MISS_TTL_SECONDS:
            return None
        try:
            ref = find_background_model(config)
        except Exception as error:
            log.warning("maintenance default lookup failed: %s", error)
            ref = None
        if not ref:
            _last_miss_at = time.monotonic()
            return None
        _last_miss_at = None
    try:
        from ..runtime_settings import RuntimeSettingsStore

        stored = RuntimeSettingsStore(config).set_value_if_unset("global", "*", SETTING_KEY, ref)
        if stored != ref:
            # Someone set it explicitly while we looked; their choice holds.
            return stored or None
        log.info("maintenance_model was unset; defaulted to %s", ref)
    except Exception as error:
        # Still serve this call; the next resolve retries the write.
        log.warning("could not store default maintenance_model %s: %s", ref, error)
    return ref
