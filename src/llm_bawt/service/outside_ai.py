"""Which outside companies' AI this server may send people's words to (TASK-4766).

The iPhone app names them and asks before anything is sent, and asks again when
one is added. So a company is listed as soon as it is connected, whether or not
a bot uses it yet: giving a bot another connected model asks nothing new. The
uses only explain the list. Models on the user's own network are never on it.
"""
from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from ..providers.base import HEALTH_UNCONFIGURED
from ..providers.registry import access_path_connections
from . import maintenance_default
from .jobs import job_model
from .jobs.job_model import LOCAL, ONLINE

_NAMES = {
    "anthropic": "Anthropic", "openai": "OpenAI", "xai": "xAI", "moonshot": "Moonshot AI", "zai": "Z.ai",
    "openrouter": "OpenRouter", "google": "Google", "ollama": "Ollama", "microsoft": "Microsoft Azure",
}
#: Two services of one company.
_SAME = {"kimi": "moonshot"}
_JOBS = {
    "maintenance_model": "background jobs such as chat summaries",
    "maintenance_model_fallback": "background jobs such as chat summaries",
    "extraction_model": "chat summaries",
    "profile_maintenance_model": "profile summaries",
    "web_search_model": "sorting web searches",
    "stt_cleanup_model": "tidying up what you say",
    "narrator_model": "Narrator on calls",
    "subagent_model": "bots' helpers",
}
_WITH_KEY = {
    "openai-api": ("making pictures", "cloud voices"),
    "xai": ("making pictures and videos", "cloud voices"),
}
PRIVATE_BOT = "a private bot"


def company(model_def: dict) -> tuple[str, str]:
    """Id and name of who runs an online model."""
    vendor = str(model_def.get("access_vendor") or model_def.get("type") or "")
    if vendor in ("local", "custom", ""):
        host = (urlsplit(str(model_def.get("base_url") or "")).hostname or "").rstrip(".").lower()
        if vendor == "local" or host == "ollama.com" or host.endswith(".ollama.com"):
            return "ollama", _NAMES["ollama"]
        return f"custom:{host}", host or "A server you added"
    return named(vendor)


def named(vendor: str) -> tuple[str, str]:
    vendor = _SAME.get(vendor, vendor)
    return vendor, _NAMES.get(vendor, vendor)


class _Companies:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.found: dict[str, dict[str, Any]] = {}

    def add(self, who: tuple[str, str], *uses: str, bot: str | None = None) -> None:
        row = self.found.setdefault(who[0], {"id": who[0], "name": who[1], "bots": [], "uses": []})
        if bot and bot not in row["bots"]:
            row["bots"].append(bot)
        row["uses"].extend(use for use in uses if use not in row["uses"])

    def model(self, ref: str | None, *uses: str, bot: str | None = None, harness: str | None = None) -> None:
        model_def = job_model._resolve(self.config, ref, harness)
        if not model_def:
            return
        where = job_model.model_location(self.config, model_def)
        # A server the user added whose address can't be placed might be anyone's.
        if where == ONLINE or (where != LOCAL and model_def.get("access_vendor") == "custom"):
            self.add(company(model_def), *uses, bot=bot)


def outside_ai(config: Any) -> list[dict[str, Any]]:
    """The companies, by name, each with the bots and jobs it serves."""
    from ..integrations.credential_integrations import CredentialIntegrations
    from ..runtime_settings import RuntimeSettingsStore, resolve_job_model

    companies, store = _Companies(config), RuntimeSettingsStore(config)
    for bot in maintenance_default._candidate_bots(config):
        name = PRIVATE_BOT if job_model._is_private(config, bot.slug) else bot.name or bot.slug
        companies.model(job_model._bot_ref(config, bot), bot=name, harness=getattr(bot, "harness", None))
        own = store.get_scope_settings("bot", bot.slug)
        for key in ("narrator_model", "subagent_model"):
            companies.model(own.get(key), _JOBS[key])
        if own.get("live_voice_model"):
            companies.add(named("openai"), "OpenAI Narrator on calls")
    for key, use in _JOBS.items():
        companies.model(resolve_job_model(config, key), use)
    companies.model(config.resolve_summarization_job().get("model"), "chat summaries")
    if store.get_value("global", "*", "live_voice_model"):
        companies.add(named("openai"), "OpenAI Narrator on calls")

    paths = {e.access_path.key: e.access_path.vendor for e in config.ensure_model_catalog().endpoints()}
    paths |= {"openai-api": "openai", "xai-chat": "xai"}  # Their keys also serve pictures and voices.
    for key, state in access_path_connections(config, paths).items():
        if state and state["state"] != HEALTH_UNCONFIGURED and paths[key] not in ("local", "custom"):
            companies.add(named(paths[key]), *_WITH_KEY.get(state["provider_id"], ()))
    if CredentialIntegrations(config).descriptor("azure-speech")["configured"]:
        companies.add(named("microsoft"), "cloud voices")
    return sorted(companies.found.values(), key=lambda row: row["name"].lower())
