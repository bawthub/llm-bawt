"""Which model setup recommends for a connection, and what to call it (TASK-4077).

Setup never shows a newcomer a catalog. For each connection this module names
one model and, when there is a real difference to explain, one alternative.
The rules match model families in the connection's live list, so a new release
needs no change here.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..media.models import spaced_gpt
from .maintenance_default import DEEPSEEK_FLASH, _NOT_CHAT, _cheapest_ids, _version_key

GB = 1024 ** 3
#: Room a local model needs beside its weights, for the conversation itself.
WORKING_ROOM = 1.2


@dataclass(frozen=True)
class Family:
    pattern: str
    reason: str


@dataclass(frozen=True)
class Connection:
    """One provider account as setup sees it."""
    provider_id: str
    access_key: str
    vendor: str
    #: Provider alias of ``service.model_discovery``.
    listing: str
    #: What a reply costs: "claude-plan", "chatgpt-plan", "openrouter", "key" or "local".
    billing: str
    default: Family | None = None
    alternative: Family | None = None


_CAPABLE = "The most capable everyday model on your plan."
_LASTS = "Quicker, and your plan lasts longer."
_EVERYDAY = "Good at everyday work."
_HARDER = "Better at hard work. Costs more per reply."
_NEWEST = "The company's newest everyday model."
_QUICKER = "Quicker, and costs less per reply."

_CLAUDE_PLAN = (Family(r"claude-opus-[\d-]+", _CAPABLE), Family(r"claude-sonnet-[\d-]+", _LASTS))
_CHATGPT_PLAN = (Family(r"gpt-[\d.]+-astra", _CAPABLE), Family(r"gpt-[\d.]+-sol", _LASTS))

CONNECTIONS: Mapping[str, Connection] = {c.provider_id: c for c in (
    Connection("claude", "anthropic-oauth", "anthropic", "claude", "claude-plan", *_CLAUDE_PLAN),
    # The long-lived token serves the same route, but can't always read the plan's list.
    Connection("claude-setup-token", "anthropic-oauth", "anthropic", "claude-curated", "claude-plan", *_CLAUDE_PLAN),
    Connection("codex", "openai-oauth", "openai", "codex", "chatgpt-plan", *_CHATGPT_PLAN),
    Connection("chatgpt-app", "openai-chatgpt-app", "openai", "chatgpt-app", "chatgpt-plan", *_CHATGPT_PLAN),
    Connection("openrouter", "openrouter-chat", "openrouter", "openrouter", "openrouter",
               Family(DEEPSEEK_FLASH, "Good at everyday work, and a cent or less per reply in our test."),
               Family(r"anthropic/claude-sonnet-[\d.]+", _HARDER)),
    Connection("anthropic-api", "anthropic-api", "anthropic", "anthropic", "key",
               Family(r"claude-sonnet-[\d-]+", _EVERYDAY), Family(r"claude-opus-[\d-]+", _HARDER)),
    Connection("openai-api", "openai-responses", "openai", "openai", "key",
               Family(r"gpt-[\d.]+-astra", "OpenAI's most capable everyday model."),
               Family(r"gpt-[\d.]+-sol", _QUICKER)),
    Connection("xai", "xai-responses", "xai", "grok", "key", Family(r"grok-[\d.]+", _NEWEST)),
    Connection("kimi-coding", "kimi-coding-chat", "kimi", "kimi", "key",
               Family(r"kimi-(?:for-coding|k[\d.]+)", _NEWEST)),
    Connection("moonshot", "moonshot-anthropic", "moonshot", "moonshot", "key",
               Family(r"kimi-k[\d.]+(?:-pro)?", _NEWEST), Family(r"kimi-k[\d.]+-(?:turbo|flash)", _QUICKER)),
    Connection("zai", "zai-anthropic", "zai", "zai", "key",
               Family(r"glm-[\d.]+", _NEWEST), Family(r"glm-[\d.]+-flash", _QUICKER)),
    Connection("ollama", "ollama-anthropic", "local", "ollama", "local"),
    Connection("llama-server", "llama-server", "local", "llama-server", "local"),
)}


@dataclass(frozen=True)
class Pick:
    model_id: str
    reason: str


def _newest(family: Family | None, rows: Mapping[str, dict]) -> Pick | None:
    if family is None:
        return None
    ids = [i for i in rows if re.fullmatch(family.pattern, i.lower())]
    return Pick(max(ids, key=lambda i: _version_key(i.lower())), family.reason) if ids else None


def recommend(connection: Connection, rows: Mapping[str, dict], facts: Mapping[str, Any] | None = None) -> list[Pick]:
    """The recommended model first, then at most one alternative. Empty when nothing can chat."""
    if connection.billing == "local":
        return _recommend_local(rows, facts or {})
    chat = {i: row for i, row in rows.items() if not _NOT_CHAT.search(i.lower()) and "[" not in i and ":" not in i}
    if not chat:
        return []
    first = _newest(connection.default, chat)
    if first is None:
        # The family was renamed: take the newest model there is rather than none.
        first = Pick(max(chat, key=lambda i: _version_key(i.lower())), _NEWEST)
    second = _newest(connection.alternative, chat)
    if second is None and connection.alternative is None:
        price = chat[first.model_id].get("text_price")
        cheapest = _cheapest_ids(chat)[0]
        if price and (chat[cheapest].get("text_price") or price) < price:
            second = Pick(cheapest, _QUICKER)
    return [first] if second is None or second.model_id == first.model_id else [first, second]


def _recommend_local(rows: Mapping[str, dict], facts: Mapping[str, Any]) -> list[Pick]:
    """The largest model that fits this computer; a bot needs one that can use tools."""
    usable = {i: r for i, r in rows.items() if not r.get("remote")}
    usable = {i: r for i, r in usable.items() if r.get("tools")} or usable
    by_size = sorted(usable, key=lambda i: usable[i].get("size_bytes") or 0)
    if not by_size:
        return []
    if len(by_size) == 1:
        return [Pick(by_size[0], "The model you have on this computer.")]
    card = facts.get("graphics_memory_gb") if facts.get("graphics_usable") else None
    budget = card or (facts.get("memory_gb") or 0) / 2
    fits = [i for i in by_size
            if usable[i].get("size_bytes") and usable[i]["size_bytes"] * WORKING_ROOM <= budget * GB]
    if not fits:
        return [Pick(by_size[0], "The smallest of your models, so it should answer soonest."),
                Pick(by_size[1], "Larger and slower.")]
    where = "graphics card" if card else "computer's memory"
    picks = [Pick(fits[-1], f"The largest of your models that fits your {where}.")]
    if len(fits) > 1:
        picks.append(Pick(fits[-2], "Smaller and quicker."))
    return picks


_BRANDS = {"gpt": "GPT", "glm": "GLM", "deepseek": "DeepSeek", "claude": "Claude", "grok": "Grok", "kimi": "Kimi"}


def display_name(model_id: str, row: Mapping[str, Any] | None = None, *, local: bool = False) -> str:
    """A model's readable name: "Claude Opus 5.6", "GPT 6.3 Astra"."""
    if local:
        from .ollama.pull import readable_name

        return readable_name(model_id)
    words = [w for w in re.split(r"[-_]", model_id.split("/")[-1].split("[")[0])
             if w and not (w.isdigit() and len(w) > 3)]  # release dates
    listed = str((row or {}).get("description") or "").split(" · ")[0]
    listed = listed.split(": ", 1)[-1].strip()
    # Some lists describe the model instead of naming it.
    if listed and words and words[0].lower() in listed.lower() and len(listed) <= 48 and not listed.endswith("."):
        return spaced_gpt(listed)
    joined: list[str] = []
    for word in words:
        if joined and word.isdigit() and joined[-1].replace(".", "").isdigit() and len(word) < 3:
            joined[-1] += f".{word}"  # claude-opus-5-6
        else:
            joined.append(word)
    named = [_BRANDS.get(w.lower(), w if any(c.isdigit() for c in w[1:]) and w[0].isupper() else w[:1].upper() + w[1:])
             for w in joined]
    return " ".join(named) or model_id


#: What a model got wrong when we measured it, for setup to say before someone picks it.
#: Only measured models belong here; others stay unmentioned rather than guessed at.
_MEASURED_LIMITS: tuple[tuple[str, str], ...] = (
    # 18 tries with web search ready: 13 searched, 6 answers held up (scores 0 of 6, weather 1 of 6).
    (r"granite-?4\.1[:-]3b(?![a-z0-9])",
     "It can also get scores, weather and news wrong, even when it searches the web."),
)


def measured_limit(model_id: str) -> str | None:
    """The known weak spot of this model, in any of its sizes or file formats."""
    return next((said for pattern, said in _MEASURED_LIMITS if re.search(pattern, model_id.lower())), None)
