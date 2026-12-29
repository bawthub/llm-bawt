"""Reading and changing the lists of always-ready tools (TASK-4143).

Behind ``/v1/bots/{slug}/ready-tools`` and ``/v1/ready-tools``. The rules are in
:mod:`llm_bawt.ready_tools`; this adds which bots a list reaches, the checks on
a change, the live tool lists and plain names.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text

from .. import ready_tools as rules
from ..bot_tags import BehaviorTag, grants
from ..bot_tags.capabilities import COORDINATE
from ..bot_tags.store import BotTagStore
from ..bot_types import durable_agent_backend, is_chat_bot
from ..integrations.bawthub_mcp.client import BawtHubMcpClient, BawtHubMcpToolError, parse_allowlist
from ..integrations.mcp_servers.service import McpServers, failure_reason
from ..integrations.mcp_servers.tools import RemoteMcpTools, split_tool_name
from ..model_catalog import ModelResolutionError
from ..ready_tools.titles import TOOL_TITLES
from ..runtime_setting_resolution import resolve_bot_runtime_setting
from ..runtime_settings import RuntimeSettingsResolver
from ..task_turn_context import mint_task_turn_context
from ..tools.definitions import SETTING_GATED_TOOLS
from ..working_memory.policy import WorkingMemoryPolicy

logger = logging.getLogger(__name__)

BAWTHUB = "bawthub"
CHAT_HARNESS, CLAUDE_HARNESS = "chat", "claude-code"
#: The two defaults by their public name, and their key in the shared lists.
DEFAULTS = {"chat": rules.CHAT, "claude": rules.CLAUDE}
#: Servers Claude Code loads by itself. It can preload one whole or not at all,
#: never a single tool, so their tools can't be on a list.
DIRECT_SERVERS = {"playwright": "Playwright", "crawl4ai": "Crawl4AI"}
DIRECT_REASON = "Claude Code loads this server itself and can't keep just one of its tools ready."
CODEX_REASON = "Codex decides for itself which tools to load, so a list can't be set for it."
OTHER_REASON = "This bot's program doesn't support a list of ready tools."
TOOLS_OFF_REASON = "Tools are turned off for this bot."
UNTRUSTED_WARNING = ("Its tool descriptions come from outside, so while one of these is ready "
                     "a chat bot can't save memories.")
#: Tools that refuse every bot without this standing, so they aren't offered to it.
APPROVER_TOOLS = frozenset({"ops_approvals_list", "ops_approvals_get", "ops_approval_resolve"})
GATE_REASONS = {"_companion_memory_on": "Memory is off for this bot.",
                "_chat_working_memory_on": "Working memory is off for this bot.",
                "_web_search_on": "Web search is off for this bot."}
LOOKUP_DAYS = 30
_SENTENCE = re.compile(r"(?<=[.!?])\s")


class ReadyToolsError(ValueError):
    """A change that can't be saved; the message is for the person asking."""


class NoSuchTarget(LookupError):
    """No such bot, tag or default."""


def normalize(name: str) -> str:
    """The stored form of a tool name, also given as a Claude name (``mcp__server__tool``)."""
    name = name.strip().removeprefix("mcp__")
    return name.removeprefix(f"{BAWTHUB}__")


def _normalized(listed: Iterable[str]) -> list[str]:
    return sorted({normalize(n) for n in listed})


@dataclass(frozen=True)
class Target:
    """What a tool list belongs to: one bot, a tag, or the default for a kind of bot."""

    kind: str  # "bot", "tag" or "default"
    slug: str
    profile: Any = None

    @property
    def key(self) -> str:
        """Its key in the shared lists (tags and defaults only)."""
        return DEFAULTS[self.slug] if self.kind == "default" else self.slug


class ReadyToolsAdmin:
    """Every ready-tools list, read and changed for one request."""

    def __init__(self, config: Any, profiles: Any, *, servers: McpServers | None = None):
        self.config = config
        self.profiles = profiles
        self.settings = RuntimeSettingsResolver(config, cache_ttl_seconds=0).store
        self.engine = self.settings.engine
        self.tags = BotTagStore(self.engine)
        self._servers = servers

    @property
    def servers(self) -> McpServers:
        if self._servers is None:
            self._servers = McpServers(self.config)
        return self._servers

    # --- targets -------------------------------------------------------------

    def bot(self, slug: str) -> Target:
        profile = self.profiles.get(slug)
        if profile is None:
            raise NoSuchTarget(f"No bot called {slug!r}")
        return Target("bot", profile.slug, profile)

    def tag(self, slug: str) -> Target:
        if slug in rules.RESERVED or not any(t.slug == slug for t in self.tags.catalog()):
            raise NoSuchTarget(f"No tag called {slug!r}")
        return Target("tag", slug)

    @staticmethod
    def default(kind: str) -> Target:
        if kind not in DEFAULTS:
            raise NoSuchTarget("The defaults are 'chat' and 'claude'")
        return Target("default", kind)

    @staticmethod
    def harness(profile: Any) -> str:
        if is_chat_bot(profile):
            return CHAT_HARNESS
        return durable_agent_backend(profile) or str(profile.agent_backend or profile.harness)

    def unsupported(self, profile: Any) -> str | None:
        harness = self.harness(profile)
        if harness == CHAT_HARNESS:
            return None if profile.uses_tools else TOOLS_OFF_REASON
        if harness == CLAUDE_HARNESS:
            return None
        return CODEX_REASON if harness == "codex" else OTHER_REASON

    def _local_model(self, profile: Any) -> bool:
        if self.harness(profile) != CLAUDE_HARNESS or not profile.default_model:
            return False
        try:  # by its own harness: Ollama serves one model two ways, so its bare name isn't one entry
            model = self.config.resolve_model(profile.default_model, harness=profile.harness, default={})
        except ModelResolutionError:
            return False
        return (model or {}).get("access_path_provider") == "local"

    # --- reading -------------------------------------------------------------

    def _shared(self) -> dict[str, Any]:
        value = self.settings.get_value("global", "*", rules.SHARED_KEY)
        return value if isinstance(value, dict) else {}

    def _own(self, slug: str) -> Any:
        return self.settings.get_value("bot", slug, rules.OWN_KEY)

    def _combine(self, profile: Any, shared: Any, own: Any, tags: Iterable[str]) -> rules.ReadyTools:
        return rules.combine(shared, own, tags, chat=self.harness(profile) == CHAT_HARNESS,
                             local_model=self._local_model(profile))

    def bot_summary(self, target: Target) -> dict[str, Any]:
        """The bot's combined list, where each tool comes from, and its own changes."""
        profile, reason = target.profile, self.unsupported(target.profile)
        own = self._own(target.slug)
        picks, off = rules.own_lists(own)
        ready = self._combine(profile, self._shared(), own, self.tags.tags_for(target.slug))
        chat = self.harness(profile) == CHAT_HARNESS
        return {
            "bot": target.slug, "kind": "chat" if chat else "claude", "supported": reason is None,
            "reason": reason, "local_model": self._local_model(profile), "max": rules.MAX_READY,
            "tools": [] if reason else [
                {"name": name, **dict(zip(("title", "summary"), _named(name))), "sources": list(sources),
                 "on": name not in ready.off}
                for name, sources in ready.sources.items()],
            "left_out": [] if reason else list(ready.left_out),
            "changed": bool(picks or off),
        }

    def shared_summary(self) -> dict[str, Any]:
        """The two defaults and every tag's list."""
        shared = self._shared()
        return {
            "max": rules.MAX_READY,
            "defaults": {name: {"tools": sorted(rules.shared_list(shared, key)), "changed": key in shared}
                         for name, key in DEFAULTS.items()},
            "tags": {tag: sorted(listed) for tag, listed in rules.tag_lists(shared).items()},
        }

    # --- changing ------------------------------------------------------------

    def locked(self, write: Callable[[], Any]) -> Any:
        # One writer at a time, so two quick changes both land.
        with self.engine.connect() as conn:
            rules.lock(conn)
            return write()

    def change_bot(self, target: Target, *, add: Iterable[str] = (), remove: Iterable[str] = (),
                   switch_off: Iterable[str] = (), switch_on: Iterable[str] = ()) -> None:
        """Change one bot's picks and switches.

        A tool its default or a tag already gives isn't stored as a pick:
        adding it switches it on, and removing it switches it off.
        """
        if reason := self.unsupported(target.profile):
            raise ReadyToolsError(reason)
        shared, tags = self._shared(), self.tags.tags_for(target.slug)
        own = self._own(target.slug)
        before = self._combine(target.profile, shared, own, tags)
        inherited = self._combine(target.profile, shared, None, tags).sources
        picks, off = (set(listed) for listed in rules.own_lists(own))
        on, gone = {*_normalized(add), *_normalized(switch_on)}, {*_normalized(remove), *_normalized(switch_off)}
        for name in sorted(on - inherited.keys() - picks):
            self._check_name(target, name)
        off = (off | (gone & inherited.keys())) - on
        picks = (picks | (on - inherited.keys())) - gone
        after = {"add": sorted(picks), "off": sorted(off)}
        combined = self._combine(target.profile, shared, after, tags)
        if combined.wanted > max(rules.MAX_READY, before.wanted):
            raise ReadyToolsError(self._too_many(target.profile, combined))
        if picks or off:
            self.settings.set_value("bot", target.slug, rules.OWN_KEY, after)
        else:
            self.settings.delete_value("bot", target.slug, rules.OWN_KEY)

    def reset_bot(self, target: Target) -> None:
        self.settings.delete_value("bot", target.slug, rules.OWN_KEY)

    def change_shared(self, target: Target, *, tools: Iterable[str] | None = None, add: Iterable[str] = (),
                      remove: Iterable[str] = (), reset: bool = False) -> list[str]:
        """Change a tag's list or a default; returns the bots it reaches."""
        shared, key = self._shared(), target.key
        current = rules.shared_list(shared, key)
        after = dict(shared)
        if reset:
            after.pop(key, None)
        else:
            wanted = _normalized(tools) if tools is not None else sorted(
                {*current, *_normalized(add)} - set(_normalized(remove)))
            for name in wanted:
                if name not in current:
                    self._check_name(target, name)
            after[key] = wanted
            if target.kind == "tag" and not wanted:
                after.pop(key)
        reached = self._reached(target)
        for profile, tags in reached:
            own = self._own(profile.slug)
            combined = self._combine(profile, after, own, tags)
            if combined.wanted > max(rules.MAX_READY, self._combine(profile, shared, own, tags).wanted):
                raise ReadyToolsError(self._too_many(profile, combined))
        if after:
            self.settings.set_value("global", "*", rules.SHARED_KEY, after)
        else:
            self.settings.delete_value("global", "*", rules.SHARED_KEY)
        return [profile.slug for profile, _tags in reached]

    @staticmethod
    def _too_many(profile: Any, combined: rules.ReadyTools) -> str:
        return (f"That would give {profile.name or profile.slug} {combined.wanted} ready tools. "
                f"A bot can have at most {rules.MAX_READY}.")

    def _reached(self, target: Target) -> list[tuple[Any, list[str]]]:
        """Every bot whose combined list the target is part of, with its tags."""
        if target.kind == "bot":
            return [(target.profile, self.tags.tags_for(target.slug))]
        by_bot = self.tags.tags_by_bot()
        found = []
        for profile in self.profiles.list_all():
            tags = by_bot.get(profile.slug, [])
            harness = self.harness(profile)
            if target.kind == "tag":
                hit = target.slug in tags and harness in (CHAT_HARNESS, CLAUDE_HARNESS)
            else:
                hit = harness == (CHAT_HARNESS if target.slug == "chat" else CLAUDE_HARNESS)
            if hit and not self._local_model(profile):
                found.append((profile, tags))
        return found

    def _granted(self, target: Target) -> list[Any]:
        """The connected servers whose tools this list can hold."""
        if target.kind == "bot":
            return self.servers.granted(target.slug)
        return self.servers.store.servers_for("", [target.slug]) if target.kind == "tag" else []

    def _check_name(self, target: Target, name: str) -> None:
        if name in TOOL_TITLES:
            return
        parts = split_tool_name(name)
        if parts and parts[0] in DIRECT_SERVERS:
            raise ReadyToolsError(DIRECT_REASON)
        if parts and any(s.slug == parts[0] for s in self._granted(target)):
            return
        who = {"bot": "This bot has", "tag": "Bots with this tag have", "default": "These bots have"}[target.kind]
        raise ReadyToolsError(f"{who} no tool called {name!r}")

    # --- what a list can hold ------------------------------------------------

    def _switched_off(self, target: Target) -> dict[str, str]:
        """Tools a chat bot's own settings switch off, with why."""
        profile = target.profile
        if profile is None or self.harness(profile) != CHAT_HARNESS:
            return {}
        on = {
            "_companion_memory_on": lambda: bool(profile.requires_memory) and resolve_bot_runtime_setting(
                self.config, profile.slug, "companion_memory") is True,
            "_chat_working_memory_on": lambda: WorkingMemoryPolicy(self.engine).describe(profile.slug).tools_allowed,
            "_web_search_on": lambda: bool(profile.uses_search),
        }
        return {name: GATE_REASONS[gate] for gate, gated in SETTING_GATED_TOOLS.items()
                if not on[gate]() for name in gated}

    def _not_permitted(self, target: Target) -> frozenset[str]:
        """Tools that would refuse every call from these bots."""
        tags = set(self.tags.tags_for(target.slug)) if target.kind == "bot" else (
            {target.slug} if target.kind == "tag" else set())
        if BehaviorTag.PRIVATE in tags:  # holds no role's standing
            tags = set()
        with self.engine.connect() as conn:
            manager = tags & grants.manager_roles(conn, grants.read_manager_capability(conn))
            coordinator = tags & grants.manager_roles(conn, COORDINATE)
        return frozenset().union(
            () if BehaviorTag.APPROVE_OPS in tags else APPROVER_TOOLS, () if manager else {"bots_grant_set"},
            () if coordinator else {"home_look_at"})

    def _bawthub_tools(self, target: Target) -> list:
        # A signed identity only to ask the server what it lists.
        capability = mint_task_turn_context(
            session_id=str(uuid.uuid4()), turn_id=f"turn-{uuid.uuid4().hex}",
            trigger_message_id=str(uuid.uuid4()), bot_id=target.slug if target.kind == "bot" else "tool-list",
            user_id="tool-list", identity_only=True)
        allowlist = None
        if target.profile is not None and self.harness(target.profile) == CHAT_HARNESS:
            allowlist = parse_allowlist(RuntimeSettingsResolver(self.config, bot_id=target.slug).resolve(
                "bawthub_mcp_tool_allowlist"))
        return BawtHubMcpClient(self.config.MCP_SERVER_URL, allowlist).catalog(capability)

    def _lookups(self, bots: list[str]) -> Counter[str]:
        """How often these bots looked each tool up by its exact name lately."""
        with self.engine.connect() as conn:
            rows = conn.execute(text(
                "SELECT arguments_json FROM tool_call_records WHERE bot_id = ANY(:bots) "
                "AND tool_name IN ('ToolSearch', 'tool_search') "
                f"AND created_at > now() - interval '{LOOKUP_DAYS} days'"), {"bots": bots}).scalars().all()
        found: Counter[str] = Counter()
        for raw in rows:
            try:
                query = str(json.loads(raw or "{}").get("query") or "").strip()
            except (ValueError, AttributeError):
                continue
            if query.lower().startswith("select:"):
                found.update({normalize(n) for n in query[7:].split(",") if n.strip()})
        return found

    def catalog(self, target: Target, *, private_too: bool = False) -> dict[str, Any]:
        """Every tool the list can hold, by server, asked of each server now.

        ``off`` says why a tool the bot's settings switch off isn't there.
        What a private bot looks up is counted only when ``private_too``.
        """
        if target.profile is not None and (reason := self.unsupported(target.profile)):
            return {"supported": False, "reason": reason, "servers": [], "off": {}, "lookup_days": LOOKUP_DAYS}
        off = self._switched_off(target)
        hidden = self._not_permitted(target) | off.keys()
        bots = [(p.slug, tags) for p, tags in self._reached(target)]
        lookups = self._lookups([slug for slug, tags in bots if private_too or BehaviorTag.PRIVATE not in tags])

        def row(tool: Any, title: str, summary: str) -> dict[str, Any]:
            size = len(json.dumps([tool.name, tool.description, tool.input_schema], ensure_ascii=False))
            return {"name": tool.name, "title": title, "summary": summary, "tokens": round(size / 4),
                    "lookups": lookups[tool.name]}

        def server(slug: str, name: str, **extra: Any) -> dict[str, Any]:
            return {"id": slug, "name": name, "status": "ok", "reason": None, "warning": None, "tools": [], **extra}

        def bawthub() -> dict[str, Any]:
            try:
                tools = self._bawthub_tools(target)
            except BawtHubMcpToolError as error:
                logger.warning("Ready tools: %s", error)
                return server(BAWTHUB, "BawtHub", status="unavailable", reason="BawtHub's tools didn't answer.")
            return server(BAWTHUB, "BawtHub", tools=_by_title(
                row(t, *(TOOL_TITLES.get(t.name) or (_readable(t.name), _first(t.description))))
                for t in tools if t.name not in hidden))

        def connected(granted: Any) -> dict[str, Any]:
            chat = target.kind == "tag" or self.harness(target.profile) == CHAT_HARNESS
            base = {"warning": UNTRUSTED_WARNING if chat else None}
            down = {**base, "status": "unavailable"}
            try:
                live = self._live(target, granted)
                if live is None:
                    return server(granted.slug, granted.name, **down, reason="It needs you to sign in again.")
                tools = RemoteMcpTools(lambda: self.servers, target.slug).catalog(live)
            except Exception as error:  # noqa: BLE001 - reported, never hidden
                return server(granted.slug, granted.name, **down, reason=failure_reason(error)[1])
            return server(granted.slug, granted.name, **base, tools=_by_title(
                row(t, _readable(split_tool_name(t.name)[1]), _first(t.description.removeprefix(f"[{granted.name}] ")))
                for t in tools))

        jobs: list[Callable[[], dict[str, Any]]] = [bawthub]
        jobs += [lambda s=s: connected(s) for s in self._granted(target)]
        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            servers = list(pool.map(lambda job: job(), jobs))
        return {"supported": True, "reason": None, "servers": servers, "off": off, "lookup_days": LOOKUP_DAYS}

    def _live(self, target: Target, granted: Any) -> Any:
        """The server with its credential, or None when it's signed out."""
        if target.kind == "bot":
            return self.servers.resolve_one(target.slug, granted.slug)
        return next((s for s in self.servers.resolve_for_bot("", [target.slug]) if s.slug == granted.slug), None)


def _named(name: str) -> tuple[str, str | None]:
    """A listed tool's plain name and summary; a connected server's summary comes with its live list."""
    parts = split_tool_name(name)
    return TOOL_TITLES.get(name) or (_readable(parts[1] if parts else name), None)


def _readable(name: str) -> str:
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").replace("-", " ").strip()
    return words[:1].upper() + words[1:]


def _first(description: str) -> str:
    return _SENTENCE.split((description or "").strip(), 1)[0][:200]


def _by_title(tools: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(tools, key=lambda t: t["title"].casefold())
