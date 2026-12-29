"""A change to a provider's API key that a bot asks for, pinned to what a person sees (TASK-4695).

:func:`plan` names the exact key a change touches and says how to recognise it.
The Approve card shows that plan, and the change runs only while planning it
again gives the same answer. A plan never holds a key, only its last 4.
"""

from __future__ import annotations

from typing import Any

from ..bawthub_auth.secret_store import (
    BOT_PREFIX,
    BawtHubAuthSecretStore,
    SecretUnreadable,
    valid_bot_secret_name,
)
from . import key_accounts
from .account_numbers import account_number, api_key_provider
from .base import AUTH_API_KEY, STATUS_CONNECTED, ConnectionRecord, ProviderAdapter
from .registry import all_adapters

ACTIONS = ("add", "replace", "rename", "remove")
# None is a model provider. Keys that deploy or reach code stay in Settings.
_CATEGORIES = (None, "usage", "search")


class KeyChangeError(ValueError):
    """The change can't be made as asked; the message is for the bot and the user."""


def _offered(config: Any) -> list[ProviderAdapter]:
    return [a for a in all_adapters(config) if a.supports(AUTH_API_KEY) and account_number(a.id) == 1
            and a.descriptor().get("category") in _CATEGORIES]


def find_provider(config: Any, wanted: str) -> ProviderAdapter:
    """The provider these words name: its id, its label or its everyday name ("Anthropic")."""
    want = " ".join(str(wanted or "").split()).casefold()
    offered = _offered(config)
    exact = [a for a in offered if want in (a.id, a.label.casefold())]
    loose = [a for a in offered if want in (a.id.split("-")[0], a.label.casefold().split(" ")[0])]
    # A model key before the same company's usage key.
    found = exact or sorted(loose, key=lambda a: api_key_provider(a.id) is None)
    if not want or not found:
        raise KeyChangeError(f"Unknown provider. Use one of: {', '.join(a.id for a in offered)}")
    return found[0]


def stored_key(engine: Any, secret: str) -> tuple[str, dict[str, Any]]:
    """A bot secret's value, and what tells this version of it apart without showing it."""
    if not valid_bot_secret_name(secret or ""):
        raise KeyChangeError("Give the name of a stored secret, never the key itself")
    store = BawtHubAuthSecretStore(engine)
    try:
        # Value first: one saved in between then shows a newer time than was approved.
        value, info = store.get(BOT_PREFIX + secret), store.info(BOT_PREFIX + secret)
    except SecretUnreadable:
        raise KeyChangeError("That stored secret can't be read") from None
    if not value or info is None:
        # The name isn't repeated: a bot could have put the key itself there.
        raise KeyChangeError("Nothing is stored under that name. Give the name of a stored secret, never the key "
                             "itself; store one with bawt-secret --share")
    return value, {"last4": key_accounts.ending(value.strip()), "saved_at": info.updated_at.isoformat()}


def _state(record: ConnectionRecord | None) -> dict[str, Any]:
    return {"last4": key_accounts.last4(record), "connected_at": record.connected_at if record else None}


def is_planned(planned: dict[str, Any], record: ConnectionRecord | None) -> bool:
    """Whether a key is still the one the plan shows, or its place still free for an add."""
    if planned["action"] == "add":
        return record is None or record.status != STATUS_CONNECTED
    if record is None or key_accounts.is_removed(record) or _state(record) != planned["now"]:
        return False
    several = api_key_provider(planned["key_id"]) is not None
    return not several or key_accounts.name_of(planned["key_id"], record) == planned["key_name"]


def _keys(engine: Any, adapter: ProviderAdapter) -> dict[str, tuple[str, ConnectionRecord]]:
    """The provider's keys by id, each with its name."""
    if api_key_provider(adapter.id) is None:
        record = adapter.store.load(adapter.id)
        connected = record is not None and record.status == STATUS_CONNECTED
        return {adapter.id: (adapter.label, record)} if connected else {}
    with engine.connect() as conn:
        return {key_id: (key_accounts.name_of(key_id, record), record)
                for key_id, record in key_accounts.siblings(conn, adapter.id).items()}


def _one_line(name: str) -> str:
    return " ".join(str(name or "").split())


def plan(config: Any, engine: Any, *, action: str, provider: str, key_name: str = "", new_name: str = "",
         secret: str | None = "") -> dict[str, Any]:
    """The change in full, or :class:`KeyChangeError`. ``secret=None`` leaves the new key out (the form has it)."""
    if action not in ACTIONS:
        raise KeyChangeError(f"action must be one of: {', '.join(ACTIONS)}")
    adapter = find_provider(config, provider)
    several = api_key_provider(adapter.id) is not None
    keys = _keys(engine, adapter)
    wanted = _one_line(key_name)
    out: dict[str, Any] = {"action": action, "provider_id": adapter.id, "provider": adapter.label}
    if action in ("add", "replace") and secret is not None:
        out["new_key"] = stored_key(engine, secret)[1]

    if action == "add":
        if not several:
            if keys:
                raise KeyChangeError(f"{adapter.label} already has a key. Use action=replace")
            return {**out, "key_id": adapter.id, "key_name": adapter.label}
        first = keys.get(adapter.id)
        free = first is None or first[1].status != STATUS_CONNECTED
        try:
            name = key_accounts.checked_name(
                wanted, {key_id: record for key_id, (_name, record) in keys.items()}, adapter.id if free else "")
        except key_accounts.KeyNameError as error:
            have = ", ".join(name for name, _record in keys.values()) or "none yet"
            raise KeyChangeError(f"{error} {adapter.label} keys: {have}") from None
        return {**out, "key_id": None, "key_name": name}

    matches = [key_id for key_id, (name, _record) in keys.items()
               if not several or wanted.casefold() in (name.casefold(), key_id)]
    if not wanted and len(keys) == 1:
        matches = list(keys)
    if len(matches) != 1:
        have = ", ".join(name for name, _record in keys.values()) or "none"
        raise KeyChangeError(f"Say which {adapter.label} key with key_name. It has: {have}")
    key_id = matches[0]
    name, record = keys[key_id]
    out |= {"key_id": key_id, "key_name": name, "now": _state(record)}
    if action == "rename":
        if not several:
            raise KeyChangeError(f"{adapter.label} has one key, without a name")
        try:
            out["new_name"] = key_accounts.checked_name(
                new_name, {other: found for other, (_name, found) in keys.items()}, key_id)
        except key_accounts.KeyNameError as error:
            raise KeyChangeError(str(error)) from None
    return out


def _ends(last4: str | None) -> str:
    return f"ends in {last4}" if last4 else "too short to show its end"


def _which(planned: dict[str, Any]) -> str:
    """'the Anthropic key "Account 1"', or 'the Tavily key' for a provider with only one."""
    named = "" if planned["key_name"] == planned["provider"] else f' "{planned["key_name"]}"'
    return f"{planned['provider']} key{named}"


def question(planned: dict[str, Any]) -> str:
    """What the Approve card asks."""
    action, which = planned["action"], _which(planned)
    if action == "add":
        return f"Add the {which}?\n\nThe key {_ends(planned['new_key']['last4'])}."
    now = planned["now"]["last4"]
    current = f"The key there now {_ends(now)}." if now else "It isn't connected now."
    if action == "replace":
        return (f"Replace the {which}?\n\n{current}\nThe new key {_ends(planned['new_key']['last4'])}.\n\n"
                "Bots on it use the new key from their next message.")
    if action == "rename":
        return f"Rename the {which} to \"{planned['new_name']}\"?\n\n{current}"
    return f"Remove the {which}?\n\n{current}\n\nBots that run on it stop working until you give them another."


__all__ = ["ACTIONS", "KeyChangeError", "find_provider", "plan", "question", "stored_key"]
