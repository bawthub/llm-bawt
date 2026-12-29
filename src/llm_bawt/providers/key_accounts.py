"""A provider's API keys: their names, and adding or removing one (TASK-4548).

Each key is one ``provider_connection:<id>`` row; its name sits in the row's
meta. The first key keeps the provider's plain id and always exists. Another
key exists while its row does, connected or not, so a disconnected key keeps
its name and the bots pinned to it. Removing one marks its row removed instead
of deleting it.

The provider id is the key's permanent identity. It names the key's access
paths, and every turn and background call records the access path that paid, so
cost stays attributable to the exact key after a rename or a removal.
"""

from __future__ import annotations

import contextlib
import hmac
import json
from collections import Counter
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select, text

from .account_numbers import (
    API_KEY_PATHS,
    access_paths,
    account_number,
    api_key_provider,
    numbered,
    split,
)
from .base import _SETTING_PREFIX, STATUS_CONNECTED, ConnectionRecord, CredentialStore

NAME_MAX = 50
_NAME = "name"
_REMOVED = "removed"


class KeyNameError(ValueError):
    """The name can't be used; the message is for the user."""


class KeyChanged(RuntimeError):
    """The connection is no longer the one this change was approved for."""


@dataclass
class _Approved:
    provider_id: str
    matches: Callable[[ConnectionRecord | None], bool]
    checked: bool = False


_approved: ContextVar[_Approved | None] = ContextVar("approved_key_change", default=None)


def name_meta(record: ConnectionRecord | None) -> dict[str, str]:
    """The name to carry over when a key's row is rewritten."""
    name = (record.meta or {}).get(_NAME) if record is not None else None
    return {_NAME: name} if isinstance(name, str) and name else {}


def name_of(provider_id: str, record: ConnectionRecord | None) -> str:
    """The user's name for a key, or "Account N" when it has none."""
    return name_meta(record).get(_NAME) or f"Account {account_number(provider_id)}"


def is_removed(record: ConnectionRecord) -> bool:
    return bool((record.meta or {}).get(_REMOVED))


def removed_record(provider_id: str, record: ConnectionRecord | None) -> ConnectionRecord:
    """What stays of a removed key: its number, so it isn't reused, and its name."""
    return ConnectionRecord(provider=provider_id, meta={**name_meta(record), _REMOVED: True})


def ending(key: Any) -> str | None:
    """The end of a key, enough to tell two apart; None for a short one."""
    return key[-4:] if isinstance(key, str) and len(key) >= 16 else None


def last4(record: ConnectionRecord | None) -> str | None:
    """:func:`ending` of a connected key."""
    return ending(record.secret.get("api_key")) if record is not None and record.status == STATUS_CONNECTED else None


def described(provider_id: str, record: ConnectionRecord | None) -> dict[str, Any]:
    """A key for people: its permanent id, whose key it is, and how to tell it apart."""
    base, number = api_key_provider(provider_id)
    return {"id": provider_id, "provider": base, "number": number,
            "name": name_of(provider_id, record), "last4": last4(record)}


def names(conn: Any) -> dict[str, str]:
    """Every key's name by its permanent id, removed ones too: their past cost still has a name."""
    return {provider: name_of(provider, record) for provider, record in _rows(conn).items()}


def path_keys(conn: Any) -> dict[str, dict[str, str | None]]:
    """Access path -> the key that pays it: its name, and since when it has been connected.

    The name is None for a provider's only, unnamed key. A charge from before
    ``connected_at`` was paid by a key this one replaced.
    """
    rows = _rows(conn)
    several = Counter(api_key_provider(provider)[0] for provider in rows)
    out = {}
    for provider, record in rows.items():
        named = several[api_key_provider(provider)[0]] > 1 or name_meta(record)
        key = {"name": name_of(provider, record) if named else None, "connected_at": record.connected_at}
        out.update(dict.fromkeys(access_paths(provider), key))
    return out


def _rows(conn: Any) -> dict[str, ConnectionRecord]:
    """Provider id -> record for every API key that pays for models, removed ones too."""
    from ..runtime_settings import RuntimeSetting  # noqa: PLC0415

    table = RuntimeSetting.__table__
    rows = conn.execute(select(table.c.key, table.c.value_json).where(
        table.c.scope_type == "global", table.c.scope_id == "*",
        table.c.key.like(f"{_SETTING_PREFIX}%"),
    )).all()
    out = {}
    for key, raw in rows:
        provider = key.removeprefix(_SETTING_PREFIX)
        if api_key_provider(provider) is None:
            continue
        try:
            value = json.loads(raw)
        except ValueError:
            value = None
        out[provider] = CredentialStore._record(provider, value if isinstance(value, dict) else {})
    return out


def extra_key_ids(config: Any) -> list[str]:
    """Provider ids of every second or later key, in provider then number order."""
    store = CredentialStore(config)
    if not store.available:
        return []
    with store.engine.connect() as conn:
        return stored_extra_key_ids(conn)


def stored_extra_key_ids(conn: Any) -> list[str]:
    """:func:`extra_key_ids`, read on the caller's connection."""
    ids = [provider for provider, record in _rows(conn).items()
           if account_number(provider) > 1 and not is_removed(record)]
    order = list(API_KEY_PATHS)
    return sorted(ids, key=lambda p: (order.index(api_key_provider(p)[0]), account_number(p)))


def siblings(conn: Any, base: str) -> dict[str, ConnectionRecord]:
    """One provider's keys, by provider id."""
    return {provider: record for provider, record in _rows(conn).items()
            if api_key_provider(provider)[0] == base and not is_removed(record)}


def key_in_use(store: CredentialStore, provider_id: str, key: str, *, conn: Any = None) -> str | None:
    """The name of another key of this provider holding the same value, if any."""
    found = api_key_provider(provider_id)
    if found is None or not store.available:
        return None
    if conn is None:
        with store._store.engine.connect() as own:
            return key_in_use(store, provider_id, key, conn=own)
    for other, record in siblings(conn, found[0]).items():
        held = record.secret.get("api_key") if record.status == STATUS_CONNECTED else None
        if other != provider_id and isinstance(held, str) and hmac.compare_digest(held.encode(), key.encode()):
            return name_of(other, record)
    return None


def checked_name(name: str, others: dict[str, ConnectionRecord], provider_id: str) -> str:
    """``name`` tidied, or :class:`KeyNameError` when it is empty, long or taken."""
    tidy = " ".join(str(name or "").split())
    if not tidy:
        raise KeyNameError("Enter a name.")
    if len(tidy) > NAME_MAX:
        raise KeyNameError(f"Use {NAME_MAX} characters or fewer.")
    taken = {name_of(other, record).casefold() for other, record in others.items() if other != provider_id}
    if tidy.casefold() in taken:
        raise KeyNameError("Choose another name for this key.")
    return tidy


def lock_keys(conn: Any, base: str) -> None:
    """One writer at a time names, adds or removes a provider's keys, until commit."""
    if conn.dialect.name == "postgresql":
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": f"api-keys:{base}"})


@contextlib.contextmanager
def only_if(provider_id: str, matches: Callable[[ConnectionRecord | None], bool]) -> Iterator[None]:
    """Within this, the first write to ``provider_id`` raises :class:`KeyChanged` unless ``matches(record)``.

    :func:`writing` asks under the lock every other writer takes, so nothing
    can change the connection between the question and the write.
    """
    token = _approved.set(_Approved(provider_id, matches))
    try:
        yield
    finally:
        _approved.reset(token)


@contextlib.contextmanager
def writing(store: CredentialStore, provider_id: str) -> Iterator[Any]:
    """A transaction to read and rewrite one connection, holding :func:`lock_keys`."""
    if not store.available:
        raise RuntimeError("Runtime settings DB unavailable — cannot persist provider credential")
    found = api_key_provider(provider_id)
    with store._store.engine.begin() as conn:
        lock_keys(conn, found[0] if found else provider_id)
        approved = _approved.get()
        if approved is not None and approved.provider_id == provider_id and not approved.checked:
            if not approved.matches(store.load_in(conn, provider_id)):
                raise KeyChanged
            approved.checked = True  # its own later steps see what this one wrote
        yield conn


def next_number(conn: Any, base: str) -> int:
    """The next key number. Numbers are never reused: a turn's frozen access path
    names the key that paid for it, for good (removed keys keep their row)."""
    used = {account_number(provider) for provider in _rows(conn) if api_key_provider(provider)[0] == base}
    for path in API_KEY_PATHS[base]:
        keys = conn.execute(text("SELECT key FROM access_paths WHERE key LIKE :p"), {"p": f"{path}-%"})
        used.update(found[1] for key in keys.scalars() if (found := split(key, (path,))))
    return max({1, *used}) + 1


def copy_access_path(conn: Any, source_id: int, new_key: str) -> None:
    """A copy of an access path and its model endpoints under ``new_key``."""
    new_id = conn.execute(text("""
        INSERT INTO access_paths
            (key, vendor, protocol, base_url, auth_mechanism, engine_kind, system_prompt_overrides)
        SELECT :key, vendor, protocol, base_url, auth_mechanism, engine_kind, system_prompt_overrides
        FROM access_paths WHERE id = :source
        RETURNING id
    """), {"key": new_key, "source": source_id}).scalar_one()
    conn.execute(text("""
        INSERT INTO model_endpoints
            (model_id, access_path_id, upstream_model_id, serving_config,
             context_window_override, tool_support_override, pricing)
        SELECT model_id, :new_id, upstream_model_id, serving_config,
               context_window_override, tool_support_override, pricing
        FROM model_endpoints WHERE access_path_id = :source
    """), {"new_id": new_id, "source": source_id})


def create_paths(conn: Any, provider_id: str) -> None:
    """Give a new key its own copy of each of the provider's access paths."""
    base, number = api_key_provider(provider_id)
    for path in API_KEY_PATHS[base]:
        source = conn.execute(text("SELECT id FROM access_paths WHERE key = :k"), {"k": path}).scalar()
        if source is not None:
            copy_access_path(conn, source, numbered(path, number))


def copy_endpoint_to_keys(conn: Any, model_id: int, access_path_key: str) -> None:
    """Offer a model just put on the first key's path through its other keys too."""
    found = split(access_path_key, [path for paths in API_KEY_PATHS.values() for path in paths])
    if found is None or found[1] != 1:
        return
    paths = conn.execute(text("SELECT id, key FROM access_paths WHERE key LIKE :p"),
                         {"p": f"{access_path_key}-%"}).all()
    for path_id, key in paths:
        if split(key, (access_path_key,)) is None:
            continue
        conn.execute(text("""
            INSERT INTO model_endpoints
                (model_id, access_path_id, upstream_model_id, serving_config,
                 context_window_override, tool_support_override, pricing)
            SELECT e.model_id, :path, e.upstream_model_id, e.serving_config,
                   e.context_window_override, e.tool_support_override, e.pricing
            FROM model_endpoints e JOIN access_paths a ON a.id = e.access_path_id
            WHERE e.model_id = :model AND a.key = :base
            ON CONFLICT DO NOTHING
        """), {"path": path_id, "model": model_id, "base": access_path_key})


def delete_paths(conn: Any, provider_id: str) -> None:
    """Remove an extra key's access paths; their endpoints go with them."""
    keys = list(access_paths(provider_id))
    conn.execute(text("""
        DELETE FROM model_endpoints WHERE access_path_id IN
            (SELECT id FROM access_paths WHERE key = ANY(:keys))
    """), {"keys": keys})
    conn.execute(text("DELETE FROM access_paths WHERE key = ANY(:keys)"), {"keys": keys})
