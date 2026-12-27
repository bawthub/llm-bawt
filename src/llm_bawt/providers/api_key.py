"""Shared API-key provider machinery (TASK-825).

Two pieces live here:

- :class:`ApiKeyAdapter` — base class for straight API-key providers (xAI,
  OpenAI platform, Anthropic API, OpenRouter). Subclasses supply
  ``id``/``label`` and a ``_probe`` that validates the key upstream and
  returns an account label.

- :func:`resolve_api_key` — the DB-first key resolution used by the LLM
  clients: explicit key -> encrypted CredentialStore. Providers not yet
  migrated to store-only retain a deprecated env fallback.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

from ..utils.config import Config
from ..utils.error_text import note_fallback
from llm_bawt.settings_locations import PROVIDER_SETTINGS
from . import key_accounts
from .account_numbers import access_paths, api_key_provider, numbered, provider_for_api_key_path
from .base import (
    AUTH_API_KEY,
    HEALTH_BROKEN,
    HEALTH_UNCONFIGURED,
    HEALTH_UNKNOWN,
    STATUS_CONNECTED,
    STATUS_DISCONNECTED,
    ConnectionRecord,
    ProviderAdapter,
    ValidateResult,
    health_block,
)

logger = logging.getLogger(__name__)

_SECRET_FIELD = "api_key"
# These providers have completed the env-to-store cutover (TASK-1681).
STORE_ONLY_PROVIDERS = frozenset({"openai-api", "xai"})


def _store_only(provider_id: str) -> bool:
    """True when env can't supply this key. A second or later key never came from env."""
    found = api_key_provider(provider_id)
    return provider_id in STORE_ONLY_PROVIDERS or (found is not None and found[1] > 1)


class ApiKeyAdapter(ProviderAdapter):
    """Base class for providers whose only auth method is a static API key.

    Subclasses set ``id``, ``label`` and implement ``_probe(key)`` returning
    ``(account_label, error_detail)`` — exactly one of the two is non-None.
    """

    auth_methods = (AUTH_API_KEY,)
    #: Disconnect leaves a key-free ``disconnected`` record instead of deleting
    #: the row. Set when a reader falls back to legacy env while no record
    #: exists (:func:`resolve_stored_api_key`, the bridge broker's 503), so a
    #: disconnect can't bring the env key back.
    keeps_disconnected_record: bool = False
    #: Served by the generic ``/v1/providers/{id}/token`` broker. False for a
    #: credential with its own, stricter route (TASK-2386: the vault password).
    generic_broker: bool = True

    def disconnect(self) -> bool:
        if not self.keeps_disconnected_record:
            removed = super().disconnect()
        else:
            with key_accounts.writing(self.store, self.id) as conn:
                record = self.store.load(self.id, connection=conn)
                removed = record is not None and record.status != STATUS_DISCONNECTED
                if removed:
                    self.store.save_in(conn, ConnectionRecord(
                        provider=self.id, status=STATUS_DISCONNECTED, auth_method=AUTH_API_KEY,
                        meta=key_accounts.name_meta(record),
                    ))
        self._relist_tools()
        return removed

    @staticmethod
    def _relist_tools() -> None:
        """Tools that need this key appear or go on each bot's next turn (TASK-4501)."""
        from ..integrations.bawthub_mcp.client import forget_catalogs  # noqa: PLC0415 — keep adapter imports light

        forget_catalogs()

    def health(self) -> dict:
        if not self.keeps_disconnected_record:
            return super().health()
        # Same strict read as the broker and resolve_stored_api_key, so a
        # route is assignable only when the key its readers get is usable.
        from .connection_secrets import (  # noqa: PLC0415 — import cycle
            ConnectionUnavailable,
            FieldSpec,
            read_connection,
        )

        try:
            found = read_connection(
                self.config, "provider", self.id, FieldSpec(secret=(_SECRET_FIELD,)), store=self.store,
            )
        except ConnectionUnavailable as exc:
            if exc.code == "not_connected":
                return health_block(HEALTH_UNCONFIGURED, detail="not connected")
            if exc.code == "unreadable":
                return health_block(
                    HEALTH_BROKEN, detail=f"{self.label} API key is unreadable; reconnect.", fix="reconnect",
                )
            return health_block(HEALTH_UNKNOWN, detail="credential store unavailable")
        if found is None:
            return health_block(HEALTH_UNCONFIGURED, detail="not connected")
        from .api_key_health import api_key_health

        return api_key_health(self.store.load(self.id))

    # --- api key -------------------------------------------------------------
    def set_api_key(self, api_key: str) -> ValidateResult:
        record, detail = self.checked_record(api_key)
        if record is None:
            return ValidateResult(ok=False, detail=detail)
        problem = self._save_checked(record)
        if problem:
            return ValidateResult(ok=False, detail=problem)
        self.key_saved(record)
        return ValidateResult(ok=True, account=record.account)

    def _save_checked(self, record: ConnectionRecord) -> str | None:
        """Save a key the provider accepted, or say why its place is gone.

        The check upstream can take seconds, so what it started from is read
        again under the lock that adding, renaming and removing keys take.
        """
        found = api_key_provider(self.id)
        if found is None or not self.store.available:
            self._continue(record, self.store.load(self.id))
            self.store.save(record)
            return None
        with key_accounts.writing(self.store, self.id) as conn:
            current = self.store.load(self.id, connection=conn)
            if found[1] > 1 and (current is None or key_accounts.is_removed(current)):
                return "This key was removed. Add it again as a new key."
            other = key_accounts.key_in_use(self.store, self.id, record.secret[_SECRET_FIELD], conn=conn)
            if other:
                return f"This key is already added as {other}."
            self._continue(record, current)
            self.store.save_in(conn, record)
        return None

    @staticmethod
    def _continue(record: ConnectionRecord, prior: ConnectionRecord | None) -> None:
        """Carry over the name, and the connection time when the key is the same.

        Re-saving the same key is not a new connection: its connected_at floors
        its spend and keeps its balance anchor valid.
        """
        record.meta = {**record.meta, **key_accounts.name_meta(prior)}
        if (prior is not None and prior.status == STATUS_CONNECTED
                and (prior.secret or {}).get(_SECRET_FIELD) == record.secret[_SECRET_FIELD]):
            record.connected_at = prior.connected_at

    def key_saved(self, record: ConnectionRecord) -> None:
        """After a new key is committed: tools that need it can appear."""
        self._relist_tools()
        logger.info("%s API key connected (account=%s)", self.label, record.account)

    def checked_record(self, api_key: str) -> tuple[ConnectionRecord | None, str | None]:
        """Check a key upstream: (the record to save, None) or (None, why not). Saves nothing."""
        key = (api_key or "").strip()
        if not key:
            return None, "API key is empty"
        if api_key_provider(self.id) is not None and not all("!" <= c <= "~" for c in key):
            return None, "An API key has no spaces, line breaks or special characters. Copy it again."
        other = key_accounts.key_in_use(self.store, self.id, key)
        if other:
            return None, f"This key is already added as {other}."
        account, detail, meta = self._probe_with_metadata(key)
        if account is None:
            return None, detail
        return ConnectionRecord(
            provider=self.id,
            status=STATUS_CONNECTED,
            auth_method=AUTH_API_KEY,
            account=account,
            meta=meta,
            secret={_SECRET_FIELD: key},
        ), None

    def validate(self, record: ConnectionRecord) -> ValidateResult:
        key = (record.secret or {}).get(_SECRET_FIELD)
        if not key:
            return ValidateResult(ok=False, detail="no API key stored")
        account, detail, meta = self._probe_with_metadata(key)
        if meta:
            from .api_key_health import record_observation

            record_observation(self.store, self.id, key, meta)
        if account is None:
            return ValidateResult(ok=False, detail=detail)
        return ValidateResult(ok=True, account=account)

    # --- several keys per provider (TASK-4548) -------------------------------
    def descriptor(self) -> dict:
        shown = super().descriptor()
        if api_key_provider(self.id) is not None:
            shown["key"] = key_accounts.described(self.id, self.store.load(self.id))
        return shown

    def display_label(self) -> str:
        found = api_key_provider(self.id)
        if found is None:
            return self.label
        record = self.store.load(self.id)
        if found[1] == 1 and not key_accounts.name_meta(record):
            return self.label
        return f"{self.label} · {key_accounts.name_of(self.id, record)}"

    # --- broker / in-process access ------------------------------------------
    def api_key(self) -> str | None:
        """Decrypted key for internal consumers; None if not connected."""
        record = self.store.load(self.id)
        if not record or record.status != STATUS_CONNECTED:
            return None
        return (record.secret or {}).get(_SECRET_FIELD) or None

    # --- subclass hook --------------------------------------------------------
    def _probe(self, key: str) -> tuple[str | None, str | None]:
        raise NotImplementedError

    def _probe_with_metadata(self, key: str) -> tuple[str | None, str | None, dict]:
        account, detail = self._probe(key)
        return account, detail, {}


def key_provider_for(model_definition: dict | None, default: str) -> str:
    """Which of ``default``'s keys pays for a model: the one its access path names."""
    provider_id = provider_for_api_key_path((model_definition or {}).get("access_path"))
    return provider_id if provider_id and api_key_provider(provider_id)[0] == default else default


def resolve_api_key(
    config: Config,
    provider_id: str,
    env_vars: Sequence[str] = (),
    explicit: str | None = None,
    config_attr: str | None = None,
) -> str | None:
    """Resolve an LLM provider API key, DB-first.

    OpenAI and xAI are store-only after TASK-1681: caller-supplied explicit
    credentials still win, but neither env nor Config is a fallback.

    Order (first hit wins):
    1. ``explicit`` — a key handed in by the caller (model_definition.api_key).
    2. Encrypted :class:`CredentialStore` via the provider adapter (the
       canonical source since TASK-636/825).
    3. ``env_vars`` / ``config_attr`` — legacy env fallback, kept so dev
       setups keep working. Logs a deprecation note when hit.

    Returns None when no key is found anywhere.
    """
    if explicit:
        return explicit

    if _store_only(provider_id):
        from .connection_secrets import ConnectionUnavailable  # noqa: PLC0415

        what = f"the stored {provider_id} key"
        try:
            key = resolve_stored_api_key(config, provider_id)
        except ConnectionUnavailable as error:
            # No env recovery. Optional-key local endpoints can still use
            # their dummy key; cloud clients report an unavailable connection.
            # A key someone disconnected is not a failure.
            note_fallback(what, None if error.code == "not_connected" else error)
            return None
        note_fallback(what, None)
        return key

    try:
        from .registry import get_adapter

        adapter = get_adapter(config, provider_id)
        key = adapter.api_key() if isinstance(adapter, ApiKeyAdapter) else None
        note_fallback(f"the stored {provider_id} key", None)
        if key:
            return key
    except Exception as e:  # noqa: BLE001 — DB down must not kill the client path
        note_fallback(f"the stored {provider_id} key", e)

    for var in env_vars:
        val = os.getenv(var)
        if val:
            logger.warning(
                "Using %s from environment for provider '%s' — deprecated; "
                "connect the key via the providers UI (CredentialStore) instead.",
                var,
                provider_id,
            )
            return val

    if config_attr:
        val = getattr(config, config_attr, None)
        if val:
            logger.warning(
                "Using Config.%s for provider '%s' — deprecated; connect the "
                "key via the providers UI (CredentialStore) instead.",
                config_attr,
                provider_id,
            )
            return val

    return None


# Providers whose env fallback has already logged its deprecation warning.
_env_fallback_warned: set[str] = set()


def resolve_stored_api_key(config: Config, provider_id: str, env_vars: Sequence[str] = ()) -> str | None:
    """A provider's API key, record-first and fail-closed (TASK-1476).

    The ``provider_connection:<id>`` record wins. ``env_vars`` are read only
    for providers not in STORE_ONLY_PROVIDERS, when no record exists, with
    one warning per provider that names the vars
    and never a value. A record that exists but can't be used (disconnected,
    undecryptable, store down) raises
    :class:`~llm_bawt.providers.connection_secrets.ConnectionUnavailable`; it
    never falls back to env. Returns None when there is no record and no env.
    """
    from .connection_secrets import FieldSpec, read_connection  # noqa: PLC0415 — import cycle

    found = read_connection(config, "provider", provider_id, FieldSpec(secret=(_SECRET_FIELD,)))
    if found is not None:
        return found.secret[_SECRET_FIELD]
    if _store_only(provider_id):
        return None
    for var in env_vars:
        value = os.getenv(var)
        if value:
            if provider_id not in _env_fallback_warned:
                _env_fallback_warned.add(provider_id)
                logger.warning(
                    "Using %s from the environment for provider '%s' because no "
                    "connection is stored (deprecated; connect the key in "
                    f"{PROVIDER_SETTINGS}). Checked: %s.",
                    var, provider_id, ", ".join(env_vars),
                )
            return value
    return None


_numbered_classes: dict[tuple[type[ApiKeyAdapter], int], type[ApiKeyAdapter]] = {}


def numbered_key_adapter(cls: type[ApiKeyAdapter], number: int) -> type[ApiKeyAdapter]:
    """The adapter for a provider's key ``number``: same checks, its own id, row and paths.

    A disconnected extra key keeps its record, so its name and the bots pinned
    to it survive until it is reconnected or removed.
    """
    if number == 1:
        return cls
    found = _numbered_classes.get((cls, number))
    if found is None:
        provider_id = numbered(cls.id, number)
        found = type(f"{cls.__name__}{number}", (cls,), {
            "id": provider_id,
            "access_path_keys": access_paths(provider_id),
            "env_vars": (),
            "keeps_disconnected_record": True,
        })
        _numbered_classes[(cls, number)] = found
    return found
