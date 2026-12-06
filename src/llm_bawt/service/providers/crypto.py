"""Symmetric encryption for provider credentials at rest.

Provider credentials (OAuth tokens, API keys, GitHub App user tokens) are
persisted in the ``runtime_settings`` table. Nothing else in that table is
encrypted, so this module introduces a small Fernet-based envelope: the value we
store is ``enc:v1:<fernet-ciphertext>``. Anything without the ``enc:v1:`` prefix
is treated as plaintext (back-compat / never-encrypted values).

KEY SOURCE (in priority order):
  1. env ``LLM_BAWT_SECRET_KEY`` — a urlsafe-base64 32-byte Fernet key.
  2. a persisted key file ``~/.config/llm-bawt/secret.key`` (mode 0600). If
     absent it is generated once and written, so restarts stay stable.

IMPORTANT for tenants: the key MUST survive repaves or stored credentials become
unreadable. The tenant installer (bawthub ``deploy/bootstrap.sh``) generates
and persists ``LLM_BAWT_SECRET_KEY`` for exactly this reason — the file
fallback only covers single-host dev.

DERIVED SECRETS: :func:`derive_key` turns the same master key into
domain-separated subkeys (HMAC-SHA256 keyed by the raw key, one label per use),
so a deployment needs no second hand-set secret. Rotating the master key
rotates every derived value with it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_PREFIX = "enc:v1:"
_ENV_KEY = "LLM_BAWT_SECRET_KEY"

# Cached Fernet instance (lazy — cryptography import is deferred).
_fernet = None


def _key_file() -> Path:
    return Path.home() / ".config" / "llm-bawt" / "secret.key"


class EphemeralKeyError(RuntimeError):
    """The master key exists only in this process: it was generated and not saved."""


class MissingRootKeyError(RuntimeError):
    """No master key is available and generating one would orphan existing records."""


# TASK-2386: a process that holds encrypted records registers a check here
# (the app does at startup). When it returns True, or can't tell, a missing key
# is an error instead of a freshly generated root: a new root would silently
# orphan every stored credential and change every derived token.
_generation_guard = None


def refuse_generation_when(check) -> None:
    """Register ``check() -> bool``: True means records exist, never generate."""
    global _generation_guard
    _generation_guard = check


def records_in(engine) -> bool:
    """Any ``enc:v1:`` value in ``runtime_settings`` (False when the table doesn't exist yet)."""
    from sqlalchemy import inspect, text

    with engine.connect() as conn:
        if not inspect(conn).has_table("runtime_settings"):
            return False
        row = conn.execute(text(
            "SELECT 1 FROM runtime_settings WHERE value_json LIKE :p LIMIT 1"), {"p": '%"enc:v1:%'}).first()
    return row is not None


def sample_record(engine) -> str | None:
    """One stored Fernet token (the body after ``enc:v1:``), or None when no
    record is encrypted yet. Ciphertext only: it proves which key opens the
    store without carrying any key or plaintext (TASK-2890)."""
    import re

    from sqlalchemy import inspect, text

    with engine.connect() as conn:
        if not inspect(conn).has_table("runtime_settings"):
            return None
        rows = conn.execute(text(
            "SELECT value_json FROM runtime_settings WHERE value_json LIKE :p ORDER BY key LIMIT 5"),
            {"p": '%"enc:v1:%'}).fetchall()
    for (value,) in rows:
        found = re.search(r'"enc:v1:([A-Za-z0-9_=-]+)"', str(value))
        if found:
            return found.group(1)
    if rows:
        raise RuntimeError("encrypted records exist but none could be sampled")
    return None


def encrypted_records_exist() -> bool:
    """The default generation guard, used by every entry point (app, importer,
    CLI) unless one registers its own (Codex review).

    Only a deployment with no database configured is a fresh install. A
    configured database that can't be reached or queried raises, and the
    caller treats that as "records may exist": a missing root plus a
    temporarily unavailable database must never mint a replacement."""
    from ...utils.config import Config, has_database_credentials

    config = Config()
    if not has_database_credentials(config):
        # TASK-2890: a database with its address set but no password is a
        # deployment started without its secrets (on Dec 2 a plain `docker
        # compose up` minted a new root this way), not a fresh install.
        if _database_named(config):
            raise RuntimeError("database configured without its password")
        return False
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(config)
    if engine is None:
        raise RuntimeError("database configured but no engine")
    return records_in(engine)


def _database_named(config) -> bool:
    """Any database setting at all: a non-default host, or a Postgres/URL env var."""
    if (config.POSTGRES_HOST or "localhost") != "localhost":
        return True
    return any(value.strip() for name, value in os.environ.items()
               if name == "DATABASE_URL" or name.startswith(("LLM_BAWT_POSTGRES_", "POSTGRES_")))


def _generation_refused() -> bool:
    try:
        return bool((_generation_guard or encrypted_records_exist)())
    except Exception:  # noqa: BLE001 - can't tell: fail closed
        return True


def _load_or_create_key(*, require_persisted: bool = False) -> bytes:
    """Resolve the Fernet key from env, else a persisted file, else generate.

    A generated key is published with an atomic create-if-absent, so two
    processes racing on a fresh install end up with the one key on disk. If it
    can't be saved, the key still works in-process for encryption this run;
    ``require_persisted`` callers (derived secrets, which must match across
    calls, processes and restarts) get :class:`EphemeralKeyError` instead.
    """
    from cryptography.fernet import Fernet

    env = os.getenv(_ENV_KEY)
    if env is not None:
        # Set, even to nothing, means the operator chose it: never fall back.
        if not env.strip():
            raise ValueError(f"{_ENV_KEY} is set but empty")
        key = env.strip().encode()
        try:
            Fernet(key)
        except (ValueError, TypeError):
            # Never fall back to the file or a new key: the operator set one.
            raise ValueError(f"{_ENV_KEY} is set but is not a valid Fernet key") from None
        return key

    path = _key_file()
    if path.exists():
        return path.read_text().strip().encode()

    if _generation_refused():
        raise MissingRootKeyError(
            f"no master key ({_ENV_KEY} unset, no key file) and encrypted records exist; "
            "refusing to generate a new one")
    key = Fernet.generate_key()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not _create_if_absent(path, key):
            return path.read_text().strip().encode()  # another process won the race
        logger.warning(
            "Generated a new provider-credential encryption key at %s. "
            "For tenants, set %s in the environment so it survives repaves.",
            path,
            _ENV_KEY,
        )
    except OSError as e:
        if require_persisted:
            raise EphemeralKeyError(f"could not persist the master key to {path}") from e
        logger.warning("Could not persist encryption key to %s: %s", path, e)
    return key


def _create_if_absent(path: Path, key: bytes) -> bool:
    """Atomically create ``path`` (0600) holding ``key``; False if it already exists.

    The key is written to a private temp file first and hard-linked into place,
    so no reader ever sees a partial or wider-mode key file.
    """
    import tempfile

    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(key)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        return True
    finally:
        Path(tmp).unlink(missing_ok=True)


def _get_fernet():
    global _fernet
    if _fernet is None:
        from cryptography.fernet import Fernet

        _fernet = Fernet(_load_or_create_key())
    return _fernet


def derive_key(label: str) -> bytes:
    """A 32-byte subkey for ``label``: HMAC-SHA256(raw master key, label).

    The key is resolved like :func:`_get_fernet` and must be a valid Fernet
    key; an unusable key raises rather than deriving from garbage. So does a
    key that exists only in this process (generated, couldn't be saved): a
    subkey from it would differ on the next call, in another process and after
    a restart. Labels must be versioned and unique per use (e.g.
    ``"bawthub-service-token/v1"``).
    """
    if not label:
        raise ValueError("derive_key needs a label")
    from cryptography.fernet import Fernet

    key = _load_or_create_key(require_persisted=True)
    Fernet(key)  # validates: urlsafe-base64 of exactly 32 bytes
    raw = base64.urlsafe_b64decode(key)
    return hmac.new(raw, label.encode("utf-8"), hashlib.sha256).digest()


def require_persistent_root() -> None:
    """Raise :class:`EphemeralKeyError` unless :func:`encrypt` uses the persisted root.

    The persisted root is the env key, or the key file. A value encrypted under
    a key that exists only in this process (generated, couldn't be saved) can't
    be read by the next process, so writers that must outlive the process (an
    import that records success) check this first. A cached in-process key that
    differs from the persisted one fails the same way.
    """
    from cryptography.fernet import Fernet, InvalidToken

    key = _load_or_create_key(require_persisted=True)
    try:
        Fernet(key).decrypt(_get_fernet().encrypt(b"root-check"))
    except (InvalidToken, ValueError):
        raise EphemeralKeyError("the active master key is not the persisted one") from None


def encrypt(plaintext: str) -> str:
    """Return ``enc:v1:<ciphertext>`` for a plaintext string."""
    if plaintext is None:
        raise ValueError("cannot encrypt None")
    token = _get_fernet().encrypt(plaintext.encode()).decode()
    return f"{_PREFIX}{token}"


def decrypt(stored: str) -> str:
    """Reverse :func:`encrypt`. Values without the prefix are returned as-is."""
    if stored is None:
        raise ValueError("cannot decrypt None")
    if not stored.startswith(_PREFIX):
        return stored  # plaintext / legacy value
    token = stored[len(_PREFIX) :].encode()
    return _get_fernet().decrypt(token).decode()


def is_encrypted(stored: str) -> bool:
    return isinstance(stored, str) and stored.startswith(_PREFIX)
