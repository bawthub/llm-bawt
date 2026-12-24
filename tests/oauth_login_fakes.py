"""Stored OAuth logins for tests: in-memory rows and a provider whose refresh tokens work once.

No database, network or live credentials.
"""

from __future__ import annotations

import base64
import copy
import json
import time

from llm_bawt.service.providers.base import STATUS_CONNECTED, ConnectionRecord

HOUR = 3600.0


class FakeRows:
    """The part of ``CredentialStore`` a login uses."""

    available = True

    def __init__(self) -> None:
        self.records: dict[str, ConnectionRecord] = {}
        self.fail = 0  # this many saves fail
        self.after_read = None  # one-shot hook: runs after a read, before it returns

    def load(self, provider):
        record = copy.deepcopy(self.records.get(provider))
        hook, self.after_read = self.after_read, None
        if hook:
            hook()
        return record

    def save_if(self, record, matches):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("db unavailable")
        if not matches(self.records.get(record.provider)):
            return False
        self.records[record.provider] = copy.deepcopy(record)
        return True


def jwt_expiring(name: str, seconds: float) -> str:
    claims = json.dumps({"name": name, "exp": time.time() + seconds}).encode()
    return f"header.{base64.urlsafe_b64encode(claims).decode().rstrip('=')}.signature"


def claude_bundle(name: str, seconds: float = HOUR) -> dict:
    return {"accessToken": f"access-{name}", "refreshToken": f"refresh-{name}",
            "expiresAt": int((time.time() + seconds) * 1000)}


def codex_bundle(name: str, seconds: float = HOUR) -> dict:
    return {"tokens": {"access_token": jwt_expiring(name, seconds), "refresh_token": f"refresh-{name}",
                       "account_id": "account-1"}}


def chatgpt_app_bundle(name: str, seconds: float = HOUR) -> dict:
    return {"access_token": f"access-{name}", "refresh_token": f"refresh-{name}",
            "expires_at": time.time() + seconds, "client_id": "client", "subject": "subject"}


class LoginHarness:
    """One :class:`RotatingLogin` over :class:`FakeRows` and a single-use provider."""

    def __init__(self, monkeypatch, login, make_bundle, secret_key: str | None = None) -> None:
        self.login, self.make, self.secret_key = login, make_bundle, secret_key
        self.rows = FakeRows()
        self.spent: list[str] = []
        self.error: Exception | None = None
        monkeypatch.setattr(login, "store", lambda: self.rows)
        monkeypatch.setattr(login, "exchange", self._exchange)

    def _exchange(self, bundle):
        token = self.login.refresh_token(bundle)
        self.spent_before = token in self.spent
        self.spent.append(token)
        if self.error:
            raise self.error
        if self.spent_before:
            raise RuntimeError("invalid_grant")
        return self.make(str(len(self.spent)))

    def connect(self, name: str, seconds: float = HOUR) -> dict:
        bundle = self.make(name, seconds)
        self.rows.records[self.login.provider] = ConnectionRecord(
            provider=self.login.provider, status=STATUS_CONNECTED,
            secret={self.secret_key: bundle} if self.secret_key else bundle,
            connected_at="2026-01-01T00:00:00+00:00")
        return bundle

    def disconnect(self) -> None:
        self.rows.records.pop(self.login.provider, None)

    @property
    def stored(self) -> str | None:
        """The refresh token in the database."""
        record = self.rows.records.get(self.login.provider)
        return self.login.refresh_token(self.login.bundle_of(record)) if record else None

    def used(self, **kwargs) -> str | None:
        """The refresh token of the login a caller gets now."""
        bundle = self.login.current(**kwargs)
        return self.login.refresh_token(bundle) if bundle else None
