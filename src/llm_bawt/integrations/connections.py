"""External integration registry and encrypted DB connections (not model providers).

TASK-906: connection management only. No note ingestion or bot dispatch.
One account per integration per deployment, matching provider-account ownership.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import secrets
import threading
import time
from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlencode, urlsplit

import httpx
from sqlalchemy import delete, text, update
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from llm_bawt.integrations.keep_workspace import (
    TOKEN_URL, WorkspaceAuthError, delegated_token, validate_service_account,
)
from llm_bawt.runtime_settings import RuntimeSetting
from llm_bawt.service.providers import crypto
from llm_bawt.service.providers.base import ConnectionRecord, CredentialStore

KEEP_SCOPE = "https://www.googleapis.com/auth/keep"
IDENTITY_SCOPES = ["openid", "https://www.googleapis.com/auth/userinfo.email"]
# YouTube (TASK-3155): manage videos, playlists and comments; read analytics.
YOUTUBE_SCOPE = "https://www.googleapis.com/auth/youtube.force-ssl"
YOUTUBE_ANALYTICS_SCOPE = "https://www.googleapis.com/auth/yt-analytics.readonly"
# Analytics reports.query needs youtube.readonly alongside yt-analytics.readonly.
YOUTUBE_READONLY_SCOPE = "https://www.googleapis.com/auth/youtube.readonly"
YOUTUBE_SCOPES = [YOUTUBE_SCOPE, YOUTUBE_READONLY_SCOPE, YOUTUBE_ANALYTICS_SCOPE]
# Gmail (TASK-3070): full mail scope, the only one IMAP/SMTP accept over XOAUTH2.
GMAIL_SCOPE = "https://mail.google.com/"


def _youtube_channel(body: dict) -> tuple[str | None, str]:
    """The connected channel's title, or a bounded error when the account has none."""
    items = body.get("items") if isinstance(body, dict) else None
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        return "youtube_no_channel", ""
    snippet = items[0].get("snippet") if isinstance(items[0].get("snippet"), dict) else {}
    title = snippet.get("title") if isinstance(snippet.get("title"), str) else ""
    return None, title.strip()[:200] or str(items[0].get("id") or "")[:64]


def callback_path(integration_id: str) -> str:
    return f"/api/chat/proxy/v1/integrations/{integration_id}/callback"


CALLBACK_PATH = callback_path("google-keep")
RETURN_PATHS = {"/tools/settings/integrations", "/setup"}
REGISTRY = {
    "nextcloud-talk": {
        "id": "nextcloud-talk", "label": "Nextcloud Talk", "auth_method": "nextcloud_login_v2",
        "description": "Authorize your Nextcloud account and discover existing Talk rooms and installed bots.",
        "supported_account_types": ["nextcloud"], "scopes": [],
        "capabilities": {"discover_rooms": True, "discover_bots": True, "create_rooms": False},
        "requirements": "The instance must match the server's HTTPS NEXTCLOUD_URL. Bot discovery requires a Nextcloud administrator.",
        "limitations": "Account authorization does not grant signing-secret recovery or webhook bot installation. Delivery is not verified by account login.",
        "setup_url": "https://nextcloud-talk.readthedocs.io/en/latest/bots/",
    },
    "google-keep": {
        "id": "google-keep", "label": "Google Keep · Workspace", "auth_method": "service_account_delegation",
        "supported_account_types": ["google_workspace"],
        "description": "Connect Google Workspace Keep with read/write permission for supported note operations.",
        "scopes": [KEEP_SCOPE],
        "capabilities": {"read_notes": True, "create_notes": True, "delete_notes": True, "edit_existing_notes": False},
        "limitations": "The official Keep API cannot edit existing notes or add, remove, or check items in an existing checklist. Connection setup does not import or modify notes.",
        "requirements": "Workspace domains only. Enable Keep API in the service account's Cloud project and authorize its numeric client ID for the Keep scope through Workspace domain-wide delegation. The configured Workspace user must have Keep enabled and API entitlement. This credential has domain-wide authority within its granted scopes; BawtHub pins use to the configured user.",
        "admin_scopes": [KEEP_SCOPE, *IDENTITY_SCOPES],
        "setup_url": "https://developers.google.com/workspace/keep/api/guides",
    },
    "youtube": {
        "id": "youtube", "label": "YouTube", "auth_method": "oauth_redirect",
        "supported_account_types": ["google", "google_workspace"],
        "description": "Bots upload videos as private drafts, edit titles, descriptions and thumbnails, manage playlists, and read comments and analytics.",
        "scopes": YOUTUBE_SCOPES,
        "capabilities": {"upload_private": True, "edit_metadata": True, "playlists": True,
                         "read_comments": True, "read_analytics": True, "publish": False},
        "limitations": "Bots never make a video public: every upload is sent as private, and publishing stays your click in YouTube Studio. YouTube allows 100 uploads a day and about 10,000 quota units a day for everything else; an edit costs about 50 units and a read 1. Uploads are limited to 100 MB.",
        "requirements": "Sign in with the Google account that owns the channel, and pick the channel if Google asks.",
        "setup_steps": [
            "In the Google Cloud project that contains this OAuth client, enable YouTube Data API v3 and YouTube Analytics API.",
            "Add the callback URL shown below to the OAuth client's authorized redirect URIs.",
            "If the OAuth consent screen is External and in Testing, add the channel owner's Google account as a test user. Google then expires the sign-in after 7 days, so publish the consent screen or use an Internal (Workspace) one for a lasting connection.",
        ],
        "admin_scopes": [*YOUTUBE_SCOPES, *IDENTITY_SCOPES],
        "setup_url": "https://developers.google.com/youtube/v3/guides/uploading_a_video",
    },
    "gmail": {
        "id": "gmail", "label": "Gmail", "auth_method": "oauth_redirect",
        "supported_account_types": ["google", "google_workspace"],
        "description": "Bots read, draft and send email from a Google mailbox. Sign in with Google instead of an app password.",
        "scopes": [GMAIL_SCOPE],
        "capabilities": {"read": True, "draft": True, "send_with_approval": True},
        "limitations": "Every send waits for your approval. Google limits a Workspace mailbox to about 2,000 sends a day (500 for a personal Gmail account).",
        "requirements": "Sign in with the Google account whose mailbox the bots should use.",
        "setup_steps": [
            "In the Google Cloud project that contains this OAuth client, enable the Gmail API.",
            "Add the callback URL shown below to the OAuth client's authorized redirect URIs.",
            "If the OAuth consent screen is External and in Testing, add the mailbox's Google account as a test user. Google then expires the sign-in after 7 days, so use an Internal (Workspace) consent screen or publish it for a lasting connection.",
        ],
        "admin_scopes": [GMAIL_SCOPE, *IDENTITY_SCOPES],
        "setup_url": "https://developers.google.com/gmail/imap/xoauth2-protocol",
    },
}
# Per-integration browser OAuth contract: the scope a grant must include, the
# read that proves it works, and the prefix for bounded probe error codes.
OAUTH = {
    "google-keep": {"required_scope": KEEP_SCOPE, "probe_url": "https://keep.googleapis.com/v1/notes",
                    "probe_params": {"pageSize": 1}, "error_prefix": "keep", "read_only": False},
    # A brand-account channel may have no personal email, so the account label
    # comes from the channel the probe finds.
    "youtube": {"required_scope": YOUTUBE_SCOPE, "probe_url": "https://www.googleapis.com/youtube/v3/channels",
                "probe_params": {"part": "id,snippet", "mine": "true"}, "error_prefix": "youtube",
                "read_only": False, "probe_account": _youtube_channel,
                "also_required": [YOUTUBE_READONLY_SCOPE, YOUTUBE_ANALYTICS_SCOPE]},
    "gmail": {"required_scope": GMAIL_SCOPE, "probe_url": "https://gmail.googleapis.com/gmail/v1/users/me/profile",
              "probe_params": {}, "error_prefix": "gmail", "read_only": False},
}
REFRESH_MARGIN_S = 120


def granted_all(integration_id: str, scopes) -> bool:
    """Whether a grant holds every scope the integration's features need."""
    oauth = OAUTH.get(integration_id, {"required_scope": KEEP_SCOPE})
    return all(s in scopes for s in [oauth["required_scope"], *oauth.get("also_required", [])])


class IntegrationError(Exception):
    """A bounded, public error code; never includes an upstream body or token."""


def keep_failure_code(response: httpx.Response, prefix: str = "keep") -> str:
    """Classify Google's structured errors without exposing upstream text or secrets."""
    reasons: set[str] = set()
    message = ""
    try:
        body = response.json()
        error = body.get("error", {}) if isinstance(body, dict) else {}
        if isinstance(error, dict):
            message = str(error.get("message", "")).lower()
            for field in ("details", "errors"):
                entries = error.get(field, [])
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, dict) and isinstance(entry.get("reason"), str):
                            reasons.add(entry["reason"])
    except ValueError:
        pass
    if reasons & {"SERVICE_DISABLED", "accessNotConfigured"}:
        code = f"{prefix}_api_disabled"
    elif reasons & {"ACCESS_TOKEN_SCOPE_INSUFFICIENT", "insufficientPermissions"}:
        code = f"{prefix}_scope_insufficient"
    elif reasons & {"ORG_RESTRICTION_VIOLATION", "SECURITY_POLICY_VIOLATED", "ORG_POLICY_VIOLATION"}:
        code = f"{prefix}_organization_policy_denied"
    elif reasons & {"quotaExceeded", "dailyLimitExceeded", "uploadLimitExceeded"}:
        code = f"{prefix}_quota_exceeded"
    elif reasons & {"youtubeSignupRequired"}:
        code = f"{prefix}_no_channel"
    elif response.status_code == 401:
        code = f"{prefix}_token_rejected"
    elif response.status_code == 403 and (
        "not available for your account" in message or "not enabled for this user" in message
    ):
        code = f"{prefix}_account_unavailable"
    elif response.status_code == 429:
        code = f"{prefix}_rate_limited"
    else:
        code = f"{prefix}_access_denied" if response.status_code == 403 else f"{prefix}_verification_failed"
    # Only our bounded code and HTTP status are logged, never Google's response body.
    logging.getLogger(__name__).warning("%s verification failed: http_status=%s code=%s", prefix, response.status_code, code)
    return code


@dataclass(frozen=True)
class RowSnapshot:
    """One integration row exactly as read, for compare-and-set writes.

    ``record`` is None when there is no row or its JSON isn't an object.
    """

    row_id: int | None = None
    raw: str | None = None
    record: ConnectionRecord | None = None

    @property
    def exists(self) -> bool:
        return self.row_id is not None


_LOCAL_LIFECYCLE_LOCKS: dict[str, threading.Lock] = {}


class IntegrationStore(CredentialStore):
    def _key(self, provider: str) -> str:
        return f"integration_connection:{provider}"

    @contextmanager
    def lifecycle(self, integration_id: str) -> Iterator[None]:
        """Serialize one integration's lifecycle across workers.

        start, configure, disconnect and a callback's finalize/notify/commit all
        run under this lock, so the finalizing check and the write it guards are
        atomic with respect to each other. PostgreSQL uses a transaction-scoped
        advisory lock on a dedicated connection; other engines (tests) fall back
        to a process lock.
        """
        if not self.available:
            yield
            return
        engine = self._store.engine
        if engine.dialect.name == "postgresql":
            with engine.connect() as conn, conn.begin():
                conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"),
                             {"k": f"integration-lifecycle:{integration_id}"})
                yield
        else:
            with _LOCAL_LIFECYCLE_LOCKS.setdefault(integration_id, threading.Lock()):
                yield

    def _where(self, provider: str):
        return (RuntimeSetting.scope_type == "global", RuntimeSetting.scope_id == "*",
                RuntimeSetting.key == self._key(provider))

    def snapshot(self, provider: str) -> RowSnapshot:
        if not self.available:
            return RowSnapshot()
        with Session(self._store.engine) as session:
            row = session.exec(select(RuntimeSetting).where(*self._where(provider))).first()
            if row is None:
                return RowSnapshot()
            row_id, raw = row.id, row.value_json
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        record = self._record(provider, data) if isinstance(data, dict) else None
        return RowSnapshot(row_id, raw, record)

    def replace(self, provider: str, expected: RowSnapshot, record: ConnectionRecord) -> bool:
        """Write ``record`` only if the row is still exactly ``expected``.

        Returns False when another writer got there first (changed or deleted
        the row, or inserted one where none was), so the caller can re-read.
        """
        value = json.dumps(self._payload(record), ensure_ascii=False)
        with Session(self._store.engine) as session:
            if not expected.exists:
                session.add(RuntimeSetting(scope_type="global", scope_id="*",
                                           key=self._key(provider), value_json=value))
                try:
                    session.commit()
                except IntegrityError:  # unique (scope_type, scope_id, key)
                    session.rollback()
                    return False
                return True
            result = session.execute(update(RuntimeSetting).where(
                RuntimeSetting.id == expected.row_id, RuntimeSetting.value_json == expected.raw,
            ).values(value_json=value, updated_at=datetime.now(timezone.utc)))
            session.commit()
            return result.rowcount == 1

    def remove(self, provider: str, expected: RowSnapshot) -> bool:
        """Delete the row only if it is still exactly ``expected``."""
        with Session(self._store.engine) as session:
            result = session.execute(delete(RuntimeSetting).where(
                RuntimeSetting.id == expected.row_id, RuntimeSetting.value_json == expected.raw,
            ))
            session.commit()
            return result.rowcount == 1

    def consume_state(self, integration_id: str, state: str, browser: str) -> dict:
        """Atomically consume a matching, unexpired, browser-bound pending flow.

        A single pending flow per integration keeps abandoned state bounded.
        Compare-and-delete also works when multiple app workers race a callback.
        """
        if not self.available:
            raise IntegrationError("storage_unavailable")
        key = self._key(f"pending:{integration_id}")
        with Session(self._store.engine) as session:
            row = session.exec(select(RuntimeSetting).where(
                RuntimeSetting.scope_type == "global", RuntimeSetting.scope_id == "*",
                RuntimeSetting.key == key,
            )).first()
            if row is None:
                raise IntegrationError("invalid_state")
            raw = row.value_json
            payload = json.loads(raw)
            pending = json.loads(crypto.decrypt(payload["secret_enc"]))
            if (payload.get("status") != "pending" or not state or not browser or pending["expires_at"] < time.time()
                    or not secrets.compare_digest(pending["state_hash"], digest(state))
                    or not secrets.compare_digest(pending["browser_hash"], digest(browser))):
                raise IntegrationError("invalid_state")
            payload["status"] = "exchanging"
            claimed = json.dumps(payload)
            result = session.execute(update(RuntimeSetting).where(
                RuntimeSetting.id == row.id, RuntimeSetting.value_json == raw,
            ).values(value_json=claimed))
            if result.rowcount != 1:
                raise IntegrationError("invalid_state")
            session.commit()
            pending["claim"] = claimed
            return pending

    def commit_connection(self, integration_id: str, claim: str, record: ConnectionRecord, *, provisional: bool = False) -> None:
        """Commit only while this callback still owns the pending flow.

        Disconnect, configuration changes, or a newer login invalidate the claim
        even if the token exchange is already in flight.
        """
        key = self._key(f"pending:{integration_id}")
        now = datetime.now(timezone.utc).isoformat()
        record.connected_at = (record.connected_at or now) if not provisional else None
        record.updated_at = now
        target = f"unverified:{integration_id}" if provisional else integration_id
        payload = record.public()
        payload.pop("provider")
        payload.pop("connected")
        payload["secret_enc"] = crypto.encrypt(json.dumps(record.secret))
        with Session(self._store.engine) as session:
            result = session.execute(delete(RuntimeSetting).where(
                RuntimeSetting.scope_type == "global", RuntimeSetting.scope_id == "*",
                RuntimeSetting.key == key, RuntimeSetting.value_json == claim,
            ))
            if result.rowcount != 1:
                raise IntegrationError("invalid_state")
            row = session.exec(select(RuntimeSetting).where(
                RuntimeSetting.scope_type == "global", RuntimeSetting.scope_id == "*",
                RuntimeSetting.key == self._key(target),
            )).first()
            if row is None:
                row = RuntimeSetting(scope_type="global", scope_id="*", key=self._key(target), value_json="{}")
            row.value_json = json.dumps(payload)
            session.add(row)
            if not provisional:
                session.execute(delete(RuntimeSetting).where(
                    RuntimeSetting.scope_type == "global", RuntimeSetting.scope_id == "*",
                    RuntimeSetting.key == self._key(f"unverified:{integration_id}"),
                ))
            session.commit()


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def validate_redirect(uri: str, integration_id: str = "google-keep") -> str:
    parsed = urlsplit(uri)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment or parsed.path != callback_path(integration_id)):
        raise IntegrationError("invalid_redirect_uri")
    return uri


class IntegrationConnections:
    def __init__(self, config, *, store=None, client_factory=httpx.Client):
        self.store = store if store is not None else IntegrationStore(config)
        self.client_factory = client_factory

    def descriptor(self, integration_id: str) -> dict:
        definition = REGISTRY[integration_id]
        client = self.store.load(f"client:{integration_id}")
        connection = self.store.load(integration_id)
        configured = bool(client and client.secret.get("client_secret"))
        workspace = self.store.load(f"workspace:{integration_id}")
        workspace_public = {
            "configured": bool(workspace and workspace.secret.get("private_key")),
            **(workspace.meta if workspace else {}),
        }
        return {
            **definition,
            "configured": configured or workspace_public["configured"],
            "workspace": workspace_public,
            "workspace_admin_scopes": [OAUTH.get(integration_id, {"required_scope": KEEP_SCOPE})["required_scope"]],
            # Other integrations' saved Workspace keys this one may reuse by reference.
            "workspace_sources": [
                other for other in OAUTH if other != integration_id
                and "service_account_delegation" in REGISTRY[other].get("auth_methods", [REGISTRY[other]["auth_method"]])
                and (source := self.store.load(f"workspace:{other}")) is not None and source.secret.get("private_key")
            ] if "service_account_delegation" in definition.get("auth_methods", []) else [],
            "has_unverified_credentials": self.store.load(f"unverified:{integration_id}") is not None,
            "reauthorization_required": bool(connection and connection.status == "connected"
                and not granted_all(integration_id, connection.meta.get("scopes", []))),
            "client": {
                "client_id": client.meta.get("client_id", "") if client else "",
                "redirect_uri": client.meta.get("redirect_uri", "") if client else "",
                "has_client_secret": configured,
            },
            "connection": (connection or ConnectionRecord(provider=integration_id)).public(),
        }

    def _delegation_scope(self, integration_id: str) -> str:
        definition = REGISTRY.get(integration_id, {})
        if "service_account_delegation" not in definition.get("auth_methods", [definition.get("auth_method")]):
            raise IntegrationError("workspace_not_supported")
        return OAUTH[integration_id]["required_scope"]

    def configure_workspace(self, integration_id: str, raw: str | None, subject: str, copy_from: str | None = None):
        """Save this integration's Workspace key, pasted or copied from another integration's.

        A copy reuses the stored key server-side, so it never crosses the
        browser again; Google still authorizes each scope separately.
        """
        self._delegation_scope(integration_id)
        if copy_from is not None:
            if copy_from == integration_id or copy_from not in self.descriptor(integration_id)["workspace_sources"]:
                raise IntegrationError("workspace_source_unavailable")
            source = self.store.load(f"workspace:{copy_from}")
            if not source or not source.secret.get("private_key"):
                raise IntegrationError("workspace_source_unavailable")  # removed since the allowlist read
            try:
                meta, _ = validate_service_account(json.dumps({
                    "type": "service_account", "token_uri": TOKEN_URL,
                    "client_email": source.meta["client_email"], "client_id": source.meta["client_id"],
                    "private_key_id": source.meta["private_key_id"], "project_id": source.meta["project_id"],
                    "private_key": source.secret["private_key"],
                }), subject)
            except (WorkspaceAuthError, KeyError) as exc:
                raise IntegrationError("invalid_service_account_key") from exc
            secret = {"private_key": source.secret["private_key"]}
        else:
            try:
                meta, secret = validate_service_account(raw or "", subject)
            except WorkspaceAuthError as exc:
                raise IntegrationError(str(exc)) from exc
        previous = self.store.load(f"workspace:{integration_id}")
        connection = self.store.load(integration_id)
        replaced = (connection and connection.auth_method == "service_account_delegation"
                    and (not previous or previous.meta != meta or previous.secret != secret))
        if replaced:
            # Drop the connection before the new key lands so no refresh can
            # pair the old verified record with the new key.
            self.store.delete(integration_id)
        self.store.save(ConnectionRecord(provider=f"workspace:{integration_id}", status="configured",
                                         auth_method="service_account_delegation", meta=meta, secret=secret))
        self.store.delete(f"pending:{integration_id}")
        self.store.delete(f"unverified:{integration_id}")
        return self.descriptor(integration_id)

    def verify_workspace(self, integration_id: str):
        scope = self._delegation_scope(integration_id)
        oauth = OAUTH[integration_id]
        config = self.store.load(f"workspace:{integration_id}")
        if not config or not config.secret.get("private_key"):
            raise IntegrationError("workspace_not_configured")
        # Reuse the atomic claim so disconnect/reconfiguration invalidates in-flight verification.
        state, browser = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.store.save(ConnectionRecord(provider=f"pending:{integration_id}", status="pending", secret={
            "state_hash": digest(state), "browser_hash": digest(browser), "expires_at": time.time() + 120,
        }))
        pending = self.store.consume_state(integration_id, state, browser)
        current = self.store.load(f"workspace:{integration_id}")
        if not current or current.meta != config.meta or current.secret != config.secret:
            raise IntegrationError("invalid_state")
        try:
            with self.client_factory(timeout=20, follow_redirects=False) as http:
                token, expires_at = delegated_token(http, config.meta, config.secret, scope)
                probe = http.get(oauth["probe_url"], params=oauth["probe_params"],
                                 headers={"Authorization": f"Bearer {token}"})
                if probe.status_code != 200:
                    raise IntegrationError(keep_failure_code(probe, oauth["error_prefix"]))
        except WorkspaceAuthError as exc:
            raise IntegrationError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise IntegrationError("google_unavailable") from exc
        subject = config.meta["subject"]
        self.store.commit_connection(integration_id, pending["claim"], ConnectionRecord(
            provider=integration_id, status="connected", auth_method="service_account_delegation",
            account=subject,
            meta={"client_id": config.meta["client_id"], "scopes": [scope], "google_subject": subject,
                  "service_account_email": config.meta["client_email"], "workspace_domain": config.meta["workspace_domain"],
                  "key_digest": digest(config.secret["private_key"]),
                  "verified_at": time.time(), "expires_at": expires_at, "read_only": oauth["read_only"]},
            secret={"access_token": token},
        ))
        return self.descriptor(integration_id)

    def configure(self, integration_id: str, client_id: str, client_secret: str | None, redirect_uri: str):
        if integration_id not in OAUTH:
            raise IntegrationError("unsupported_integration")
        redirect_uri = validate_redirect(redirect_uri, integration_id)
        if not client_id.endswith(".apps.googleusercontent.com"):
            raise IntegrationError("invalid_client_id")
        previous = self.store.load(f"client:{integration_id}")
        same_client = bool(previous and previous.meta.get("client_id") == client_id)
        secret = client_secret or (previous.secret.get("client_secret") if same_client else None)
        if not secret:
            raise IntegrationError("missing_client_secret")
        self.store.save(ConnectionRecord(
            provider=f"client:{integration_id}", status="configured",
            meta={"client_id": client_id, "redirect_uri": redirect_uri},
            secret={"client_secret": secret},
        ))
        # A flow created with different client settings must not finish afterward.
        self.store.delete(f"pending:{integration_id}")
        self.store.delete(f"unverified:{integration_id}")
        return self.descriptor(integration_id)

    def start(self, integration_id: str, return_to: str, origin: str) -> dict:
        if return_to not in RETURN_PATHS:
            raise IntegrationError("invalid_return_path")
        client = self.store.load(f"client:{integration_id}")
        if not client or not client.secret.get("client_secret"):
            raise IntegrationError("client_not_configured")
        uri = validate_redirect(client.meta["redirect_uri"], integration_id)
        parsed = urlsplit(uri)
        if origin != f"{parsed.scheme}://{parsed.netloc}":
            raise IntegrationError("callback_origin_mismatch")
        state, browser, verifier = (secrets.token_urlsafe(32) for _ in range(3))
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        self.store.save(ConnectionRecord(
            provider=f"pending:{integration_id}", status="pending", secret={
                "state_hash": digest(state), "browser_hash": digest(browser),
                "verifier": verifier, "expires_at": time.time() + 600,
                "redirect_uri": uri, "return_to": return_to,
                "client_id": client.meta["client_id"],
            },
        ))
        # Keep scopes cannot be shown on Google's user-consent screen. Never
        # force consent (kept for every integration; Google still issues a
        # refresh token on first grant and refresh reuse covers later ones), including when recovering a missing offline token.
        # Live acceptance: forcing consent returned invalid_scope (TASK-906).
        params = {
            "client_id": client.meta["client_id"], "redirect_uri": uri,
            "response_type": "code", "scope": " ".join(REGISTRY[integration_id]["admin_scopes"]),
            "access_type": "offline", "prompt": OAUTH[integration_id].get("prompt", "select_account"), "state": state,
            "code_challenge": challenge, "code_challenge_method": "S256",
        }
        return {"authorization_url": "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params), "browser": browser}

    def finish(self, integration_id: str, state: str, browser: str, code: str, error: str) -> str:
        oauth = OAUTH[integration_id]
        pending = self.store.consume_state(integration_id, state, browser)
        if error:
            raise IntegrationError("google_scope_not_authorized" if error == "invalid_scope" else "authorization_denied")
        if not code:
            raise IntegrationError("missing_code")
        client = self.store.load(f"client:{integration_id}")
        if not client or client.meta["client_id"] != pending["client_id"]:
            raise IntegrationError("client_not_configured")
        try:
            with self.client_factory(timeout=20, follow_redirects=False) as http:
                response = http.post("https://oauth2.googleapis.com/token", data={
                    "client_id": pending["client_id"], "client_secret": client.secret["client_secret"],
                    "code": code, "code_verifier": pending["verifier"],
                    "redirect_uri": pending["redirect_uri"], "grant_type": "authorization_code",
                })
                if response.status_code != 200:
                    raise IntegrationError("token_exchange_failed")
                token = response.json()
                expires_in = int(token.get("expires_in", 3600))
                if expires_in <= 0:
                    raise IntegrationError("token_exchange_failed")
                if not granted_all(integration_id, token.get("scope", "").split()):
                    raise IntegrationError(f"missing_{oauth['error_prefix']}_scope")
                if not token.get("access_token"):
                    raise IntegrationError("token_exchange_failed")
                headers = {"Authorization": f"Bearer {token['access_token']}"}
                identity = http.get("https://openidconnect.googleapis.com/v1/userinfo", headers=headers)
                if identity.status_code != 200:
                    raise IntegrationError("account_verification_failed")
                user = identity.json()
                probe_account = oauth.get("probe_account")
                has_email = bool(user.get("email")) and user.get("email_verified") is True
                if not user.get("sub") or (not has_email and not probe_account):
                    raise IntegrationError("account_verification_failed")
                account = user["email"] if has_email else ""
                # Google may omit a refresh token on subsequent authorizations. Reuse
                # only a token belonging to the same client, subject, and full grant;
                # it is re-read under the lifecycle lock at commit (see _reusable_refresh).
                borrowed = not token.get("refresh_token")
                refresh_token = token.get("refresh_token") or self._reusable_refresh(
                    integration_id, pending["client_id"], user["sub"])
                # Probe even without offline access: don't hide the original denial.
                # Retain OAuth credentials separately if verification fails, never as connected.
                failure = None
                try:
                    probe = http.get(oauth["probe_url"], params=oauth["probe_params"], headers=headers)
                    if probe.status_code != 200:
                        failure = keep_failure_code(probe, oauth["error_prefix"])
                    elif probe_account:
                        failure, label = probe_account(probe.json())
                        account = label or account
                except httpx.HTTPError:
                    failure = "google_unavailable"
                account = account or user["sub"]
                if failure or not refresh_token:
                    with self.store.lifecycle(integration_id):
                        if borrowed:
                            refresh_token = self._reusable_refresh(integration_id, pending["client_id"], user["sub"])
                        self.store.commit_connection(integration_id, pending["claim"], ConnectionRecord(
                            provider=integration_id, status="unverified", auth_method="oauth_redirect",
                            account=account,
                            meta={"google_subject": user["sub"], "scopes": token["scope"].split(),
                                  "client_id": pending["client_id"], "expires_at": time.time() + expires_in,
                                  "verification_error": failure or "offline_access_required"},
                            secret={"access_token": token["access_token"],
                                    **({"refresh_token": refresh_token} if refresh_token else {})},
                        ), provisional=True)
                    raise IntegrationError(failure or "offline_access_required")
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise IntegrationError("google_unavailable") from exc
        # A refresh on use may have rotated the borrowed token while the probe ran;
        # resolve it again under the same lock that refresh writes under.
        with self.store.lifecycle(integration_id):
            if borrowed:
                refresh_token = self._reusable_refresh(integration_id, pending["client_id"], user["sub"])
                if not refresh_token:
                    raise IntegrationError("offline_access_required")
            self.store.commit_connection(integration_id, pending["claim"], ConnectionRecord(
                provider=integration_id, status="connected", auth_method="oauth_redirect",
                account=account,
                meta={"google_subject": user["sub"], "scopes": token["scope"].split(),
                      "client_id": pending["client_id"], "verified_at": time.time(),
                      "expires_at": time.time() + expires_in,
                      "read_only": oauth["read_only"]},
                secret={"access_token": token["access_token"], "refresh_token": refresh_token},
            ))
        return pending["return_to"]

    def _reusable_refresh(self, integration_id: str, client_id: str, subject: str) -> str | None:
        """The newest stored refresh token for the same client, subject and full grant.

        The connected record wins over a provisional one: it is the one a
        refresh on use rotates.
        """
        for key in (integration_id, f"unverified:{integration_id}"):
            previous = self.store.load(key)
            if (previous and previous.meta.get("client_id") == client_id
                    and previous.meta.get("google_subject") == subject
                    and granted_all(integration_id, previous.meta.get("scopes", []))
                    and previous.secret.get("refresh_token")):
                return previous.secret["refresh_token"]
        return None

    def access_token(self, integration_id: str) -> str:
        """A current access token for a browser-OAuth connection; the app refreshes it.

        Callers never see the refresh token. A refresh writes compare-and-set
        under the integration's lifecycle lock, so concurrent callers and a
        disconnect or reconnect can't resurrect or overwrite a newer record.
        """
        prefix = OAUTH[integration_id]["error_prefix"]
        current = self.store.load(integration_id)
        if not current or current.status != "connected" or current.auth_method != "oauth_redirect":
            raise IntegrationError(f"{prefix}_not_connected")
        if current.secret.get("access_token") and current.meta.get("expires_at", 0) > time.time() + REFRESH_MARGIN_S:
            return current.secret["access_token"]
        with self.store.lifecycle(integration_id):
            row = self.store.snapshot(integration_id)
            record = row.record
            if not record or record.status != "connected" or record.auth_method != "oauth_redirect":
                raise IntegrationError(f"{prefix}_not_connected")
            if record.secret.get("access_token") and record.meta.get("expires_at", 0) > time.time() + REFRESH_MARGIN_S:
                return record.secret["access_token"]  # another caller just refreshed
            client = self.store.load(f"client:{integration_id}")
            refresh = record.secret.get("refresh_token")
            if not refresh or not client or client.meta.get("client_id") != record.meta.get("client_id"):
                raise IntegrationError(f"{prefix}_reauthorization_required")
            try:
                with self.client_factory(timeout=20, follow_redirects=False) as http:
                    response = http.post(TOKEN_URL, data={
                        "client_id": client.meta["client_id"], "client_secret": client.secret.get("client_secret", ""),
                        "refresh_token": refresh, "grant_type": "refresh_token",
                    })
                if response.status_code in (400, 401):
                    # invalid_grant: revoked, expired (Testing consent screens expire
                    # after 7 days) or the password changed. Only a new sign-in fixes it.
                    raise IntegrationError(f"{prefix}_reauthorization_required")
                if response.status_code != 200:
                    raise IntegrationError("google_unavailable")
                token = response.json()
                access, lifetime = token["access_token"], int(token.get("expires_in", 3600))
                if not isinstance(access, str) or not access or lifetime <= 0:
                    raise ValueError("token")
            except httpx.HTTPError as exc:
                raise IntegrationError("google_unavailable") from exc
            except (ValueError, KeyError, TypeError) as exc:
                raise IntegrationError("google_unavailable") from exc
            record.secret = {**record.secret, "access_token": access,
                             **({"refresh_token": token["refresh_token"]} if token.get("refresh_token") else {})}
            record.meta = {**record.meta, "expires_at": time.time() + lifetime}
            if not self.store.replace(integration_id, row, record):
                raise IntegrationError("connection_in_progress")
            return access

    def disconnect(self, integration_id: str) -> bool:
        self.store.delete(f"pending:{integration_id}")
        removed_unverified = self.store.delete(f"unverified:{integration_id}")
        removed_workspace = self.store.delete(f"workspace:{integration_id}")
        return self.store.delete(integration_id) or removed_unverified or removed_workspace

