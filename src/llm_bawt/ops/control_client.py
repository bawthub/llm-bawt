"""The app's client for the ops control listener (TASK-1169 S3a).

``prepare`` returns the ops service's snapshot or raises ``OpsDispatchError``
with the ops service's own refusal code. Anything else (connection refused, a
timeout, a 5xx, a busy server after one retry, an old reconciler's 404/405, a
body that isn't the control protocol, a snapshot whose hash doesn't verify)
raises ``ops_unavailable``: the caller creates nothing and opens no approval.
There is no local fallback, since this process reads no Docker.
"""
from __future__ import annotations

import hashlib
import logging
import time

import httpx

from .control_protocol import (AWAY_NETWORK_PATH, BOT_KEY_PATH, CANCEL_PATH, CLIENT_TIMEOUT_SECONDS, CODE_PATTERN,
                               EXECUTORS_PATH, HELPER_PAIRING_PATH, PREPARE_PATH, PROTOCOL_FIELD, PROTOCOL_VERSION, REFUSAL_STATUSES, REQUEST_PATH,
                               control_token)
from .service import OpsDispatchError, OpsService
from .validation import canonical_json

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = CLIENT_TIMEOUT_SECONDS
#: The control server's Retry-After for ``ops_busy``.
BUSY_RETRY_SECONDS = 2.0
UNAVAILABLE = "ops_unavailable"


def _unavailable(detail: str, *, write=False) -> OpsDispatchError:
    if write:
        return OpsDispatchError("ops_request_unknown",
                                f"The ops request outcome is unknown: {detail}. An approval may exist; "
                                "do not create a new intent or retry automatically.")
    return OpsDispatchError(UNAVAILABLE, f"ops_unavailable: the ops service could not prepare this: {detail}; "
                                         "nothing was created")


def _verified_snapshot(snapshot) -> dict:
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("snapshot_hash"), str):
        raise _unavailable("the response carries no snapshot")
    body = {key: value for key, value in snapshot.items() if key != "snapshot_hash"}
    if hashlib.sha256(canonical_json(body).encode()).hexdigest() != snapshot["snapshot_hash"]:
        raise _unavailable("the snapshot's content hash does not verify")
    return snapshot


class OpsControlClient:
    def __init__(self, base_url: str, *, token_source=control_token,
                 timeout: float = DEFAULT_TIMEOUT_SECONDS, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep):
        self.base_url = base_url.rstrip("/")
        self._token_source = token_source
        self._timeout = timeout
        self._transport = transport
        self._sleep = sleep

    def prepare(self, operation_slug: str, args: dict | None) -> dict:
        body = self._call("POST", PREPARE_PATH, {"operation": operation_slug, "args": args})
        return _verified_snapshot(body.get("snapshot"))

    def request_invocation(self, envelope: dict) -> dict:
        result = self._call("POST", REQUEST_PATH, envelope, write=True)
        if result.get("status") not in {"catalog_allow", "approval_required", "approval_pending"}:
            raise _unavailable("the response carries no durable invocation outcome", write=True)
        if result["status"] != "catalog_allow" and not isinstance(result.get("approval_request_id"), str):
            raise _unavailable("the response carries no request identity", write=True)
        return result

    def executor_readiness(self) -> dict[str, str | None]:
        readiness = self._call("GET", EXECUTORS_PATH, None).get("executors")
        if not isinstance(readiness, dict) or not all(
                isinstance(kind, str) and (reason is None or isinstance(reason, str))
                for kind, reason in readiness.items()):
            raise _unavailable("the response carries no executor readiness")
        return readiness

    def bot_public_key(self) -> dict:
        key = self._call("GET", BOT_KEY_PATH, None).get("bot_key")
        if not isinstance(key, dict) or not isinstance(key.get("public_key"), str):
            raise _unavailable("the response carries no bot key")
        return key

    def away_network(self) -> dict:
        view = self._call("GET", AWAY_NETWORK_PATH, None).get("away_network")
        if not isinstance(view, dict) or not isinstance(view.get("state"), str):
            raise _unavailable("the response carries no remote access state")
        return view

    def helper_pairing(self, code: str, *, settings: dict | None = None, actor: str | None = None) -> dict:
        """The PC that shows this code; with settings, the helper PC it became."""
        helper = self._call("POST", HELPER_PAIRING_PATH, {"code": code, "settings": settings, "actor": actor}).get("helper")
        if not isinstance(helper, dict):
            raise _unavailable("the response carries no helper PC")
        return helper

    def cancel_own_job(self, job_id: str, *, bot_id: str, reason: str | None) -> str:
        """The outcome of ``OpsService.cancel_own_job`` there. Safe to repeat."""
        try:
            outcome = self._call("POST", CANCEL_PATH, {"job_id": job_id, "bot_id": bot_id, "reason": reason}
                                 ).get("outcome")
        except OpsDispatchError as exc:
            logger.warning("ops cancel of %s not confirmed: %s", job_id, exc)
            outcome = None
        if not isinstance(outcome, str):
            raise OpsDispatchError(UNAVAILABLE, "The ops service did not confirm the cancel, so the job may still "
                                                "be running. Cancel it again.")
        return outcome

    def _call(self, method: str, path: str, payload, *, write=False) -> dict:
        try:
            token = self._token_source()
        except Exception as exc:  # noqa: BLE001 - an unusable key means no call
            raise _unavailable(f"the ops control token is unavailable ({type(exc).__name__})") from exc
        headers = {"Authorization": f"Bearer {token}"}
        # One retry, only where nothing ran: a connection that never opened,
        # or a busy server that refused before doing any work.
        for attempt in (1, 2):
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                    response = client.request(method, self.base_url + path, headers=headers,
                                              **({"json": payload} if payload is not None else {}))
            except httpx.ConnectError as exc:
                if attempt == 1:
                    continue
                raise _unavailable(f"cannot connect ({type(exc).__name__})", write=write) from exc
            except httpx.HTTPError as exc:
                raise _unavailable(f"the request failed ({type(exc).__name__})", write=write) from exc
            body = self._protocol_body(response)
            if response.status_code == 503 and body is not None and body.get("code") == "ops_busy" and attempt == 1:
                self._sleep(BUSY_RETRY_SECONDS)
                continue
            return self._result(response, body, write=write)
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _protocol_body(response) -> dict | None:
        try:
            body = response.json()
        except ValueError:
            return None
        if not isinstance(body, dict) or body.get(PROTOCOL_FIELD) != PROTOCOL_VERSION:
            return None
        return body

    @staticmethod
    def _result(response, body, *, write=False) -> dict:
        if body is None:
            raise _unavailable(f"HTTP {response.status_code} is not an ops control response", write=write)
        if response.status_code == 200:
            return body
        refusal = body.get("refusal")
        if (response.status_code in REFUSAL_STATUSES and isinstance(refusal, dict)
                and isinstance(refusal.get("code"), str) and CODE_PATTERN.fullmatch(refusal["code"])
                and isinstance(refusal.get("message"), str)):
            raise OpsDispatchError(refusal["code"], refusal["message"])
        code = body.get("code") if isinstance(body.get("code"), str) else "unknown"
        raise _unavailable(f"HTTP {response.status_code} {code}", write=write)


def build_admission_ops_service(config, store) -> OpsService:
    """The app's OpsService (TASK-1169 S3c): admits and reads, prepares through
    the ops service, and builds no Docker client or release executor."""
    return OpsService(store, admission_only=True, preparer=OpsControlClient(config.OPS_CONTROL_URL))


__all__ = ["OpsControlClient", "build_admission_ops_service"]
