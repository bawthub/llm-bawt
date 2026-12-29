"""Provider-connect routes — /v1/providers.

Drives the reusable "connect a provider" flow (device OAuth / api key) used by
the first-run wizard and settings UI. Phase 1 ships GitHub (device flow) + the
internal git-credential endpoint that feeds the tenant bridge's git helper.

Adapter network calls are sync (httpx); we run them in a threadpool so the async
event loop isn't blocked.
"""

from __future__ import annotations

import logging
import re

import httpx

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ...task_turn_context import (
    TASK_TURN_CONTEXT_HEADER,
    TaskTurnContextError,
    open_task_turn_context,
)
from .. import bridge_gate
from ..bot_admin_access import record_call
from ..dependencies import get_service
from ...utils.health_changes import health_changes, publish
from ..http_errors import internal_error
from ..model_catalog_reload import reload_model_catalog
from ...providers.account_numbers import account_number
from ...providers.base import (
    AUTH_API_KEY,
    AUTH_CLI_OAUTH,
    AUTH_DEVICE_OAUTH,
    STATUS_CONNECTED,
    without_account,
)
from ...providers.key_accounts import KeyChanged
from ...providers.ollama import AUTH_ENDPOINT
from ...providers.github import GitHubAdapter, GitHubConfigError, GitHubNotConnectedError, parse_repository
from ...providers.registry import all_adapters, get_adapter, lists_every_account
from .service_auth import WEB_USER_HEADER, LimitedTo, refuse_non_admin, require_service_token

logger = logging.getLogger(__name__)

router = APIRouter()
# BawtHub-server only (TASK-2370): the bridges and the LAN never hold this bearer.
_SERVICE = [Depends(require_service_token)]


class PollRequest(BaseModel):
    device_code: str
    user_code: str = ""


class CliLoginCompleteRequest(BaseModel):
    session_id: str
    code: str


class SelectReposRequest(BaseModel):
    installation_id: int
    repos: list[str] | None = None


class ApiKeyRequest(BaseModel):
    api_key: SecretStr


class GitHubAppConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    app_id: SecretStr
    client_id: SecretStr
    private_key: SecretStr


def _adapter_or_404(provider_id: str):
    service = get_service()
    adapter = get_adapter(service.config, provider_id)
    if adapter is None:
        raise HTTPException(status_code=404, detail=f"Unknown provider '{provider_id}'")
    return adapter


def _health_for(adapter, health: dict, limited: str | None) -> dict:
    """A server-URL provider's health text names the server's address, which is an admin's to see."""
    return {**health, "detail": None} if limited is not None and AUTH_ENDPOINT in adapter.auth_methods else health


def _descriptor_for(adapter, limited: str | None) -> dict:
    """The adapter's descriptor; for a non-admin, without whose account or which server it uses."""
    shown = adapter.descriptor()
    if limited is None:
        return shown
    shown = {**shown, "connection": without_account(shown["connection"]),
             "health": _health_for(adapter, shown["health"], limited)}
    if "endpoint_default" in shown:
        shown["endpoint_default"] = ""
    return shown


@router.get("/v1/providers")
async def list_providers(limited: LimitedTo = None):
    service = get_service()
    # TASK-2672: descriptors read health, which can query the DB; off the loop.
    return {"providers": await run_in_threadpool(
        lambda: [_descriptor_for(a, limited) for a in all_adapters(service.config)])}


_GUIDE_FIELDS = ("category", "description", "credential_help", "setup_url")


def _credential_guide(adapter) -> dict[str, str]:
    """What a failing credential is for and how to replace it (TASK-2728).

    Read from the adapter's own descriptor so the alert and the settings card
    say the same thing; only non-empty strings, and never health or secrets.
    """
    try:
        desc = adapter.descriptor()
    except Exception as e:  # noqa: BLE001 — the alert still shows without a guide
        logger.warning("descriptor failed for %s: %s", adapter.id, e)
        return {}
    return {k: v for k in _GUIDE_FIELDS if isinstance(v := desc.get(k), str) and v.strip()}


@router.get("/v1/providers/health")
async def providers_health(limited: LimitedTo = None):
    """Cheap aggregate credential health for UI polling (TASK-637).

    No secrets, no PTY, no upstream calls — file/DB reads only. Registered
    BEFORE the ``{provider_id}`` route so "health" isn't captured as an id.

    ``complete`` says the list holds every provider and account there is, so an
    id missing from it no longer exists; BawtHub deletes that id's health check.
    """
    service = get_service()

    def _collect() -> tuple[list[dict], bool]:
        out = []
        complete = lists_every_account(service.config)
        for a in all_adapters(service.config):
            try:
                h = a.health()
            except Exception as e:  # noqa: BLE001 — one bad adapter must not hide the rest
                # Log the text; the response gets the type only, since a DB
                # error names the DB host and user (TASK-1561).
                logger.warning("health probe failed for %s: %s", a.id, e)
                h = {"state": "unknown", "detail": f"health probe failed ({type(e).__name__})"}
            out.append({
                "id": a.id,
                "label": a.label,
                **(_credential_guide(a) if h.get("state") in ("warning", "broken") else {}),
                **_health_for(a, h, limited),
                # TASK-2104: a server-URL provider's failures aren't credential problems.
                "endpoint": AUTH_ENDPOINT in a.auth_methods,
            })
        return out, complete

    providers, complete = await run_in_threadpool(_collect)
    # TASK-2105 S3: wake BawtHub when the next reported credential expires.
    health_changes().arm_expiry([p.get("expires_at") for p in providers])
    return {"providers": providers, "complete": complete}


@router.get("/v1/providers/{provider_id}")
async def get_provider(provider_id: str, limited: LimitedTo = None):
    return await run_in_threadpool(_descriptor_for, _adapter_or_404(provider_id), limited)


@router.post("/v1/providers/{provider_id}/connect/start", dependencies=_SERVICE)
async def connect_start(provider_id: str):
    adapter = _adapter_or_404(provider_id)
    if not adapter.supports(AUTH_DEVICE_OAUTH):
        raise HTTPException(status_code=400, detail=f"{provider_id} has no device flow")
    try:
        start = await run_in_threadpool(adapter.start_device_flow)
    except GitHubConfigError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:  # noqa: BLE001
        logger.warning("device flow start failed for %s: %s", provider_id, e)
        raise HTTPException(status_code=502, detail="provider error")
    return {
        "user_code": start.user_code,
        "verification_uri": start.verification_uri,
        "device_code": start.device_code,
        "interval": start.interval,
        "expires_in": start.expires_in,
    }


@router.post("/v1/providers/{provider_id}/connect/poll", dependencies=_SERVICE)
async def connect_poll(provider_id: str, body: PollRequest):
    adapter = _adapter_or_404(provider_id)
    if not adapter.supports(AUTH_DEVICE_OAUTH):
        raise HTTPException(status_code=400, detail=f"{provider_id} has no device flow")
    try:
        result = await run_in_threadpool(adapter.poll_device_flow, body.device_code, body.user_code)
    except GitHubConfigError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:  # noqa: BLE001
        logger.warning("device flow poll failed for %s: %s", provider_id, e)
        raise HTTPException(status_code=502, detail="provider error")
    out = {"status": result.status, "detail": result.detail}
    if result.record is not None:
        out["connection"] = result.record.public()
    return out


# --- CLI-driven OAuth (e.g. Claude subscription login) ----------------------
@router.post("/v1/providers/{provider_id}/login/start", dependencies=_SERVICE)
async def cli_login_start(provider_id: str):
    """Spawn the provider's login CLI under a PTY and return the authorize URL.

    The live process is held server-side keyed by ``session_id`` until the user
    submits the pasted code via ``/login/complete``.
    """
    adapter = _adapter_or_404(provider_id)
    if not adapter.supports(AUTH_CLI_OAUTH):
        raise HTTPException(status_code=400, detail=f"{provider_id} has no cli login")
    try:
        start = await run_in_threadpool(adapter.start_cli_login)
    except Exception as e:  # noqa: BLE001
        logger.warning("cli login start failed for %s: %s", provider_id, e)
        raise HTTPException(status_code=502, detail="login error")
    return {
        "session_id": start.session_id,
        "verification_uri": start.verification_uri,
        "instructions": start.instructions,
    }


@router.post("/v1/providers/{provider_id}/login/complete", dependencies=_SERVICE)
async def cli_login_complete(provider_id: str, body: CliLoginCompleteRequest):
    """Submit the pasted code into the live login session; persist on success."""
    adapter = _adapter_or_404(provider_id)
    if not adapter.supports(AUTH_CLI_OAUTH):
        raise HTTPException(status_code=400, detail=f"{provider_id} has no cli login")
    result = await run_in_threadpool(
        adapter.complete_cli_login, body.session_id, body.code
    )
    if result.status != "connected":
        raise HTTPException(status_code=400, detail=result.detail or "login failed")
    out = {"status": result.status, "detail": result.detail}
    if result.record is not None:
        out["connection"] = result.record.public()
    return out


# --- App-authorized browser OAuth (separate from Codex) --------------------
class BrowserLoginRequest(BaseModel):
    session_id: str
    callback_url: str = ""


def _browser_adapter(provider_id: str):
    from ...providers.chatgpt_app import ChatGPTAppAdapter

    adapter = _adapter_or_404(provider_id)
    if not isinstance(adapter, ChatGPTAppAdapter):
        raise HTTPException(status_code=400, detail="Provider has no browser OAuth flow")
    return adapter


@router.post("/v1/providers/{provider_id}/browser/start", dependencies=_SERVICE)
async def browser_login_start(provider_id: str, response: Response):
    from ...providers.chatgpt_app_auth import SignInError

    response.headers["Cache-Control"] = "no-store"
    try:
        return await run_in_threadpool(_browser_adapter(provider_id).start_browser_login)
    except SignInError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except Exception:
        raise HTTPException(status_code=502, detail="Could not start app sign-in") from None


@router.post("/v1/providers/{provider_id}/browser/complete", dependencies=_SERVICE)
async def browser_login_complete(provider_id: str, body: BrowserLoginRequest, response: Response):
    from ...providers.chatgpt_app_auth import SignInError

    response.headers["Cache-Control"] = "no-store"
    try:
        return await run_in_threadpool(
            _browser_adapter(provider_id).complete_browser_login, body.session_id, body.callback_url,
        )
    except SignInError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except Exception:
        # Do not echo callback/code/token/SDK exception text.
        raise HTTPException(status_code=502, detail="App sign-in failed") from None


@router.post("/v1/providers/{provider_id}/browser/cancel", dependencies=_SERVICE)
async def browser_login_cancel(provider_id: str, body: BrowserLoginRequest):
    return await run_in_threadpool(_browser_adapter(provider_id).cancel_browser_login, body.session_id)


# --- API-key connect (openrouter, any future AUTH_API_KEY adapter) ----------
@router.post("/v1/providers/{provider_id}/connect/api-key", dependencies=_SERVICE)
async def connect_api_key(provider_id: str, request: Request, response: Response, bot_id: str | None = None):
    """Validate and persist an API key for a key-auth provider.

    The adapter probes the key upstream before saving; a bad key never lands
    in the CredentialStore. The key is encrypted at rest and never echoed back.
    ``bot_id`` names the bot whose form asked for it, for the record.
    """
    adapter = await run_in_threadpool(_adapter_or_404, provider_id)
    if not adapter.supports(AUTH_API_KEY):
        raise HTTPException(status_code=400, detail=f"{provider_id} has no api-key auth")
    # Parse here, rather than FastAPI's default validation response, which
    # includes invalid input (potentially the credential) in its error body.
    response.headers["Cache-Control"] = "no-store"
    try:
        body = ApiKeyRequest.model_validate(await request.json())
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=400, detail="Invalid provider credential", headers={"Cache-Control": "no-store"},
        ) from None
    await run_in_threadpool(log_for_bot, request, bot_id)
    return await save_api_key(provider_id, body.api_key.get_secret_value())


def log_for_bot(request: Request, bot_id: str | None) -> None:
    """Record a key a person saved in the form a bot put in their chat (TASK-4695)."""
    if bot_id:
        record_call(bot_id=bot_id[:128], user_id=",".join(request.headers.getlist(WEB_USER_HEADER)) or "unknown",
                    turn_id="", method=request.method, path=request.url.path)


async def save_api_key(provider_id: str, key: str) -> dict:
    """Check a key with its provider and connect it, in place of any it had."""
    adapter = await run_in_threadpool(_adapter_or_404, provider_id)
    previous = await run_in_threadpool(_stored_secret, adapter, provider_id)
    try:
        result = await run_in_threadpool(adapter.set_api_key, key)
    except KeyChanged:
        raise
    except Exception:  # noqa: BLE001 — storage/upstream errors may contain credentials
        logger.warning("api-key connect failed for %s", provider_id)
        raise HTTPException(status_code=502, detail="provider error")
    if not result.ok:
        raise HTTPException(status_code=400, detail=result.detail or "invalid API key")
    record = await run_in_threadpool(adapter.store.load, provider_id)
    from ..usage import credential_saved

    await credential_saved(provider_id, key_changed=previous is None or record is None or record.secret != previous)
    return {
        "status": "connected",
        "account": result.account,
        "connection": record.public() if record else None,
        "background_model": await run_in_threadpool(_background_model_after_connect),
    }


def _stored_secret(adapter, provider_id: str) -> dict | None:
    """The connected key's secret before a save, to tell a replacement from a re-save."""
    try:
        record = adapter.store.load(provider_id)
    except Exception:  # noqa: BLE001 — unknown prior key counts as a change
        return None
    return dict(record.secret or {}) if record is not None and record.status == STATUS_CONNECTED else None


def _background_model_after_connect() -> str | None:
    """The background job model once a new key is saved (TASK-3161).

    A fresh install has no model rows on the new route, so an unset
    ``maintenance_model`` is filled now (registering the key's small model
    from its live list) instead of on the next job, so setup can tell whether
    background jobs are really on.
    """
    from ...runtime_settings import resolve_job_model
    from ..maintenance_default import reset_cache

    try:
        reset_cache()  # an earlier miss predates this key
        return resolve_job_model(get_service().config, "maintenance_model")
    except Exception as error:  # noqa: BLE001 — the key is saved either way
        logger.warning("background model default after connect failed: %s", error)
        return None


# --- Server-URL connect (Ollama, any future AUTH_ENDPOINT adapter) ----------
class EndpointRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    api_key: SecretStr | None = None


@router.post("/v1/providers/{provider_id}/connect/endpoint", dependencies=_SERVICE)
async def connect_endpoint(provider_id: str, request: Request, response: Response):
    """Probe and save a self-hosted server URL (plus an optional key).

    Nothing is saved unless the server answers. The model catalog is reloaded
    so cached clients pick up the new URL on their next request.
    """
    adapter = _adapter_or_404(provider_id)
    if not adapter.supports(AUTH_ENDPOINT):
        raise HTTPException(status_code=400, detail=f"{provider_id} is not configured by server URL")
    response.headers["Cache-Control"] = "no-store"
    try:
        body = EndpointRequest.model_validate(await request.json())
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=400, detail="Invalid server settings", headers={"Cache-Control": "no-store"},
        ) from None
    key = body.api_key.get_secret_value() if body.api_key else None
    try:
        result = await run_in_threadpool(adapter.connect_endpoint, body.url, key)
    except Exception:  # noqa: BLE001 — storage errors may echo the key
        logger.warning("endpoint connect failed for %s", provider_id)
        raise HTTPException(status_code=502, detail="Could not save the server settings")
    if not result.ok:
        raise HTTPException(status_code=400, detail=result.detail or "server unreachable")
    await run_in_threadpool(_reload_catalog_after_endpoint_change)
    record = await run_in_threadpool(adapter.store.load, provider_id)
    return {
        "status": "connected",
        "account": result.account,
        "connection": record.public() if record else None,
    }


def _reload_catalog_after_endpoint_change() -> None:
    try:
        reload_model_catalog()
    except Exception as exc:  # noqa: BLE001 — the URL is saved; a later reload picks it up
        logger.warning("model catalog reload after endpoint change failed: %s", exc)


# --- Agent vault password (TASK-2386) ---------------------------------------
@router.get("/v1/providers/vaultwarden/password")
async def vaultwarden_password(request: Request, response: Response):
    """Internal: hand ``bw-secret`` the agent vault's master password.

    Only the ``vault`` bridge gate opens this route. That gate is always
    enforced, has no legacy secret, and refuses when its token can't be
    derived. Its token is exported to the bridges and to one host file.
    """
    bridge_gate.check(request, bridge_gate.VAULT)
    response.headers["Cache-Control"] = "no-store"

    adapter = _adapter_or_404("vaultwarden")
    password = await run_in_threadpool(adapter.api_key)
    if not password:
        raise HTTPException(status_code=503, detail="no vault credential installed")
    return {"password": password}


@router.delete("/v1/providers/{provider_id}", dependencies=_SERVICE)
async def disconnect(provider_id: str):
    adapter = await run_in_threadpool(_adapter_or_404, provider_id)
    if account_number(provider_id) > 1:
        from .provider_keys import disconnect_extra_key

        result = await disconnect_extra_key(adapter)
    else:
        result = await run_in_threadpool(adapter.disconnect)
    # File-backed credentials (Claude) can clear without a DB row (TASK-2105 S3).
    publish(f"disconnect: {provider_id}")
    return result if isinstance(result, dict) else {"disconnected": result}


# --- More Claude subscriptions (TASK-3033) -----------------------------------
@router.post("/v1/providers/claude/accounts", dependencies=_SERVICE)
async def add_claude_account():
    """Add another Claude subscription slot: its access path and endpoints.

    The new account then connects like the first (``/v1/providers/claude-N/
    login/start``) and bots move to it by pinning one of its endpoints.
    """
    from ... import claude_accounts  # noqa: PLC0415
    from ..dependencies import get_model_catalog_engine  # noqa: PLC0415
    from ...providers.claude_account_admin import add_claude_account as add  # noqa: PLC0415

    engine = get_model_catalog_engine(get_service().config)
    if engine is None:
        raise HTTPException(status_code=503, detail="Model catalog database unavailable")
    try:
        number = await run_in_threadpool(add, engine)
    except LookupError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    await run_in_threadpool(_reload_catalog_after_endpoint_change)
    publish(f"claude account added: {number}")
    return {
        "provider_id": claude_accounts.provider_id(number),
        "access_path": claude_accounts.access_path(number),
        "label": claude_accounts.label(number),
    }


# --- Claude token broker (TASK-635) -----------------------------------------
@router.get("/v1/providers/claude/token")
async def claude_access_token(
    request: Request,
    response: Response,
    force: bool = False,
    rejected_token_sha256: str | None = Query(default=None, pattern=r"^[0-9a-f]{64}$"),
    account: int = Query(default=1, ge=1, le=99),
):
    """Internal: hand a reader the current app-owned Claude access token.

    ``account`` selects which connected Claude subscription (TASK-3033): 1 is
    the first (``anthropic-oauth``), N is ``anthropic-oauth-N``.

    The claude-code bridge reads this per native inference request. After a
    401 it supplies ``force=true`` and ``rejected_token_sha256`` so an already
    rotated token is reused. The app is the SOLE refresher of the rotate-on-use
    chain — readers never refresh. Same trust model as git credentials: internal
    network plus the ``X-Bridge-Token`` broker gate (``bridge_gate``).
    """
    from ... import claude_accounts  # noqa: PLC0415
    from ...providers.claude_oauth import get_inference_token  # noqa: PLC0415

    bridge_gate.check(request, bridge_gate.BROKER)
    # The fallback is a year-long bearer: never let anything cache it.
    response.headers["Cache-Control"] = "no-store"

    # Inference only: falls back to the long-lived setup-token when the full
    # login can't serve inference (TASK-2768); usage still reads the login.
    result = await run_in_threadpool(
        get_inference_token, force_refresh=force, rejected_token_sha256=rejected_token_sha256,
        provider=claude_accounts.provider_id(account),
    )
    if result.token is None:
        raise HTTPException(
            status_code=503, detail=f"no credential installed for {claude_accounts.label(account)}",
            headers={"Cache-Control": "no-store"},
        )
    return {
        "access_token": result.token,
        "expires_at": result.expires_at,
        "state": result.state,
    }


# --- ChatGPT/codex token broker (TASK-636 Phase 2) -----------------------
@router.get("/v1/providers/openai_chatgpt/token")
async def chatgpt_access_token(request: Request):
    """Internal: hand a reader the current app-owned ChatGPT/codex access token.

    ``expires_at`` is the access-token JWT ``exp`` as Unix epoch **seconds**.
    Consumers must compare it directly with ``time.time()``; it is not epoch
    milliseconds. This matches :class:`CodexToken` and ``_bundle_expires_at``.

    The proxy adapter (claude-code-bridge) and the codex-bridge call this to
    resolve tokens without reading a bind-mounted file. The app is the SOLE
    refresher — readers never refresh. Same trust model as the Claude broker
    above: internal network only; ``X-Bridge-Token`` defense in depth.
    """
    from ...providers.codex_oauth import get_access_token  # noqa: PLC0415

    bridge_gate.check(request, bridge_gate.BROKER)

    result = await run_in_threadpool(get_access_token)
    if result.token is None:
        raise HTTPException(status_code=503, detail="no ChatGPT credential installed")
    return {
        "access_token": result.token,
        "account_id": result.account_id,
        "expires_at": result.expires_at,
        "state": result.state,
    }


@router.get("/v1/providers/openai_chatgpt/bundle")
async def chatgpt_auth_bundle(request: Request):
    """Internal: hand the codex-bridge the full OAuth bundle for materialization.

    The codex CLI binary reads ``~/.codex/auth.json`` directly (it cannot call
    a broker endpoint). The codex-bridge calls this at startup to materialize
    a container-local auth.json from the DB-backed bundle — no bind mount
    needed (TASK-636 Phase 2c).

    Same trust model as the token broker above. Returns the full bundle dict
    suitable for writing verbatim to auth.json.
    """
    from ...providers.codex_oauth import login  # noqa: PLC0415

    bridge_gate.check(request, bridge_gate.BROKER)

    # The CLI cannot refresh its copy (TASK-2974), so hand out at least an
    # hour of access token; the bridge re-materializes before every send.
    bundle = await run_in_threadpool(login.current, buffer_s=3600)
    if not bundle:
        raise HTTPException(status_code=503, detail="no ChatGPT credential installed")
    return bundle


# --- GitHub-specific --------------------------------------------------------
@router.put("/v1/providers/github/app-config", dependencies=_SERVICE)
async def github_configure_app(request: Request, response: Response):
    """Install app-side runtime configuration from the operator's vault.

    JSON fields: app_id (numeric string), client_id, private_key (RSA PEM).
    Full replacement, no upstream calls/readback; OAuth selection is untouched.
    Uses the GitHub credential bridge gate before parsing any submitted secrets.
    Parse inside the handler so validation errors never echo submitted secrets.
    """
    no_store = {"Cache-Control": "no-store"}
    response.headers.update(no_store)
    try:
        bridge_gate.check(request, bridge_gate.GIT_CREDENTIAL)
    except HTTPException as error:
        error.headers = {**(error.headers or {}), **no_store}
        raise
    try:
        body = GitHubAppConfigRequest.model_validate(await request.json())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid GitHub App configuration", headers=no_store) from None
    adapter = _adapter_or_404("github")
    if not isinstance(adapter, GitHubAdapter):
        raise HTTPException(status_code=404, detail="github not available", headers=no_store)
    try:
        await run_in_threadpool(
            adapter.configure_app,
            body.app_id.get_secret_value(),
            body.client_id.get_secret_value(),
            body.private_key.get_secret_value(),
        )
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid GitHub App configuration", headers=no_store) from None
    except Exception:  # noqa: BLE001 — storage/crypto errors must not disclose input
        raise HTTPException(status_code=503, detail="Could not persist GitHub App configuration", headers=no_store) from None
    return {"configured": True}


@router.get("/v1/providers/github/installations", dependencies=[Depends(refuse_non_admin)])
async def github_installations():
    service = get_service()
    adapter = get_adapter(service.config, "github")
    if not isinstance(adapter, GitHubAdapter):
        raise HTTPException(status_code=404, detail="github not available")
    return {"installations": await run_in_threadpool(adapter.list_installations)}


@router.post("/v1/providers/github/repos", dependencies=_SERVICE)
async def github_select_repos(body: SelectReposRequest):
    service = get_service()
    adapter = get_adapter(service.config, "github")
    if not isinstance(adapter, GitHubAdapter):
        raise HTTPException(status_code=404, detail="github not available")
    try:
        record = await run_in_threadpool(
            adapter.select_installation, body.installation_id, body.repos
        )
    except RuntimeError as e:  # "GitHub is not connected": written for the caller
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001 -- store failures can name the DB
        raise internal_error(
            e, "GitHub installation select failed", status_code=400,
            public="Installation select failed",
        ) from e
    return {"connection": record.public()}


@router.get("/v1/git/identity")
async def git_identity(request: Request, response: Response):
    """Return Git author attribution from a verified task-turn bearer capability.

    Uses the existing six-hour capability TTL, not active-turn liveness: a
    bearer remains usable until expiry even after its originating turn ends.
    No caller-supplied bot hint, provider credential, or live database is used.
    The response contains only public author fields and the attributed turn ID.
    """
    response.headers["Cache-Control"] = "no-store"
    try:
        context = open_task_turn_context(request.headers.get(TASK_TURN_CONTEXT_HEADER))
    except TaskTurnContextError:
        raise HTTPException(
            status_code=401,
            detail="Missing, invalid, or expired task-turn context",
            headers={"Cache-Control": "no-store"},
        ) from None

    # Actor IDs accepted by the capability codec are broader than bot slugs.
    # Restrict the author/email local part to a bounded, canonical ASCII slug;
    # never sanitize an unsafe identity into a different bot's attribution.
    slug = context.bot_id
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", slug):
        raise HTTPException(
            status_code=403,
            detail="Task-turn bot identity is not a safe Git author slug",
            headers={"Cache-Control": "no-store"},
        )
    return {
        "bot_id": slug,
        "author_name": slug,
        "author_email": f"{slug}@bots.bawt.local",
        "turn_id": context.turn_id,
    }


class CommitReceiptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_key: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9:._/-]+$")
    commit_sha: str = Field(min_length=40, max_length=64)
    commit_base64: str = Field(min_length=1, max_length=174_764)


@router.post("/v1/git/commits")
async def git_commit_receipt(body: CommitReceiptRequest, request: Request, response: Response):
    """Bind a commit to its signed authoring turn, never caller-supplied identity."""
    from ...utils.config import Config
    from ...utils.db import get_shared_engine
    from ...sessions.commit_authoring_turns import (
        CommitAttributionConflict, record_commit, validate_commit,
    )

    response.headers["Cache-Control"] = "no-store"
    # Reuse exactly the identity endpoint's capability and bot-slug checks.
    await git_identity(request, response)
    context = open_task_turn_context(request.headers.get(TASK_TURN_CONTEXT_HEADER))
    try:
        sha = validate_commit(body.commit_sha, body.commit_base64, context.bot_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error), headers={"Cache-Control": "no-store"}) from None
    try:
        await run_in_threadpool(lambda: record_commit(
            get_shared_engine(Config()), context, body.repo_key, sha,
        ))
    except CommitAttributionConflict as error:
        raise HTTPException(status_code=409, detail=str(error), headers={"Cache-Control": "no-store"}) from None
    except Exception as error:
        raise internal_error(error, "Commit attribution failed", public="Commit attribution unavailable") from error
    return {"commit_sha": sha, "repo_key": body.repo_key, "turn_id": context.turn_id, "bot_id": context.bot_id}


def _git_credential_failure(error: Exception) -> tuple[int, str]:
    """Name a failed mint by GitHub call and status; never bodies or headers."""
    try:
        request = error.request if isinstance(error, httpx.HTTPError) else None
    except RuntimeError:  # an httpx error raised without a request attached
        request = None
    call = f" ({request.method} {request.url.path})" if request is not None else ""
    if isinstance(error, httpx.TimeoutException):
        return 504, f"GitHub API timed out{call}"
    if isinstance(error, httpx.HTTPStatusError):
        return 502, f"GitHub API returned HTTP {error.response.status_code}{call}"
    if isinstance(error, httpx.TransportError):
        return 502, f"GitHub API unreachable: {type(error).__name__}{call}"
    return 502, f"git-credential mint failed: {type(error).__name__}"


@router.get("/v1/providers/github/git-credential")
async def github_git_credential(
    request: Request, repository: str | None = None, host: str = "github.com",
    access: str | None = None,
):
    """Internal: return App or encrypted tenant PAT git credentials.

    The tenant bridge configures ``credential.helper`` to curl this endpoint.
    The caller must pass the ``X-Bridge-Token`` git-credential gate
    (``bridge_gate``); Compose may publish the app port on the network.
    With ``repository=OWNER/REPO``, resolve the App installation for that repo
    and restrict the token to it, without changing global installation state.
    Omission retains the legacy selected-installation behavior in App mode.
    Only deployments with no App configuration use the connected PAT.
    ``access=public-read`` (without ``repository``) returns an App token limited
    to ``metadata: read`` for reading public repositories the App is not on.
    """
    no_store = {"Cache-Control": "no-store"}
    try:
        bridge_gate.check(request, bridge_gate.GIT_CREDENTIAL)
    except HTTPException as error:
        error.headers = {**(error.headers or {}), **no_store}
        raise
    if host != "github.com":
        raise HTTPException(status_code=400, detail="GitHub credentials require host=github.com", headers=no_store)
    if access is not None and (access != "public-read" or repository is not None):
        raise HTTPException(status_code=400, detail="access must be public-read, without repository", headers=no_store)
    if repository is not None:
        try:
            parse_repository(repository)
        except ValueError:
            raise HTTPException(status_code=400, detail="repository must be OWNER/REPO", headers=no_store) from None

    service = get_service()
    adapter = get_adapter(service.config, "github")
    if not isinstance(adapter, GitHubAdapter):
        raise HTTPException(status_code=404, detail="github not available", headers=no_store)
    try:
        if access == "public-read":
            token = await run_in_threadpool(adapter.public_read_token)
        elif repository is None:
            token = await run_in_threadpool(adapter.git_credential_token)
        else:
            token = await run_in_threadpool(adapter.git_credential_token, repository=repository)
    except GitHubNotConnectedError:
        raise HTTPException(
            status_code=503, detail="GitHub not connected — connect GitHub in setup or provider settings",
            headers=no_store,
        ) from None
    except GitHubConfigError:
        raise HTTPException(status_code=503, detail="GitHub App configuration unavailable", headers=no_store) from None
    except Exception as error:  # noqa: BLE001 — never log upstream bodies or credentials
        status_code, detail = _git_credential_failure(error)
        logger.warning("git-credential mint failed: %s", detail)
        raise HTTPException(status_code=status_code, detail=detail, headers=no_store) from None

    # git credential helper protocol: key=value lines on stdout.
    body = f"username=x-access-token\npassword={token}\n"
    return Response(content=body, media_type="text/plain", headers=no_store)


@router.get("/v1/providers/chatgpt-app/token")
async def chatgpt_app_access_token(
    request: Request, response: Response,
    rejected_token_sha256: str | None = Query(default=None, pattern=r"^[0-9a-f]{64}$"),
):
    from ...providers.chatgpt_app_auth import SignInError

    bridge_gate.check(request, bridge_gate.BROKER)
    response.headers["Cache-Control"] = "no-store"
    try:
        result = await run_in_threadpool(
            _browser_adapter("chatgpt-app").access_token,
            rejected_token_sha256=rejected_token_sha256,
        )
    except SignInError:
        raise HTTPException(status_code=503, detail="ChatGPT app connection unavailable; check Providers") from None
    if not result.get("access_token"):
        raise HTTPException(status_code=503, detail="Reconnect ChatGPT app in Providers")
    return result


# --- Generic API-key broker (TASK-825) ---------------------------------------
# Registered LAST so the specific claude / openai_chatgpt routes
# above always match first (FastAPI resolves in registration order).
@router.get("/v1/providers/{provider_id}/token")
async def api_key_token(provider_id: str, request: Request):
    """Internal: hand a reader the stored API key for any api-key provider.

    Serves xai / openai-api / anthropic-api / openrouter (and any future ApiKeyAdapter)
    from the DB-backed CredentialStore — bridges and internal consumers call
    this instead of reading env vars. Static keys, so ``expires_at`` is null.
    Same trust model as the brokers above: internal network plus the
    ``X-Bridge-Token`` broker gate.
    """
    from ...providers.api_key import ApiKeyAdapter  # noqa: PLC0415

    bridge_gate.check(request, bridge_gate.BROKER)

    adapter = await run_in_threadpool(_adapter_or_404, provider_id)
    if not isinstance(adapter, ApiKeyAdapter) or not adapter.generic_broker:
        raise HTTPException(status_code=404, detail=f"{provider_id} has no api-key broker")
    if adapter.keeps_disconnected_record:
        # TASK-1476: 503 is the one answer that lets a bridge use its legacy
        # env key, so it means "no record" only. A record that can't be used
        # (disconnected, undecryptable) is 409 and a store outage is 500.
        from ...providers.connection_secrets import ConnectionUnavailable, FieldSpec, read_connection  # noqa: PLC0415

        try:
            found = await run_in_threadpool(
                read_connection, adapter.config, "provider", adapter.id,
                FieldSpec(secret=("api_key",)), store=adapter.store,
            )
        except ConnectionUnavailable as exc:
            status = 500 if exc.code == "store_unavailable" else 409
            raise HTTPException(status_code=status, detail=f"{provider_id} credential {exc.code}") from None
        if found is None:
            raise HTTPException(status_code=503, detail=f"no {provider_id} credential installed")
        return {"access_token": found.secret["api_key"], "expires_at": None, "state": "ok"}
    key = await run_in_threadpool(adapter.api_key)
    if not key:
        raise HTTPException(status_code=503, detail=f"no {provider_id} credential installed")
    return {"access_token": key, "expires_at": None, "state": "ok"}
