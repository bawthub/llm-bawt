"""Connection configuration for external integrations; secrets stay server-side."""
import httpx
from agent_bridge.shared_tls import shared_tls
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from llm_bawt.integrations import calendar_link, email_account, home_audio
from llm_bawt.integrations.connections import IntegrationConnections, IntegrationError, OAUTH, REGISTRY
from llm_bawt.integrations.credential_integrations import CREDENTIAL_INTEGRATIONS, CredentialIntegrations
from llm_bawt.integrations.ha_credentials import INTEGRATION_ID as HOME_ASSISTANT
from llm_bawt.providers.base import without_account
from llm_bawt.search.settings import sources_changed
from ..dependencies import get_service
from .service_auth import LimitedTo, refuse_non_admin, require_service_token

router = APIRouter(prefix="/v1/integrations")
# BawtHub-server only (TASK-2370): the bridges and the LAN never hold this bearer.
_SERVICE = [Depends(require_service_token)]
COOKIE = "__Secure-bawthub-integration"
COOKIE_PATH = "/api/chat/proxy/v1/integrations"


def manager(integration_id: str) -> IntegrationConnections:
    # These handlers implement Google contracts, not the Nextcloud adapter.
    if integration_id not in OAUTH:
        raise HTTPException(404, "Unknown integration")
    return IntegrationConnections(get_service().config)


class ClientConfig(BaseModel):
    client_id: str = Field(min_length=1, max_length=512)
    client_secret: str | None = Field(default=None, max_length=2048)
    redirect_uri: str = Field(min_length=1, max_length=2048)


class WorkspaceConfig(BaseModel):
    service_account_json: str | None = Field(default=None, min_length=1, max_length=32768, repr=False)
    subject: str = Field(min_length=3, max_length=254)
    # Reuse another integration's stored key instead of pasting one (TASK-905).
    copy_from: str | None = Field(default=None, max_length=64)


@router.put("/{integration_id}/workspace", dependencies=_SERVICE)
async def configure_workspace(integration_id: str, body: WorkspaceConfig):
    if (body.service_account_json is None) == (body.copy_from is None):
        raise HTTPException(422, "Provide a service-account key or a source integration, not both")
    result = await call(manager(integration_id).configure_workspace, integration_id,
                        body.service_account_json, body.subject, body.copy_from)
    return result


@router.post("/{integration_id}/workspace/verify", dependencies=_SERVICE)
async def verify_workspace(integration_id: str):
    result = await call(manager(integration_id).verify_workspace, integration_id)
    return result


class StartConfig(BaseModel):
    return_to: str = "/tools/settings/integrations"


async def call(fn, *args):
    try:
        return await run_in_threadpool(fn, *args)
    except IntegrationError as exc:
        raise HTTPException(400, str(exc)) from exc


def for_non_admin(descriptor: dict) -> dict:
    """An integration for a non-admin: whether it's connected, not whose account or address it uses."""
    shown = {**descriptor, "connection": without_account(descriptor["connection"])}
    if "workspace" in shown:
        shown["workspace"] = {"configured": shown["workspace"]["configured"]}
    if "client" in shown:
        shown["client"] = {**shown["client"], "client_id": "", "redirect_uri": ""}
    if "fields" in shown:
        shown["fields"] = [{**field, "value": ""} if "value" in field else field for field in shown["fields"]]
    return shown


@router.get("")
async def list_integrations(limited: LimitedTo = None):
    from .nextcloud_setup import manager as nextcloud_manager
    service = IntegrationConnections(get_service().config)
    descriptors = [await run_in_threadpool(service.descriptor, key) for key in REGISTRY if key != "nextcloud-talk"]
    descriptors.append(await run_in_threadpool(nextcloud_manager().descriptor))
    credentials = CredentialIntegrations(get_service().config)
    descriptors.extend([await run_in_threadpool(credentials.descriptor, key) for key in CREDENTIAL_INTEGRATIONS])
    return {"integrations": descriptors if limited is None else [for_non_admin(item) for item in descriptors]}


MAX_CREDENTIAL_VALUES = 16


def credential_manager(integration_id: str) -> CredentialIntegrations:
    if integration_id not in CREDENTIAL_INTEGRATIONS:
        raise HTTPException(404, "Unknown integration")
    return CredentialIntegrations(get_service().config)


async def credential_values(request: Request) -> dict[str, str]:
    """Parse ``{"values": {name: str}}`` without a pydantic model.

    FastAPI's 422 body echoes the offending input, which here is a secret, so
    every malformed body gets the same bounded ``invalid_field`` instead. Field
    names, lengths and URLs are checked against the integration's definition.
    """
    try:
        body = await request.json()
    except ValueError:
        body = None
    values = body.get("values") if isinstance(body, dict) and body.keys() == {"values"} else None
    if (not isinstance(values, dict) or len(values) > MAX_CREDENTIAL_VALUES
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in values.items())):
        raise HTTPException(400, "invalid_field")
    return values


@router.put("/{integration_id}/credentials", dependencies=_SERVICE)
async def configure_credentials(integration_id: str, request: Request, check: bool = False):
    """Save the values. ``check`` signs in with them first, and saves nothing if that fails (TASK-4795).

    A calendar link is always opened first (TASK-4980).
    """
    service = credential_manager(integration_id)
    values = await credential_values(request)
    try_first = None
    if integration_id == calendar_link.INTEGRATION_ID:
        try_first = calendar_link.check_record
    elif check and integration_id == email_account.INTEGRATION_ID:
        try_first = email_account.check_record
    elif check:
        raise HTTPException(400, "check_unsupported")
    if integration_id == HOME_ASSISTANT:
        await run_in_threadpool(home_audio.remember_home, get_service().config)
    try:
        result = await call(service.configure, integration_id, values, try_first)
    except (email_account.EmailError, calendar_link.CalendarError) as exc:
        source = calendar_link if isinstance(exc, calendar_link.CalendarError) else email_account
        return JSONResponse({"code": exc.code, "error": source.describe_error(exc.code)},
                            status_code=400, headers={"Cache-Control": "no-store"})
    await run_in_threadpool(sources_changed, get_service().config, integration_id)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


class SpeakerChoice(BaseModel):
    targets: list[str] = Field(max_length=500)
    home: str  # as listed, so a choice made on an outdated page is refused


@router.get("/home-assistant/speakers", dependencies=[Depends(refuse_non_admin)])
async def announcement_speakers():
    """Speakers bots could announce on, and which ones the owner allows (TASK-3818)."""
    async with httpx.AsyncClient(verify=shared_tls()) as http:
        return await home_audio.list_speakers(get_service().config, http)


@router.put("/home-assistant/speakers", dependencies=_SERVICE)
async def save_announcement_speakers(body: SpeakerChoice):
    try:
        async with httpx.AsyncClient(verify=shared_tls()) as http:
            return await home_audio.save_speakers(get_service().config, http, body.targets, body.home)
    except home_audio.SpeakerError as exc:
        raise HTTPException(400, exc.code) from exc


@router.post("/email/test", dependencies=_SERVICE)
async def test_email():
    """Sign in to the saved mailbox's IMAP and SMTP servers (TASK-3038)."""
    try:
        account = await run_in_threadpool(email_account.require_account, get_service().config)
        return await run_in_threadpool(email_account.check, account)
    except email_account.EmailError as exc:
        return {"ok": False, "message": email_account.describe_error(exc.code)}


@router.post("/calendar/test", dependencies=_SERVICE)
async def test_calendar():
    """Read today's events through the saved link (TASK-4980)."""
    try:
        return await run_in_threadpool(calendar_link.check, get_service().config)
    except calendar_link.CalendarError as exc:
        return {"ok": False, "message": calendar_link.describe_error(exc.code, saved=True)}


@router.put("/{integration_id}/client", dependencies=_SERVICE)
async def configure_client(integration_id: str, body: ClientConfig):
    return await call(manager(integration_id).configure, integration_id,
                      body.client_id.strip(), body.client_secret, body.redirect_uri.strip())


@router.post("/{integration_id}/connect", dependencies=_SERVICE)
async def connect(integration_id: str, body: StartConfig, request: Request):
    result = await call(manager(integration_id).start, integration_id, body.return_to,
                        request.headers.get("origin", ""))
    browser = result.pop("browser")
    response = JSONResponse(result, headers={"Cache-Control": "no-store"})
    response.set_cookie(COOKIE, browser, max_age=600, secure=True, httponly=True,
                        samesite="lax", path=COOKIE_PATH)
    return response


@router.get("/{integration_id}/callback")
async def callback(integration_id: str, request: Request, state: str = "", code: str = "", error: str = ""):
    service = manager(integration_id)
    try:
        return_to = await run_in_threadpool(service.finish, integration_id, state,
                                           request.cookies.get(COOKIE, ""), code, error)
        location = f"{return_to}?integration_result=connected"
    except IntegrationError as exc:
        location = f"/tools/settings/integrations?integration_error={exc}"
    response = RedirectResponse(location, status_code=303,
                                headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})
    response.delete_cookie(COOKIE, path=COOKIE_PATH, secure=True, httponly=True, samesite="lax")
    return response


@router.delete("/{integration_id}", dependencies=_SERVICE)
async def disconnect(integration_id: str):
    if integration_id == HOME_ASSISTANT:
        await run_in_threadpool(home_audio.remember_home, get_service().config)
    if integration_id in CREDENTIAL_INTEGRATIONS:
        removed = await call(credential_manager(integration_id).disconnect, integration_id)
        await run_in_threadpool(sources_changed, get_service().config, integration_id)
        return {"disconnected": removed}
    return {"disconnected": await call(manager(integration_id).disconnect, integration_id)}


# ── Keep notes management (TASK-908) ─────────────────────────────────────────
# Full Keep v1 surface under /keep/*.

class KeepItem(BaseModel):
    text: str = Field(max_length=1000)
    checked: bool = False
    children: list["KeepItem"] = Field(default_factory=list, max_length=1000)


class KeepNoteBody(BaseModel):
    title: str = Field(default="", max_length=1000)
    text: str | None = Field(default=None, max_length=20000)
    items: list[KeepItem] | None = Field(default=None, max_length=1000)
    collaborators: list[str] = Field(default_factory=list, max_length=50)


class KeepShareBody(BaseModel):
    emails: list[str] = Field(min_length=1, max_length=50)


class KeepUnshareBody(BaseModel):
    names: list[str] = Field(min_length=1, max_length=50)


def keep(integration_id: str):
    from llm_bawt.integrations.keep_notes import KeepNotes
    if integration_id != "google-keep":
        raise HTTPException(404, "Unknown integration")
    return KeepNotes(manager(integration_id), integration_id)


def _items(body: KeepNoteBody):
    return [item.model_dump() for item in body.items] if body.items is not None else None


@router.get("/{integration_id}/keep/notes")
async def keep_list(integration_id: str, trashed: bool = False):
    return await call(lambda: keep(integration_id).list(trashed=trashed))


@router.post("/{integration_id}/keep/notes", dependencies=_SERVICE)
async def keep_create(integration_id: str, body: KeepNoteBody):
    return await call(keep(integration_id).create, body.title, body.text, _items(body), body.collaborators)


@router.get("/{integration_id}/keep/notes/{note_id}")
async def keep_get(integration_id: str, note_id: str):
    return await call(keep(integration_id).get, note_id)


@router.delete("/{integration_id}/keep/notes/{note_id}", dependencies=_SERVICE)
async def keep_delete(integration_id: str, note_id: str):
    return await call(keep(integration_id).delete, note_id)


@router.post("/{integration_id}/keep/notes/{note_id}/replace", dependencies=_SERVICE)
async def keep_replace(integration_id: str, note_id: str, body: KeepNoteBody):
    return await call(keep(integration_id).replace, note_id, body.title, body.text, _items(body))


@router.post("/{integration_id}/keep/notes/{note_id}/permissions", dependencies=_SERVICE)
async def keep_share(integration_id: str, note_id: str, body: KeepShareBody):
    return await call(keep(integration_id).share, note_id, body.emails)


@router.post("/{integration_id}/keep/notes/{note_id}/permissions/remove", dependencies=_SERVICE)
async def keep_unshare(integration_id: str, note_id: str, body: KeepUnshareBody):
    return await call(keep(integration_id).unshare, note_id, body.names)


@router.get("/{integration_id}/keep/notes/{note_id}/attachments/{attachment_id}")
async def keep_attachment(integration_id: str, note_id: str, attachment_id: str, mime_type: str):
    from fastapi.responses import Response
    content, mime = await call(keep(integration_id).attachment, note_id, attachment_id, mime_type)
    ext = mime.split("/", 1)[1].split("+", 1)[0][:10]
    return Response(content, media_type=mime, headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        "Content-Disposition": f'{"inline" if mime in INLINE_MIME else "attachment"}; filename="keep-{attachment_id[:40]}.{ext}"'})


INLINE_MIME = {"image/png", "image/jpeg", "image/gif", "image/webp"}
