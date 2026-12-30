"""Secrets between the user and a bot, without the value reaching the bot.

``secret_show`` (TASK-3871) is the reverse of the form below: the chat renders
its call as a card, and the value goes from the encrypted store to the signed-in
user's browser only when they tap Show or Copy. ``bawt-secret --show`` puts up the
same card from a command, through ``show_receipt`` (TASK-3928).

Ask the user for a secret through an in-chat form (TASK-2942).

``secret_request`` returns at once. The chat renders its call as a password
form; the user's value goes from that form through BawtHub's server straight
into the encrypted secret store as ``bot/<name>``. It never passes through
this tool, the chat, message history or the bot's context: the bot learns
only the name and reads the value in a script with ``bawt-secret <name>``.

With ``provider`` (TASK-4695) the form is for a provider's API key instead: an
admin's Save there connects it, as in Settings > Models, and nothing is stored
for the bot. With ``email`` (TASK-4795) it is for a mailbox's password: the bot
gives the address and servers, and Save signs in with them before connecting it.
"""
from __future__ import annotations

import asyncio
from typing import Literal

from mcp.types import ToolAnnotations
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from ..bawthub_auth.secret_store import BOT_PREFIX, BawtHubAuthSecretStore, valid_bot_secret_name
from ..bot_access import BotAccessError
from ..providers.base import STATUS_CONNECTED
from ..utils.config import Config
from ..utils.db import get_shared_engine
from .bot_access_identity import trusted_caller
from .registry import mcp
from .tool_access import Access

# The expiry choices the form offers; the bot's pick is preselected.
ExpiryChoice = Literal["1h", "1d", "7d", "30d", "never"]


class EmailForm(BaseModel):
    """The mailbox the form connects; shown to the person, who adds only the password."""
    address: str
    imap_url: str
    smtp_url: str
    username: str = ""
    # The mailbox bots use now, and when its password was connected (unset for a Google sign-in).
    replaces: str | None = None
    replaces_since: str | None = None


class SecretRequestResult(BaseModel):
    status: Literal["requested", "invalid_name", "invalid_provider", "invalid_email", "unauthorized", "unavailable"]
    name: str
    already_stored: bool = False
    expires_at: str | None = None
    read_with: str | None = None
    next_step: str | None = None
    # A provider's API key: where the form saves it.
    provider_id: str | None = None
    provider: str | None = None
    key_name: str | None = None
    # The key the form replaces, so it can say which and notice when that one is gone.
    replaces_last4: str | None = None
    replaces_since: str | None = None
    email: EmailForm | None = None


def _email_form(address: str, imap_url: str, smtp_url: str, username: str) -> EmailForm:
    """What the form connects and what it replaces, or ``EmailError``."""
    from ..integrations import email_account
    from ..integrations.connections import IntegrationStore
    from ..integrations.credential_integrations import CredentialIntegrations

    form = EmailForm(**email_account.requested_settings(address, imap_url, smtp_url, username))
    store = IntegrationStore(Config())
    if not store.available:
        raise email_account.EmailError("unavailable", "the settings database can't be reached")
    saved = CredentialIntegrations(None, store=store).descriptor(email_account.INTEGRATION_ID)
    if saved["managed_elsewhere"]:
        raise email_account.EmailError("managed_elsewhere", "the saved mailbox was set up another way")
    if saved["configured"]:
        form.replaces = saved["connection"]["meta"].get("address")
        form.replaces_since = saved["connection"]["connected_at"]
    else:
        google = store.load(email_account.GMAIL_INTEGRATION_ID)
        if google is not None and google.status == STATUS_CONNECTED:
            form.replaces = google.account
    return form


def _provider_form(provider: str, key_name: str) -> dict[str, str | None]:
    """Which provider and key the form is for, or ``KeyChangeError``."""
    from ..providers import key_changes

    config = Config()
    engine = get_shared_engine(config)
    if engine is None:
        raise key_changes.KeyChangeError("The key store is unavailable")
    adapter = key_changes.find_provider(config, provider)
    try:
        planned = key_changes.plan(config, engine, action="add", provider=adapter.id, key_name=key_name, secret=None)
    except key_changes.KeyChangeError as taken:
        try:  # a name in use: the form replaces that key, and says so
            planned = key_changes.plan(
                config, engine, action="replace", provider=adapter.id, key_name=key_name, secret=None)
        except key_changes.KeyChangeError:
            raise taken from None
    now = planned.get("now") or {}
    return {**{name: planned[name] for name in ("provider_id", "provider", "key_name")},
            "replaces_last4": now.get("last4"), "replaces_since": now.get("connected_at")}


def _stored(name: str) -> tuple[bool, str | None] | None:
    try:
        engine = get_shared_engine(Config())
        if engine is None:
            return None
        info = BawtHubAuthSecretStore(engine).info(BOT_PREFIX + name)
    except (SQLAlchemyError, ValueError):
        return None
    if info is None:
        return False, None
    return True, info.expires_at.isoformat() if info.expires_at else None


@mcp.tool(
    access=Access.NOT_HISTORY,  # TASK-2942: returns a name and dates, never a value; signed turn
    description=(
        "Ask the user for a password/API key via a form in their chat; the value goes to the "
        "encrypted store, never to you or the chat. End your turn and wait for their saved "
        "message, then read it in a command: X=$(bawt-secret NAME). Never print it or ask "
        "for it in chat. provider + key_name: saving connects a model or search key "
        "instead. email: connects that mailbox."
    ),
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
)
async def secret_request(name: str, purpose: str, expires: ExpiryChoice = "never", provider: str = "",
                         key_name: str = "", email: str = "", imap_url: str = "", smtp_url: str = "",
                         username: str = "") -> SecretRequestResult:
    """Ask the user for a password/API key via a form in chat.

    The value goes to the encrypted store, never to you or the chat. End your
    turn; their next message says it was saved. Then read it in a command:
    ``X=$(bawt-secret NAME)``. Never print it or ask for it in chat.
    name: lowercase letters, digits, _ . - (e.g. github-token). Reusing a name
    lets the user replace it. purpose: one line shown on the form.
    provider: e.g. anthropic. key_name: the key's name there, e.g. Account 1;
    a name in use replaces that key, and the form says so.
    email: the address to connect. imap_url (imaps://host:993) and smtp_url
    (smtps://host:465 or smtp://host:587): only for a provider BawtHub doesn't
    know. username: only when it isn't the address.
    """
    try:
        caller = trusted_caller()
    except BotAccessError:
        caller = None
    if caller is None or caller.kind != "turn":
        return SecretRequestResult(status="unauthorized", name=name)
    if not valid_bot_secret_name(name):
        return SecretRequestResult(
            status="invalid_name", name=name,
            next_step="Use 1-63 lowercase letters, digits, '_', '.' or '-', starting with a letter or digit.")
    if email:
        from ..integrations.email_account import EmailError

        try:
            mailbox = await asyncio.to_thread(_email_form, email, imap_url, smtp_url, username)
        except EmailError as error:
            return SecretRequestResult(status="invalid_email", name=name, next_step=str(error))
        return SecretRequestResult(
            status="requested", name=name, email=mailbox,
            next_step="The form is in chat. Only an admin can enter the password. End your turn and wait; "
                      "once it's connected, check it with email_search(limit=1).")
    if provider:
        from ..providers.key_changes import KeyChangeError

        try:
            form = await asyncio.to_thread(_provider_form, provider, key_name)
        except KeyChangeError as error:
            return SecretRequestResult(status="invalid_provider", name=name, next_step=str(error))
        return SecretRequestResult(
            status="requested", name=name, **form,
            next_step="The request is in chat. Only an admin can enter the key. End your turn and wait for confirmation.")
    stored = await asyncio.to_thread(_stored, name)
    if stored is None:
        return SecretRequestResult(status="unavailable", name=name)
    already, expires_at = stored
    return SecretRequestResult(
        status="requested", name=name, already_stored=already, expires_at=expires_at,
        read_with=f"bawt-secret {name}",
        next_step="The form is in the user's chat. End your turn and wait for their message that it was saved.",
    )


class SecretShowResult(BaseModel):
    status: Literal["shown", "not_stored", "invalid_name", "unauthorized", "unavailable"]
    name: str
    expires_at: str | None = None
    next_step: str | None = None


async def show_receipt(name: str) -> SecretShowResult:
    """What the card needs for ``name``. The caller has already proved its turn."""
    if not valid_bot_secret_name(name):
        return SecretShowResult(status="invalid_name", name=name)
    stored = await asyncio.to_thread(_stored, name)
    if stored is None:
        return SecretShowResult(status="unavailable", name=name)
    exists, expires_at = stored
    if not exists:
        return SecretShowResult(
            status="not_stored", name=name,
            next_step="Nothing is stored under this name. Store it with bawt-secret --share, then call again.")
    return SecretShowResult(
        status="shown", name=name, expires_at=expires_at,
        next_step="The card is in the user's chat. Don't repeat the value or read it yourself.")


@mcp.tool(
    access=Access.NOT_HISTORY,  # TASK-3871: the same; the value goes only to the user's browser
    description=(
        "Show the user a stored password/API key on a card in chat; the value goes to their "
        "browser, never to you. Kept elsewhere? Run: command | bawt-secret --show LABEL "
        "[USERNAME]. username: shown as plain text."
    ),
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
)
async def secret_show(name: str, label: str, username: str = "") -> SecretShowResult:
    """Show the user a stored password/API key on a card in chat.

    The value goes from the encrypted store to their browser when they tap Show
    or Copy, never to you or the chat. For a value kept elsewhere, run
    ``some-command | bawt-secret --show LABEL [USERNAME]`` instead: same card.
    name: the stored name. label: what it is, shown on the card. username:
    optional login name, shown as plain text; never put a secret here.
    """
    try:
        caller = trusted_caller()
    except BotAccessError:
        caller = None
    if caller is None or caller.kind != "turn":
        return SecretShowResult(status="unauthorized", name=name)
    return await show_receipt(name)
