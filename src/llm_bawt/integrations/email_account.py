"""One mailbox bots can search, read, draft in and send from (TASK-3038).

Credentials come only from the encrypted ``integration_connection:email``
record (the Integrations credentials form / setup step), resolved per call so
a saved or rotated password applies without a restart. IMAP and SMTP cover
Gmail (app password), Outlook, Fastmail and other providers with one path.

Everything read from the mailbox is untrusted content: the MCP layer marks
``email_search``/``email_read`` as external sources. Sending goes through the
approval policy (seeded ``require_approval`` on ``email_send``).
"""
from __future__ import annotations

import email
import email.policy
import base64
import imaplib
import re
import smtplib
import ssl
from dataclasses import dataclass
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import formatdate, getaddresses, make_msgid, parseaddr
from html import unescape
from urllib.parse import urlsplit

from llm_bawt.integrations.credential_integrations import valid_url
from llm_bawt.providers.connection_secrets import ConnectionUnavailable, integration_spec, read_connection

INTEGRATION_ID = "email"
TIMEOUT_S = 30
MAX_RESULTS = 50
MAX_BODY_CHARS = 20_000
MAX_RECIPIENTS = 20
_ADDRESS = re.compile(r"[^\s@<>,;]+@[^\s@<>,;]+\.[^\s@<>,;]+")


class EmailError(Exception):
    """A bounded public code; never an upstream response or the password."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code


@dataclass(frozen=True)
class EmailAccount:
    address: str
    display_name: str
    imap_host: str
    imap_port: int
    smtp_host: str
    smtp_port: int
    smtp_tls: bool  # implicit TLS (smtps); False means STARTTLS
    username: str
    password: str
    oauth_token: str = ""  # Google sign-in: XOAUTH2 instead of a password

    def login_imap(self, client) -> None:
        if self.oauth_token:
            client.authenticate("XOAUTH2", lambda _: _xoauth2(self.username, self.oauth_token))
        else:
            client.login(self.username, self.password)

    def login_smtp(self, server) -> None:
        if self.oauth_token:
            server.ehlo()
            code, _ = server.docmd("AUTH", "XOAUTH2 " + base64.b64encode(
                _xoauth2(self.username, self.oauth_token)).decode())
            if code != 235:
                raise smtplib.SMTPAuthenticationError(code, b"xoauth2 refused")
        else:
            server.login(self.username, self.password)

    def __repr__(self) -> str:  # never show the password
        return f"EmailAccount(address={self.address!r}, password=<set>)"


def _xoauth2(user: str, token: str) -> bytes:
    return f"user={user}\x01auth=Bearer {token}\x01\x01".encode()


def _server(url: str, default_port: int) -> tuple[str, int]:
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:  # a malformed address, or a port that isn't a number
        raise EmailError("invalid_server") from None
    if not host:
        raise EmailError("invalid_server")
    return host, port or default_port


# Well-known providers: their servers are filled in from the address, so
# connecting one takes only the address and an app password.
PROVIDER_SERVERS: dict[str, tuple[str, str]] = {
    "gmail.com": ("imaps://imap.gmail.com:993", "smtps://smtp.gmail.com:465"),
    "googlemail.com": ("imaps://imap.gmail.com:993", "smtps://smtp.gmail.com:465"),
    "outlook.com": ("imaps://outlook.office365.com:993", "smtp://smtp-mail.outlook.com:587"),
    "hotmail.com": ("imaps://outlook.office365.com:993", "smtp://smtp-mail.outlook.com:587"),
    "live.com": ("imaps://outlook.office365.com:993", "smtp://smtp-mail.outlook.com:587"),
    "icloud.com": ("imaps://imap.mail.me.com:993", "smtp://smtp.mail.me.com:587"),
    "me.com": ("imaps://imap.mail.me.com:993", "smtp://smtp.mail.me.com:587"),
    "yahoo.com": ("imaps://imap.mail.yahoo.com:993", "smtps://smtp.mail.yahoo.com:465"),
    "fastmail.com": ("imaps://imap.fastmail.com:993", "smtps://smtp.fastmail.com:465"),
}


def server_urls(address: str, imap_url: str = "", smtp_url: str = "") -> tuple[str, str]:
    """The saved servers, or the provider's for a well-known address."""
    preset = PROVIDER_SERVERS.get(address.rsplit("@", 1)[-1].strip().lower(), ("", ""))
    imap, smtp = imap_url.strip() or preset[0], smtp_url.strip() or preset[1]
    if not imap or not smtp:
        raise EmailError("needs_server", "enter the IMAP and SMTP servers for this address")
    return imap, smtp


def load_account(config) -> EmailAccount | None:
    """The connected mailbox, ``None`` when none is set up."""
    try:
        found = read_connection(config, "integration", INTEGRATION_ID, integration_spec(INTEGRATION_ID))
    except ConnectionUnavailable as error:
        if error.code == "not_connected" and (google := _google_account(config)) is not None:
            return google
        raise EmailError("not_connected" if error.code == "not_connected" else "unavailable") from None
    if found is None:
        return _google_account(config)
    return account_from(found.meta, found.secret["password"])


def account_from(meta: dict[str, str], password: str) -> EmailAccount:
    """The mailbox these settings describe, saved or not yet."""
    address = meta["address"].strip()
    imap_url, smtp_url = server_urls(address, meta.get("imap_url") or "", meta.get("smtp_url") or "")
    imap_host, imap_port = _server(imap_url, 993)
    smtp_tls = urlsplit(smtp_url).scheme == "smtps"
    smtp_host, smtp_port = _server(smtp_url, 465 if smtp_tls else 587)
    return EmailAccount(
        address=address, display_name=(meta.get("display_name") or "").strip(),
        imap_host=imap_host, imap_port=imap_port, smtp_host=smtp_host, smtp_port=smtp_port,
        smtp_tls=smtp_tls, username=(meta.get("username") or "").strip() or address,
        password=password,
    )


def requested_settings(address: str, imap_url: str = "", smtp_url: str = "", username: str = "") -> dict[str, str]:
    """The settings a bot asks the person to type a password for (TASK-4795), or :class:`EmailError`.

    A well-known address always gets its provider's own servers, so a bot can't
    have that password sent anywhere else.
    """
    address = address.strip()
    if not _ADDRESS.fullmatch(address) or len(address) > 254:
        raise EmailError("invalid_address", "give the full email address")
    if address.rsplit("@", 1)[-1].lower() in PROVIDER_SERVERS:
        imap_url = smtp_url = ""
    imap, smtp = server_urls(address, imap_url, smtp_url)
    for url, schemes, port in ((imap, ("imaps",), 993), (smtp, ("smtps", "smtp"), 465)):
        if not valid_url(url, schemes):
            raise EmailError("invalid_server", f"{url!r} must look like {schemes[0]}://mail.example.com:{port}")
        _server(url, port)
    if any(ord(ch) < 32 for ch in username) or len(username) > 254:
        raise EmailError("invalid_username", "use one line")
    return {"address": address, "imap_url": imap, "smtp_url": smtp, "username": username.strip()}


GMAIL_INTEGRATION_ID = "gmail"


def _google_account(config) -> EmailAccount | None:
    """The mailbox connected with Google sign-in, when no password mailbox is saved."""
    from llm_bawt.integrations.connections import IntegrationConnections, IntegrationError
    connections = IntegrationConnections(config)
    record = connections.store.load(GMAIL_INTEGRATION_ID)
    if not record or record.status != "connected" or "@" not in (record.account or ""):
        return None
    try:
        token = connections.access_token(GMAIL_INTEGRATION_ID)
    except IntegrationError:
        raise EmailError("unavailable", "Google sign-in for email needs reconnecting") from None
    address = record.account.strip()
    return EmailAccount(
        address=address, display_name="", imap_host="imap.gmail.com", imap_port=993,
        smtp_host="smtp.gmail.com", smtp_port=465, smtp_tls=True, username=address,
        password="", oauth_token=token,
    )


def require_account(config) -> EmailAccount:
    account = load_account(config)
    if account is None:
        raise EmailError("not_connected", "connect an email account in Integrations or setup first")
    return account


# ── IMAP ────────────────────────────────────────────────────────────────

def _imap(account: EmailAccount) -> imaplib.IMAP4_SSL:
    try:
        client = imaplib.IMAP4_SSL(account.imap_host, account.imap_port,
                                   ssl_context=ssl.create_default_context(), timeout=TIMEOUT_S)
        account.login_imap(client)
        return client
    except (imaplib.IMAP4.error, UnicodeError):  # a password imaplib can't encode is refused the same way
        raise EmailError("imap_login_failed") from None
    except (OSError, ssl.SSLError):
        raise EmailError("imap_unreachable") from None


def _quote(value: str) -> str:
    # A quoted IMAP string can't carry line breaks or NUL; refusing them keeps
    # caller text from ending the command and starting another.
    if any(ord(ch) < 32 or ch == "\x7f" for ch in value):
        raise EmailError("invalid_text", "search text and folder names must be one line")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _criteria(*, from_: str = "", to: str = "", subject: str = "", text: str = "",
              since: str = "", unread_only: bool = False) -> list[str]:
    parts: list[str] = []
    for key, value in (("FROM", from_), ("TO", to), ("SUBJECT", subject), ("TEXT", text)):
        if value.strip():
            parts += [key, _quote(value.strip())]
    if since.strip():
        if not re.fullmatch(r"\d{1,2}-[A-Za-z]{3}-\d{4}", since.strip()):
            raise EmailError("invalid_since", "use DD-Mon-YYYY, e.g. 01-Dec-2026")
        parts += ["SINCE", since.strip()]
    if unread_only:
        parts.append("UNSEEN")
    return parts or ["ALL"]


def _decode(value: str | None) -> str:
    if not value:
        return ""
    return str(email.header.make_header(email.header.decode_header(value)))


def _folder(client: imaplib.IMAP4_SSL, folder: str) -> None:
    status, _ = client.select(_quote(folder or "INBOX"), readonly=True)
    if status != "OK":
        raise EmailError("folder_not_found")


def _special_folder(client: imaplib.IMAP4_SSL, flag: str, fallback: str) -> str:
    status, rows = client.list()
    if status == "OK":
        for row in rows or []:
            line = row.decode(errors="replace") if isinstance(row, bytes) else str(row)
            if flag in line:
                match = re.search(r'"([^"]+)"\s*$|(\S+)\s*$', line)
                if match:
                    return match.group(1) or match.group(2)
    return fallback


def search(account: EmailAccount, *, folder: str = "INBOX", limit: int = 20, **criteria) -> list[dict]:
    """Newest first: uid, from, to, subject, date, message_id."""
    limit = max(1, min(int(limit), MAX_RESULTS))
    client = _imap(account)
    try:
        _folder(client, folder)
        status, data = client.uid("SEARCH", None, *_criteria(**criteria))
        if status != "OK":
            raise EmailError("search_failed")
        uids = (data[0] or b"").split()[-limit:][::-1]
        if not uids:
            return []
        status, rows = client.uid("FETCH", b",".join(uids).decode(),
                                  "(UID BODY.PEEK[HEADER.FIELDS (FROM TO SUBJECT DATE MESSAGE-ID)])")
        results: dict[str, dict] = {}
        for row in rows or []:
            if not isinstance(row, tuple):
                continue
            uid = re.search(rb"UID (\d+)", row[0])
            headers = email.message_from_bytes(row[1], policy=email.policy.compat32)
            if uid:
                results[uid.group(1).decode()] = {
                    "uid": uid.group(1).decode(), "from": _decode(headers["From"]), "to": _decode(headers["To"]),
                    "subject": _decode(headers["Subject"]), "date": headers["Date"] or "",
                    "message_id": (headers["Message-ID"] or "").strip(),
                }
        return [results[u.decode()] for u in uids if u.decode() in results]
    finally:
        _logout(client)


def _logout(client: imaplib.IMAP4_SSL) -> None:
    try:
        client.logout()
    except Exception:  # noqa: BLE001 - best-effort close
        pass


def _fetch(client: imaplib.IMAP4_SSL, uid: str) -> EmailMessage:
    if not re.fullmatch(r"\d{1,10}", str(uid)):
        raise EmailError("invalid_uid")
    status, rows = client.uid("FETCH", str(uid), "(BODY.PEEK[])")
    raw = next((row[1] for row in rows or [] if isinstance(row, tuple)), None)
    if status != "OK" or raw is None:
        raise EmailError("message_not_found")
    return email.message_from_bytes(raw, policy=email.policy.default)  # type: ignore[return-value]


def _html_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style).*?</\1>", "", html)
    html = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</tr>", "\n", html)
    return unescape(re.sub(r"<[^>]+>", "", html))


def _body_text(message: EmailMessage) -> str:
    part = message.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    content = part.get_content()
    text = _html_text(content) if part.get_content_type() == "text/html" else content
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:MAX_BODY_CHARS] + ("\n[truncated]" if len(text) > MAX_BODY_CHARS else "")


def read(account: EmailAccount, uid: str, *, folder: str = "INBOX") -> dict:
    client = _imap(account)
    try:
        _folder(client, folder)
        message = _fetch(client, uid)
    finally:
        _logout(client)
    attachments = [
        {"filename": part.get_filename() or "", "content_type": part.get_content_type(),
         "size": len(part.get_payload(decode=True) or b"")}
        for part in message.iter_attachments()
    ]
    return {
        "uid": str(uid), "folder": folder, "from": str(message["From"] or ""), "to": str(message["To"] or ""),
        "cc": str(message["Cc"] or ""), "subject": str(message["Subject"] or ""), "date": str(message["Date"] or ""),
        "message_id": str(message["Message-ID"] or "").strip(), "body": _body_text(message),
        "attachments": attachments,
    }


# ── Compose, draft, send ────────────────────────────────────────────────

def _recipients(values: list[str] | str | None) -> list[str]:
    if not values:
        return []
    items = [values] if isinstance(values, str) else list(values)
    found = [addr for _, addr in getaddresses(items) if addr]
    bad = [addr for addr in found if not _ADDRESS.fullmatch(addr)]
    if bad:
        raise EmailError("invalid_recipient", ", ".join(bad[:3]))
    return found


def parent_info(account: EmailAccount, uid: str, *, folder: str = "INBOX") -> dict:
    """The message a reply would thread on: its Message-ID, sender and reply subject."""
    client = _imap(account)
    try:
        _folder(client, folder)
        parent = _fetch(client, uid)
    finally:
        _logout(client)
    subject = _decode(str(parent["Subject"] or ""))
    message_id = str(parent["Message-ID"] or "").strip()
    if not message_id:
        raise EmailError("no_message_id", "that message can't be replied to in its thread")
    return {
        "message_id": message_id,
        "from": _decode(str(parent["From"] or "")),
        "subject": subject,
        "reply_subject": subject if subject.lower().startswith("re:") else f"Re: {subject}",
    }


def compose(account: EmailAccount, *, to: list[str] | str, subject: str, body: str,
            cc: list[str] | str | None = None, reply_to_uid: str | None = None,
            folder: str = "INBOX", signature: str = "",
            expected_parent_id: str | None = None) -> EmailMessage:
    """Build the message; a reply threads on the parent (In-Reply-To/References)."""
    to_list, cc_list = _recipients(to), _recipients(cc)
    if not to_list:
        raise EmailError("no_recipient")
    if len(body) > MAX_BODY_CHARS:
        raise EmailError("body_too_long", f"at most {MAX_BODY_CHARS} characters")
    if len(to_list) + len(cc_list) > MAX_RECIPIENTS:
        raise EmailError("too_many_recipients", f"at most {MAX_RECIPIENTS}; no bulk mail")
    message = EmailMessage()
    domain = account.address.rsplit("@", 1)[-1]
    if account.display_name:
        local, _, host = account.address.partition("@")
        message["From"] = Address(account.display_name, local, host)
    else:
        message["From"] = account.address
    message["To"] = ", ".join(to_list)
    if cc_list:
        message["Cc"] = ", ".join(cc_list)
    message["Date"] = formatdate(localtime=True)
    message["Message-ID"] = make_msgid(domain=domain)
    if reply_to_uid:
        client = _imap(account)
        try:
            _folder(client, folder)
            parent = _fetch(client, reply_to_uid)
        finally:
            _logout(client)
        parent_id = str(parent["Message-ID"] or "").strip()
        if expected_parent_id is not None and (not parent_id or parent_id != expected_parent_id):
            # Approved as a reply to another message (the uid now names a different one).
            raise EmailError("thread_changed", "the message this replies to is no longer the same")
        if parent_id:
            message["In-Reply-To"] = parent_id
            message["References"] = " ".join(filter(None, [str(parent["References"] or "").strip(), parent_id]))
        parent_subject = str(parent["Subject"] or "")
        if not subject.strip():
            subject = parent_subject if parent_subject.lower().startswith("re:") else f"Re: {parent_subject}"
    message["Subject"] = subject.strip() or "(no subject)"
    message.set_content(body.rstrip() + (f"\n\n{signature}" if signature else "") + "\n")
    return message


def save_draft(account: EmailAccount, message: EmailMessage) -> dict:
    client = _imap(account)
    try:
        drafts = _special_folder(client, "\\Drafts", "Drafts")
        status, _ = client.append(_quote(drafts), "(\\Draft)", imaplib.Time2Internaldate(_now()),
                                  message.as_bytes())
        if status != "OK":
            raise EmailError("draft_failed")
        return {"saved_to": drafts, "message_id": str(message["Message-ID"])}
    finally:
        _logout(client)


def send(account: EmailAccount, message: EmailMessage) -> dict:
    recipients = [addr for _, addr in getaddresses(
        [str(message["To"] or ""), str(message["Cc"] or "")]) if addr]
    try:
        context = ssl.create_default_context()
        if account.smtp_tls:
            server: smtplib.SMTP = smtplib.SMTP_SSL(account.smtp_host, account.smtp_port,
                                                    context=context, timeout=TIMEOUT_S)
        else:
            server = smtplib.SMTP(account.smtp_host, account.smtp_port, timeout=TIMEOUT_S)
            server.starttls(context=context)
        with server:
            account.login_smtp(server)
            refused = server.send_message(message, from_addr=parseaddr(account.address)[1],
                                          to_addrs=recipients)
    except smtplib.SMTPAuthenticationError:
        raise EmailError("smtp_login_failed") from None
    except smtplib.SMTPRecipientsRefused:
        raise EmailError("recipient_refused") from None
    except (smtplib.SMTPException, OSError, ssl.SSLError):
        # Not retried: the message may have gone out (never risk a duplicate).
        raise EmailError("send_failed_check_sent_folder") from None
    refused_list = sorted(refused or {})
    delivered = [addr for addr in recipients if addr not in refused]
    result = {"sent": True, "message_id": str(message["Message-ID"]), "to": delivered}
    if refused_list:
        # Partly sent: say who didn't get it; never resend to the others.
        result.update(partial=True, refused=refused_list)
    return result


_ERROR_WORDS = {
    "not_connected": "No email account is saved yet.",
    "needs_server": "Enter the IMAP and SMTP servers for this address.",
    "invalid_server": "One of the server addresses isn't valid.",
    "imap_login_failed": "The mail server refused the sign-in. Check the address and use an app password.",
    "smtp_login_failed": "The outgoing server refused the sign-in. Check the username and app password.",
    "imap_unreachable": "Couldn't reach the incoming (IMAP) server.",
    "smtp_unreachable": "Couldn't reach the outgoing (SMTP) server.",
}


def describe_error(code: str) -> str:
    return _ERROR_WORDS.get(code, "The email check failed.")


def check(account: EmailAccount) -> dict:
    """Sign in to both servers without reading or sending anything."""
    client = _imap(account)
    _logout(client)
    try:
        context = ssl.create_default_context()
        if account.smtp_tls:
            server: smtplib.SMTP = smtplib.SMTP_SSL(account.smtp_host, account.smtp_port,
                                                    context=context, timeout=TIMEOUT_S)
        else:
            server = smtplib.SMTP(account.smtp_host, account.smtp_port, timeout=TIMEOUT_S)
            server.starttls(context=context)
        with server:
            account.login_smtp(server)
    except smtplib.SMTPAuthenticationError:
        raise EmailError("smtp_login_failed") from None
    except (smtplib.SMTPException, OSError, ssl.SSLError):
        raise EmailError("smtp_unreachable") from None
    return {"ok": True, "message": f"Working: bots can read and send as {account.address}."}


def check_record(record) -> None:
    """:func:`check` for a connection record that isn't saved yet."""
    check(account_from(record.meta, record.secret["password"]))


def _now() -> float:
    import time
    return time.time()
