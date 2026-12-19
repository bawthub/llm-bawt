"""Email integration unit tests (TASK-3038): no network, IMAP/SMTP mocked."""
from email.message import EmailMessage
import smtplib

import pytest

from llm_bawt.integrations import email_account as ea


ACCOUNT = ea.EmailAccount(
    address="agent@example.com", display_name="Agent", imap_host="imap.example.com", imap_port=993,
    smtp_host="smtp.example.com", smtp_port=465, smtp_tls=True, username="agent@example.com",
    password="not-a-real-secret",
)


def test_repr_hides_password():
    assert "not-a-real-secret" not in repr(ACCOUNT)


def test_criteria_quotes_and_validates():
    assert ea._criteria() == ["ALL"]
    assert ea._criteria(from_='a "b"', unread_only=True) == ["FROM", '"a \\"b\\""', "UNSEEN"]
    assert ea._criteria(since="01-Dec-2026") == ["SINCE", "01-Dec-2026"]
    with pytest.raises(ea.EmailError) as err:
        ea._criteria(since="2026-12-01")
    assert err.value.code == "invalid_since"


def test_compose_rejects_bad_and_bulk_recipients():
    with pytest.raises(ea.EmailError) as err:
        ea.compose(ACCOUNT, to=[], subject="s", body="b")
    assert err.value.code == "no_recipient"
    with pytest.raises(ea.EmailError) as err:
        ea.compose(ACCOUNT, to=["not-an-address"], subject="s", body="b")
    assert err.value.code == "invalid_recipient"
    many = [f"user{i}@example.com" for i in range(ea.MAX_RECIPIENTS + 1)]
    with pytest.raises(ea.EmailError) as err:
        ea.compose(ACCOUNT, to=many, subject="s", body="b")
    assert err.value.code == "too_many_recipients"


def test_compose_new_message_has_signature_and_ids():
    message = ea.compose(ACCOUNT, to=["friend@example.org"], cc="other@example.org",
                         subject="Hello", body="Hi there", signature="-- \nSent by bot")
    assert message["To"] == "friend@example.org"
    assert message["Cc"] == "other@example.org"
    assert message["Subject"] == "Hello"
    assert message["Message-ID"].endswith("@example.com>")
    assert "In-Reply-To" not in message
    assert message.get_content().endswith("Hi there\n\n-- \nSent by bot\n")


def test_compose_reply_threads_on_parent(monkeypatch):
    parent = EmailMessage()
    parent["Message-ID"] = "<p2@example.org>"
    parent["References"] = "<p1@example.org>"
    parent["Subject"] = "Plans"
    fake = object()
    monkeypatch.setattr(ea, "_imap", lambda account: fake)
    monkeypatch.setattr(ea, "_folder", lambda client, folder: None)
    monkeypatch.setattr(ea, "_fetch", lambda client, uid: parent)
    monkeypatch.setattr(ea, "_logout", lambda client: None)
    message = ea.compose(ACCOUNT, to=["friend@example.org"], subject="", body="Sure", reply_to_uid="7")
    assert message["In-Reply-To"] == "<p2@example.org>"
    assert message["References"] == "<p1@example.org> <p2@example.org>"
    assert message["Subject"] == "Re: Plans"


def test_send_failure_is_never_retried(monkeypatch):
    calls = []

    class Boom:
        def __init__(self, *args, **kwargs):
            calls.append(1)
            raise smtplib.SMTPServerDisconnected("gone")

    monkeypatch.setattr(smtplib, "SMTP_SSL", Boom)
    message = ea.compose(ACCOUNT, to=["friend@example.org"], subject="s", body="b")
    with pytest.raises(ea.EmailError) as err:
        ea.send(ACCOUNT, message)
    assert err.value.code == "send_failed_check_sent_folder"
    assert len(calls) == 1



def test_server_urls_fill_in_known_providers():
    assert ea.server_urls("someone@Gmail.com") == ("imaps://imap.gmail.com:993", "smtps://smtp.gmail.com:465")
    assert ea.server_urls("a@example.net", "imaps://mail.example.net", "smtp://mail.example.net:587") == (
        "imaps://mail.example.net", "smtp://mail.example.net:587")
    with pytest.raises(ea.EmailError) as err:
        ea.server_urls("a@example.net")
    assert err.value.code == "needs_server"
    assert "app password" in ea.describe_error("imap_login_failed")


@pytest.mark.parametrize("bad", ["a\r\nX LOGOUT", "a\nb", "a\x00b"])
def test_quote_refuses_line_breaks(bad):
    with pytest.raises(ea.EmailError) as err:
        ea._criteria(subject=bad)
    assert err.value.code == "invalid_text"
    with pytest.raises(ea.EmailError):
        ea._quote(bad)


def test_send_reports_partly_refused_recipients(monkeypatch):
    class Server:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def login(self, *args): pass
        def send_message(self, *args, **kwargs): return {"bad@example.org": (550, b"no such user")}

    monkeypatch.setattr(smtplib, "SMTP_SSL", Server)
    message = ea.compose(ACCOUNT, to=["friend@example.org", "bad@example.org"], subject="s", body="b")
    result = ea.send(ACCOUNT, message)
    assert result["partial"] is True
    assert result["refused"] == ["bad@example.org"]
    assert result["to"] == ["friend@example.org"]


def test_approved_send_refuses_after_the_mailbox_changed(monkeypatch):
    import asyncio
    from llm_bawt.mcp_server import email_tools

    sent = []
    monkeypatch.setattr(ea, "require_account", lambda config: ACCOUNT)
    monkeypatch.setattr(ea, "send", lambda account, message: sent.append(message) or {"sent": True})
    result = asyncio.run(email_tools.email_send(
        bot_id="bot", to=["friend@example.org"], body="b", subject="s", from_address="old@example.net"))
    assert result["code"] == "account_changed" and sent == []
    result = asyncio.run(email_tools.email_send(bot_id="bot", to=["friend@example.org"], body="b", subject="s"))
    assert result["code"] == "not_approved" and sent == []
    result = asyncio.run(email_tools.email_send(
        bot_id="bot", to=["friend@example.org"], body="b", subject="s", from_address="agent@example.com"))
    assert result["ok"] is True and len(sent) == 1


def test_compose_refuses_a_body_longer_than_the_card_shows():
    with pytest.raises(ea.EmailError) as err:
        ea.compose(ACCOUNT, to=["friend@example.org"], subject="s", body="z" * (ea.MAX_BODY_CHARS + 1))
    assert err.value.code == "body_too_long"


def test_reply_refuses_when_the_uid_now_names_another_message(monkeypatch):
    parent = EmailMessage()
    parent["Message-ID"] = "<other@example.org>"
    parent["Subject"] = "Something else"
    monkeypatch.setattr(ea, "_imap", lambda account: object())
    monkeypatch.setattr(ea, "_folder", lambda client, folder: None)
    monkeypatch.setattr(ea, "_fetch", lambda client, uid: parent)
    monkeypatch.setattr(ea, "_logout", lambda client: None)
    with pytest.raises(ea.EmailError) as err:
        ea.compose(ACCOUNT, to=["friend@example.org"], subject="Re: Plans", body="Sure",
                   reply_to_uid="7", expected_parent_id="<p2@example.org>")
    assert err.value.code == "thread_changed"


def test_reply_needs_a_parent_message_id(monkeypatch):
    blank = EmailMessage()
    blank["Subject"] = "No id"
    monkeypatch.setattr(ea, "_imap", lambda account: object())
    monkeypatch.setattr(ea, "_folder", lambda client, folder: None)
    monkeypatch.setattr(ea, "_fetch", lambda client, uid: blank)
    monkeypatch.setattr(ea, "_logout", lambda client: None)
    with pytest.raises(ea.EmailError) as err:
        ea.parent_info(ACCOUNT, "7")
    assert err.value.code == "no_message_id"
    with pytest.raises(ea.EmailError) as err:
        ea.compose(ACCOUNT, to=["friend@example.org"], subject="Re: x", body="b",
                   reply_to_uid="7", expected_parent_id="")
    assert err.value.code == "thread_changed"


def test_google_signin_uses_xoauth2_not_a_password():
    import base64
    from dataclasses import replace
    account = replace(ACCOUNT, password="", oauth_token="tok123")
    seen = {}

    class Imap:
        def authenticate(self, mech, cb):
            seen["imap"] = (mech, cb(b""))

        def login(self, *a):
            raise AssertionError("password login used")

    class Smtp:
        def ehlo(self):
            pass

        def docmd(self, cmd, arg):
            seen["smtp"] = (cmd, arg)
            return 235, b"ok"

        def login(self, *a):
            raise AssertionError("password login used")

    account.login_imap(Imap())
    account.login_smtp(Smtp())
    raw = f"user={account.username}\x01auth=Bearer tok123\x01\x01".encode()
    assert seen["imap"] == ("XOAUTH2", raw)
    assert seen["smtp"] == ("AUTH", "XOAUTH2 " + base64.b64encode(raw).decode())
    assert "tok123" not in repr(account)


def test_no_password_mailbox_falls_back_to_google_signin(monkeypatch):
    monkeypatch.setattr(ea, "read_connection", lambda *a, **k: None)
    monkeypatch.setattr(ea, "integration_spec", lambda i: None)
    google = ea.EmailAccount("bots@example.com", "", "imap.gmail.com", 993, "smtp.gmail.com", 465,
                             True, "bots@example.com", "", oauth_token="t")
    monkeypatch.setattr(ea, "_google_account", lambda config: google)
    assert ea.load_account(object()) is google
