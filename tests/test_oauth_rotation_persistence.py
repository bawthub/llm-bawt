"""Every login with a single-use refresh token renews and saves the same way (TASK-2267, TASK-3996)."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from llm_bawt.service.providers.chatgpt_app import ChatGPTAppLogin
from llm_bawt.service.usage.claude_oauth import ClaudeLogin
from llm_bawt.service.usage.codex_oauth import CodexLogin
from llm_bawt.service.usage.rotating_login import token_sha256
from tests.oauth_login_fakes import LoginHarness, chatgpt_app_bundle, claude_bundle, codex_bundle


@pytest.fixture(params=["claude", "codex", "chatgpt-app"])
def account(request, monkeypatch):
    login, make, key = {
        "claude": (ClaudeLogin("claude"), claude_bundle, "claudeAiOauth"),
        "codex": (CodexLogin("openai_chatgpt"), codex_bundle, "codex_auth"),
        "chatgpt-app": (ChatGPTAppLogin("chatgpt-app"), chatgpt_app_bundle, None),
    }[request.param]
    harness = LoginHarness(monkeypatch, login, make, key)
    harness.connect("old", seconds=1)
    return harness


def save_pending(account):
    """Let the background loop's step save a renewal that is still waiting."""
    account.login.refresh(buffer_s=0)


# --- one renewal at a time ---------------------------------------------------


def test_callers_who_lost_the_same_token_share_one_renewal(account):
    lost = token_sha256(account.login.access_token(account.connect("old")))
    barrier = threading.Barrier(8)

    def recover(_):
        barrier.wait(timeout=5)
        return account.used(force=True, rejected_token_sha256=lost)

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(recover, range(8))) == {"refresh-1"}
    assert account.spent == ["refresh-old"]
    assert account.stored == "refresh-1"


def test_a_rejected_older_token_does_not_renew_the_current_one(account):
    account.connect("current")
    assert account.used(force=True, rejected_token_sha256=token_sha256("older")) == "refresh-current"
    assert account.spent == []


def test_a_rejected_older_token_still_renews_one_about_to_expire(account):
    assert account.used(force=True, rejected_token_sha256=token_sha256("older")) == "refresh-1"


def test_force_without_naming_a_token_renews(account):
    account.connect("current")
    assert account.used(force=True) == "refresh-1"


def test_a_renewal_keeps_when_the_account_was_connected(account):
    account.used()
    assert account.rows.records[account.login.provider].connected_at == "2026-01-01T00:00:00+00:00"


def test_a_failed_renewal_keeps_the_stored_login_and_reports_it(account):
    account.error = RuntimeError("invalid_grant")
    assert account.used() == "refresh-old"
    assert account.used() == "refresh-old"
    assert account.spent == ["refresh-old"]  # a dead token is tried once
    assert "invalid_grant" in account.login.health()["last_refresh_error"]


# --- a renewal whose save failed ---------------------------------------------


def test_a_failed_save_keeps_the_renewed_login_and_reports_it(account):
    account.rows.fail = 1
    assert account.used() == "refresh-1"
    assert account.stored == "refresh-old"
    assert "not yet saved" in account.login.health()["last_refresh_error"]
    # Callers keep getting the renewal, never the spent token.
    assert account.used() == "refresh-1"

    save_pending(account)
    assert account.stored == "refresh-1"
    assert account.login.health()["last_refresh_error"] is None
    assert account.spent == ["refresh-old"]


def test_the_next_renewal_continues_from_the_unsaved_one(account):
    account.rows.fail = 10
    account.used()
    assert account.used(force=True) == "refresh-2"
    assert account.stored == "refresh-old"

    account.rows.fail = 0
    save_pending(account)
    assert account.stored == "refresh-2"
    assert account.spent == ["refresh-old", "refresh-1"]


@pytest.mark.parametrize("change", ["reconnect", "disconnect"])
@pytest.mark.parametrize("during_retry", [False, True])
def test_a_changed_account_wins_over_an_unsaved_renewal(account, change, during_retry):
    account.rows.fail = 1
    account.used()

    def account_write():
        if change == "reconnect":
            account.connect("fresh")
        else:
            account.disconnect()

    if during_retry:
        account.rows.after_read = account_write
    else:
        account_write()
    save_pending(account)

    expected = "refresh-fresh" if change == "reconnect" else None
    assert account.stored == expected
    assert account.used() == expected
    assert account.login.health()["last_refresh_error"] is None


def test_an_old_read_never_drops_a_newer_unsaved_renewal(account):
    account.rows.fail = 1
    account.used()

    def renew_meanwhile():
        save_pending(account)
        account.rows.fail = 1
        account.used(force=True)

    account.rows.after_read = renew_meanwhile  # the reader holds the first row
    account.login.load()

    assert account.used() == "refresh-2"
    save_pending(account)
    assert account.stored == "refresh-2"
