"""TASK-2769: Reconnect hung on "Starting login…" because the bundled CLI now
prints its authorize link on claude.ai, and only claude.com was accepted."""

import pytest

from llm_bawt.service.providers import claude_login

URL = "https://claude.ai/oauth/authorize?sample-state-123"
# Captured from `claude auth login --claudeai` (bundled CLI, Dec 2026) in a pty;
# only the state value is replaced. The link is wrapped in an OSC 8 hyperlink.
REAL_OUTPUT = (
    b"Opening browser to sign in\xe2\x80\xa6\r\nIf the browser didn't open, visit:\r\n"
    b"\x1b]8;;" + URL.encode() + b"\x07" + URL.encode() + b"\x1b]8;;\x07\r\n"
    b"Paste code here if prompted > "
)


def test_current_cli_output_yields_the_authorize_url():
    m = claude_login._URL_RE.search(claude_login._clean(REAL_OUTPUT))
    assert m and m.group(0) == URL


@pytest.mark.parametrize("url", [
    "https://claude.com/cai/oauth/authorize?code=true&state=x",
    "https://claude.ai/oauth/authorize?code=true&state=x",
])
def test_both_hosts_are_accepted(url):
    assert claude_login._URL_RE.search(f"visit: {url}\r\n").group(0) == url


def test_other_hosts_are_not_accepted():
    assert claude_login._URL_RE.search("visit: https://claude.example/oauth/authorize?x") is None
