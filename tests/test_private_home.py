"""TASK-3002: private agent turns run in a per-session temporary harness home."""

import asyncio
from pathlib import Path

import pytest

from agent_bridge import private_home as ph


@pytest.fixture
def homes(tmp_path, monkeypatch):
    root = tmp_path / "private"
    base = tmp_path / "claude"
    base.mkdir()
    (base / ".credentials.json").write_text("{}")
    (base / "settings.json").write_text("{}")
    (base / "projects").mkdir()
    codex = tmp_path / "codex"
    codex.mkdir()
    (codex / "auth.json").write_text("{}")
    (codex / "sessions").mkdir()
    monkeypatch.setattr(ph, "ROOT", root)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(base))
    monkeypatch.setenv("CODEX_HOME", str(codex))
    monkeypatch.setenv("HOME", str(tmp_path))
    return root


@pytest.mark.real_process(reason="imports each bridge in a fresh Python interpreter")
@pytest.mark.parametrize("module", ["claude_code_bridge.__main__", "codex_bridge.__main__"])
def test_bridges_import_without_a_writable_temp_folder(module):
    """The pre-restart import check runs in a container with no writable folder."""
    import subprocess
    import sys

    code = (
        "import importlib, sys, tempfile\n"
        "def none(*_a): raise FileNotFoundError('No usable temporary directory found')\n"
        "tempfile._get_default_tempdir = none\n"
        "importlib.import_module(sys.argv[1])\n")
    result = subprocess.run([sys.executable, "-c", code, module], capture_output=True, text=True,
                            cwd=Path(ph.__file__).parents[1], timeout=120)
    assert result.returncode == 0, result.stderr[-2000:]


def test_ordinary_turn_gets_no_private_home(homes):
    assert ph.claude_env("bot", None) == {}
    assert ph.codex_env("bot", None) == {}


def test_private_claude_turn_runs_in_a_temp_home_without_transcripts(homes):
    env = ph.claude_env("bot", "priv-1")
    home = Path(env["CLAUDE_CONFIG_DIR"])
    assert home.is_dir() and homes in home.parents
    assert (home / ".credentials.json").is_symlink() and (home / "settings.json").is_symlink()
    assert not (home / "projects").exists()
    assert ph.claude_env("bot", "priv-1") == env  # same session keeps its home


def test_private_codex_turn_runs_in_a_temp_codex_home(homes):
    home = Path(ph.codex_env("bot", "priv-1")["CODEX_HOME"])
    assert (home / "auth.json").is_symlink() and not (home / "sessions").exists()


def test_private_home_is_deleted_when_the_session_ends(homes):
    home = Path(ph.claude_env("bot", "priv-1")["CLAUDE_CONFIG_DIR"])
    (home / "projects").mkdir()
    (home / "projects" / "t.jsonl").write_text("secret")
    other = Path(ph.claude_env("other-bot", "priv-2")["CLAUDE_CONFIG_DIR"])
    # The same bot's next turn elsewhere (ordinary or another session) ends it.
    ph.claude_env("bot", None)
    assert not home.exists() and other.exists()
    # A bridge restart ends every private session of that harness.
    codex = Path(ph.codex_env("bot", "priv-3")["CODEX_HOME"])
    ph.reset_all("claude")
    assert not other.exists() and codex.exists()


def test_idle_private_home_is_swept(homes, monkeypatch):
    home = Path(ph.claude_env("bot", "priv-1")["CLAUDE_CONFIG_DIR"])
    import os
    os.utime(home, (0, 0))
    ph.claude_env("someone-else", None)
    assert not home.exists()


def test_private_session_field_round_trips_to_the_claude_send_request():
    from agent_bridge.chat_command import ChatSendCommand

    base = {"request_id": "r", "session_key": "bot:u", "bot_id": "bot", "message": "hi", "model": "m"}
    assert ChatSendCommand.from_fields(base).private_session is None
    assert ChatSendCommand.from_fields({**base, ph.FIELD: "priv-1"}).private_session == "priv-1"


def test_publisher_forwards_private_session_and_app_flags_only_private(monkeypatch, tmp_path):

    (tmp_path / "k").write_text("key")
    monkeypatch.setenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE", str(tmp_path / "k"))
    from types import SimpleNamespace

    from agent_bridge.subscriber import RedisSubscriber
    from llm_bawt.agent_backends import agent_bridge as module
    from llm_bawt.sessions import persistence

    subscriber = RedisSubscriber("redis://localhost:6379/0")
    captured: dict = {}

    async def fake_xadd(_stream, fields, **_kwargs):
        captured.update(fields)
        return b"1"

    subscriber._pub_redis = SimpleNamespace(xadd=fake_xadd)
    asyncio.run(subscriber.send_command(
        session_key="s", message="hi", request_id="r", private_session="priv-1"))
    assert captured[ph.FIELD] == "priv-1"
    assert "hi" not in captured.values() and "message" not in captured  # sealed
    captured.clear()
    asyncio.run(subscriber.send_command(session_key="s", message="hi", request_id="r"))
    assert ph.FIELD not in captured

    monkeypatch.setattr(persistence, "_lookup_private", lambda sid: sid == "priv-1")
    persistence._private_cache.clear()
    assert module._private_session("priv-1") == "priv-1"
    assert module._private_session("s-2") is None
    assert module._private_session(None) is None


def test_end_command_deletes_the_home_without_another_turn(homes):
    home = Path(ph.claude_env("bot", "priv-1")["CLAUDE_CONFIG_DIR"])
    (home / "projects").mkdir()
    (home / "projects" / "t.jsonl").write_text("secret")
    assert not asyncio.run(ph.end_from_command("claude", {"action": "chat.send"}))
    assert asyncio.run(ph.end_from_command(
        "claude", {"action": ph.END_ACTION, "bot": "bot", ph.FIELD: "priv-1"}))
    assert not home.exists()


def test_idle_sweep_ends_homes_without_a_turn(homes, monkeypatch):
    import os
    import time

    home = Path(ph.claude_env("bot", "priv-1")["CLAUDE_CONFIG_DIR"])
    old = time.time() - ph.IDLE_SECONDS - 5
    os.utime(home, (old, old))
    ph._sweep_idle("claude", time.time())
    assert not home.exists()


def test_private_command_entry_is_deleted_once_read():

    class R:
        def __init__(self):
            self.deleted = []

        async def xdel(self, stream, msg_id):
            self.deleted.append((stream, msg_id))

    r = R()
    asyncio.run(ph.forget_command(r, "s", {"action": "chat.send"}, "1-0"))
    asyncio.run(ph.forget_command(r, "s", {"action": "chat.send", ph.FIELD: "priv-1"}, "2-0"))
    assert r.deleted == [("s", "2-0")]


def test_a_send_admitted_before_end_cannot_recreate_the_home(homes):
    ph.end("codex", "bot", "priv-2")
    with pytest.raises(ph.PrivateSessionEnded):
        ph.codex_env("bot", "priv-2")
    assert not any((homes / "codex").rglob("*")) if (homes / "codex").exists() else True


def test_leftovers_of_a_turn_running_at_end_are_swept(homes):
    import time

    home = Path(ph.claude_env("bot", "priv-3")["CLAUDE_CONFIG_DIR"])
    ph.end("claude", "bot", "priv-3")
    home.mkdir(parents=True)  # the running SDK writes again after the end
    (home / "t.jsonl").write_text("secret")
    ph._sweep_idle("claude", time.time())
    assert not home.exists()


def test_private_attachments_live_in_the_home_and_go_with_it(homes):
    import asyncio
    import base64

    from agent_bridge.turn_files import prepare_turn_files

    assert ph.files_root("claude", "bot", None) is None
    _, note = asyncio.run(prepare_turn_files(
        [{"mimeType": "text/plain", "content": base64.b64encode(b"x").decode(), "filename": "a.txt"}],
        "req-1", ph.files_root("claude", "bot", "priv-1")))
    home = Path(ph.claude_env("bot", "priv-1")["CLAUDE_CONFIG_DIR"])
    saved = home / "attachments" / "req-1" / "a.txt"
    assert saved.read_bytes() == b"x" and str(saved) in note
    ph.end("claude", "bot", "priv-1")
    assert not home.exists()


def test_a_private_sessions_seeded_history_stays_in_its_home(homes):
    """Audit F138: the seed went to the bot's normal home, where nothing deletes
    it and the private turn can't resume it, and readers never looked here."""
    from agent_bridge.continuity import SeedFraming
    from claude_code_bridge._bridge_helpers import _session_transcript_path
    from claude_code_bridge.session_ops import ClaudeSessionMixin

    class Bridge(ClaudeSessionMixin):
        _cwd = "/work"

    normal = Path.home() / ".claude" / "projects"
    history = [{"role": "user", "content": "a secret"}]
    framing = SeedFraming(briefing="{context}", ack="ok")
    path = Bridge()._write_seed_transcript(
        "sid-1", history, framing, ph.session_home("claude", "bot", "priv-1"))
    home = Path(ph.claude_env("bot", "priv-1")["CLAUDE_CONFIG_DIR"])

    assert path == home / "projects" / "-work" / "sid-1.jsonl"
    assert _session_transcript_path("sid-1") == path
    assert not normal.exists()
    ph.end("claude", "bot", "priv-1")
    assert _session_transcript_path("sid-1") is None
