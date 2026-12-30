"""TASK-3816: commands the product names exist in the agent-bridge image.

The image build runs docker/check-agent-commands.py against its own PATH. These
tests cover that check, and fail on the same gap before anything is built.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from tests.host_only import host_only

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile.agent-bridge").read_text()
SOURCES = [ROOT / "src/llm_bawt/mcp_server", ROOT / "src/llm_bawt/prompt_defaults", ROOT / "tenant-skills"]

_spec = importlib.util.spec_from_file_location("check_agent_commands", ROOT / "docker/check-agent-commands.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def _shipped() -> set[str]:
    copied = {Path(source).name
              for sources in re.findall(r"^COPY (.+) /usr/local/bin/\S*$", DOCKERFILE, re.M)
              for source in sources.split()}
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    return copied | set(project["scripts"])


# Other programs in the image that bots are told to run. Listed by hand, because
# the machine running this test may have more or fewer. Add a name only if
# Dockerfile.agent-bridge installs it; one that runs somewhere else goes in
# ELSEWHERE in docker/check-agent-commands.py.
IMAGE_TOOLS = {"curl", "echo", "git", "grep", "mkdir", "mktemp", "node", "npx",
               "pg_dump", "pgrep", "pkill", "python3", "rm", "setsid", "ssh"}


def test_every_command_named_to_bots_is_in_the_image():
    shipped = _shipped()
    gaps = check.missing(SOURCES, (shipped | IMAGE_TOOLS).__contains__)
    assert not gaps, "bots are told to run commands the agent-bridge image lacks:\n" + "\n".join(
        f"{name}: {', '.join(sorted(where))}" for name, where in sorted(gaps.items()))
    assert {"bh-playground", "bawt-testbot", "bawt-upload"} <= shipped


def test_the_image_build_checks_everything_a_bot_reads():
    command = re.search(r"^RUN python \S*check-agent-commands\.py \\\n(.+)$", DOCKERFILE, re.M)
    assert command and command[1].split() == [
        "/app/src/llm_bawt/mcp_server", "/app/src/llm_bawt/prompt_defaults", "/opt/bawthub/skills"]


@pytest.mark.parametrize("text, expected", [
    ("Run `bawt-thing` when done.", {"bawt-thing"}),
    ("The bawt-thing format is deprecated.", set()),
    ("```\nbh-thing pull\n```", {"bh-thing"}),
    ("Use `tool --flag x` or `other [-C <repo>] <SHA>`.", {"tool", "other"}),
    ("```bash\nKEY=1 tool -x | next\n```", {"tool"}),
    ("`tool start <repo>`, later `start <repo>`.", {"tool"}),
    ("```tsx\ntool --flag\n```", set()),
    ("The `flex-wrap gap-2` class, `a -> b`, `the llm-bawt-app container`.", set()),
    ("Files under /tmp/bawt-thing/x and llm-bawt-thing.", set()),
    ("The `<bh-thing>` tag.\n```html\n<bh-thing name=\"x\"></bh-thing>\n```", set()),
    ("```bash\nbh-thing <bh-other>\n```", {"bh-thing"}),
])
def test_what_counts_as_naming_a_command(text, expected, tmp_path):
    (tmp_path / "page.md").write_text(text)
    assert set(check.scan([tmp_path])) == expected


def test_tool_text_names_our_helpers_without_backticks(tmp_path):
    (tmp_path / "tools.py").write_text('HINT = "To revise it: bh-thing pull, Edit, push."\n')
    assert set(check.scan([tmp_path])) == {"bh-thing"}


def test_a_missing_command_fails_and_a_skill_script_does_not(tmp_path, capsys):
    scripts = tmp_path / "some-skill" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "carried").write_text("#!/bin/sh\n")
    page = tmp_path / "some-skill" / "SKILL.md"
    page.write_text("Run `carried --now` first.")
    assert check.main([str(tmp_path)]) == 0
    page.write_text("Run `carried --now`, then `bawt-not-here`.")
    assert check.main([str(tmp_path)]) == 1
    assert "bawt-not-here" in capsys.readouterr().err
    assert check.main([str(tmp_path / "absent")]) == 2


class _App(BaseHTTPRequestHandler):
    seen: list[tuple[str, str, dict[str, str], bytes]] = []

    def log_message(self, *args):
        pass

    def _reply(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        headers = {k.lower(): v for k, v in self.headers.items()}
        self.seen.append((self.command, self.path, headers, body))
        data = json.dumps({"bot_id": "examplebot", "asset_id": "ma_01SAMPLE", "kind": "file",
                           "size_bytes": 2, "public_url": "https://hub.example.test/u/ma_01SAMPLE"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_DELETE = _reply


@pytest.fixture
def run():
    _App.seen.clear()
    server = HTTPServer(("127.0.0.1", 0), _App)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(command: str, *args: str, stdin: str = "", **env: str):
        return subprocess.run(
            [str(ROOT / "docker" / command), *args], input=stdin, capture_output=True, text=True, timeout=30,
            env={"PATH": os.environ["PATH"], "LLM_BAWT_API_URL": f"http://127.0.0.1:{server.server_port}", **env})

    yield call
    server.shutdown()
    server.server_close()


@host_only  # needs jq and curl; the test container has no jq
def test_upload_belongs_to_the_calling_bot(run, tmp_path):
    file = tmp_path / "note.txt"
    file.write_text("hi")
    result = run("bawt-upload", str(file), LLM_BAWT_TASK_TURN_CONTEXT="turn-cap")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "https://hub.example.test/u/ma_01SAMPLE"
    method, path, headers, _ = _App.seen[-1]
    assert (method, path) == ("POST", "/v1/uploads?source=agent_attachment")
    assert headers["x-entity-id"] == "examplebot"
    assert headers["x-llm-bawt-task-turn-context"] == "turn-cap"


@host_only  # needs jq and curl; the test container has no jq
def test_upload_outside_a_turn_needs_an_owner(run, tmp_path):
    file = tmp_path / "note.txt"
    file.write_text("hi")
    result = run("bawt-upload", str(file))
    assert result.returncode == 2 and "--user" in result.stderr
    assert not _App.seen
    assert run("bawt-upload", str(file), "--user", "sample-user").returncode == 0
    assert _App.seen[-1][2]["x-entity-id"] == "sample-user"


@host_only  # needs jq and curl; the test container has no jq
def test_upload_reads_stdin(run):
    result = run("bawt-upload", "-", "--name", "notes.txt", "--user", "sample-user", stdin="piped text")
    assert result.returncode == 0, result.stderr
    body = _App.seen[-1][3]
    assert b"piped text" in body and b'filename="notes.txt"' in body
    unnamed = run("bawt-upload", "-", "--user", "sample-user", stdin="piped text")
    assert unnamed.returncode == 2 and "--name" in unnamed.stderr
    unknown = run("bawt-upload", "--nope")
    assert unknown.returncode == 2 and "unknown option" in unknown.stderr


@host_only  # needs jq and curl; the test container has no jq
def test_testbot_creates_a_marked_throwaway_and_deletes_its_data(run):
    created = run("bawt-testbot", "create", "sample-bot", "--endpoint", "7", LLM_BAWT_TASK_TURN_CONTEXT="turn-cap")
    assert created.returncode == 0, created.stderr
    method, path, headers, body = _App.seen[-1]
    assert (method, path) == ("POST", "/v1/bots")
    assert json.loads(body)["tags"] == ["no_global_search"] and json.loads(body)["endpoint_id"] == 7
    assert json.loads(body)["test_bot"] is True
    assert headers["x-llm-bawt-task-turn-context"] == "turn-cap"
    assert run("bawt-testbot", "delete", "sample-bot", LLM_BAWT_TASK_TURN_CONTEXT="turn-cap").returncode == 0
    assert _App.seen[-1][:2] == ("DELETE", "/v1/bots/sample-bot/profile?throwaway=true")
    _App.seen.clear()  # outside a turn it could create a bot it may not delete
    assert run("bawt-testbot", "create", "sample-bot", "--endpoint", "7").returncode == 2 and not _App.seen
