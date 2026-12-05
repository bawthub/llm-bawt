"""TASK-2845: bridges report the MCP servers they load; no secrets leave the bridge."""
from __future__ import annotations

import asyncio
import json

from agent_bridge import mcp_inventory as inv
from llm_bawt.integrations.mcp_servers.inventory import merge, read

SECRET = "tok-should-never-leak"


def _claude_home(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text(json.dumps({"mcpServers": {
        "bawthub": {"type": "http", "url": "http://app:8001/mcp?key=" + SECRET},
        "crawl4ai": {"type": "sse", "url": "http://crawl4ai:11235/mcp/sse",
                     "headers": {"Authorization": "Bearer " + SECRET}},
        "local": {"type": "stdio", "command": "/opt/tools/bin/local-mcp", "args": ["--token", SECRET],
                  "env": {"KEY": SECRET}},
        "remote": {"type": "stdio", "command": "ssh",
                   "args": ["-i", "/keys/id_" + SECRET, "-p", "2222", "user@mac.example.lan", "run", SECRET]},
        "broken": {"type": "http"},
    }}))
    return tmp_path


def test_claude_report_is_public_and_marks_hand_added(tmp_path):
    record = inv.collect("claude-code", _claude_home(tmp_path))
    assert SECRET not in json.dumps(record)
    assert record["harness"] == "claude"
    assert record["servers"] == [
        {"name": "bawthub", "transport": "streamable_http", "target": "http://app:8001", "built_in": True},
        {"name": "crawl4ai", "transport": "sse", "target": "http://crawl4ai:11235", "built_in": True},
        {"name": "local", "transport": "stdio", "target": "local-mcp", "built_in": False},
        {"name": "remote", "transport": "stdio", "target": "ssh mac.example.lan", "built_in": False},
    ]


def test_codex_report_reads_config_toml(tmp_path, monkeypatch):
    monkeypatch.delenv("CODEX_HOME", raising=False)
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex" / "config.toml").write_text(
        '[mcp_servers.bawthub]\nurl = "http://app:8001/mcp"\n\n'
        f'[mcp_servers.crawl4ai]\nurl = "http://crawl4ai:11235/mcp/sse"\nheaders = {{ Authorization = "Bearer {SECRET}" }}\n\n'
        '[mcp_servers.off]\nurl = "https://off.example.net/mcp"\nenabled = false\n')
    record = inv.collect("codex", tmp_path)
    assert SECRET not in json.dumps(record)
    assert [(s["name"], s["transport"], s["built_in"]) for s in record["servers"]] == [
        ("bawthub", "streamable_http", True), ("crawl4ai", "sse", True)]


def test_missing_config_reports_nothing(tmp_path):
    assert inv.collect("claude-code", tmp_path)["servers"] == []


def test_merge_groups_bridges_and_keeps_variants():
    def report(harness, *servers):
        return json.dumps({"harness": harness, "servers": list(servers)})

    bawt = {"name": "bawthub", "transport": "streamable_http", "target": "http://app:8001", "built_in": True}
    rea = {"name": "rea", "transport": "stdio", "target": "rea", "built_in": False}
    rows = merge([
        ("house-a", "claude-code", report("claude", bawt)),
        ("mansion", "claude-code", report("claude", bawt, rea)),
        ("mansion", "codex", report("codex", bawt, {**rea, "target": "rea-other"})),
        ("mansion", "bad", "not json"),
    ])
    assert [(r["name"], r["target"], r["hand_added"]) for r in rows] == [
        ("bawthub", "http://app:8001", False), ("rea", "rea", True), ("rea", "rea-other", True)]
    assert rows[0]["bridges"] == [
        {"harness": "claude", "backend": "claude-code", "slot": "mansion"},
        {"harness": "claude", "backend": "claude-code", "slot": "house-a"},
        {"harness": "codex", "backend": "codex", "slot": "mansion"},
    ]


class FakeRedis:
    def __init__(self):
        self.data = {}

    async def set(self, key, value, ex=None):
        self.data[key] = value

    async def get(self, key):
        return self.data.get(key)

    async def scan_iter(self, match, count):
        prefix = match.rstrip("*")
        for key in list(self.data):
            if key.startswith(prefix):
                yield key


def test_publish_then_read_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(inv.Path, "home", classmethod(lambda cls: _claude_home(tmp_path)))
    redis = FakeRedis()

    async def run():
        await inv.publish(redis, inv.MANSION, "claude-code", None)
        return await read(redis)

    rows = asyncio.run(run())
    assert "agent:mcp_inventory:mansion:claude-code" in redis.data
    assert [r["name"] for r in rows] == ["bawthub", "crawl4ai", "local", "remote"]
