#!/usr/bin/env python3
"""bh-playground (TASK-3487): pull to a file, push for replaces, list versions."""
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

loader = importlib.machinery.SourceFileLoader("bh_playground", str(Path(__file__).resolve().parents[1] / "docker" / "bh-playground"))
spec = importlib.util.spec_from_loader(loader.name, loader)
bp = importlib.util.module_from_spec(spec)
loader.exec_module(bp)

PG = "pg_01ABCDEFGHJKMNPQRSTVWXYZ01"
META = {"id": PG, "user_id": "sample-user", "sender_bot_id": "examplebot", "title": "Mock",
        "revision": 2, "revised_by_bot_id": "otherbot", "kind": "html", "size_bytes": 8,
        "updated_at": "2026-01-02T00:00:00+00:00", "created_at": "2026-01-01T00:00:00+00:00"}


class Handler(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):
        pass

    def _send(self, status, data, ctype="application/json", extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        Handler.seen.append(("GET", self.path, dict(self.headers), b""))
        if self.path.startswith(f"/v1/playground/{PG}/source"):
            rev = "1" if "revision=1" in self.path else "2"
            return self._send(200, f"<p>{rev}</p>".encode(), "text/plain",
                              {"X-Playground-Kind": "html", "X-Playground-Revision": rev})
        if self.path == f"/v1/playground/{PG}/versions":
            return self._send(200, json.dumps({"items": [{
                "revision": 1, "author_bot_id": "examplebot", "title": "Mock", "kind": "html",
                "size_bytes": 8, "created_at": "2026-01-01T00:00:00+00:00"}]}).encode())
        if self.path == f"/v1/playground/{PG}":
            return self._send(200, json.dumps(META).encode())
        if self.path == "/v1/git/identity":
            return self._send(200, json.dumps({"bot_id": "examplebot"}).encode())
        return self._send(404, b'{"detail":"not_found"}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Handler.seen.append(("POST", self.path, dict(self.headers), body))
        self._send(200, json.dumps({"asset_id": "ma_01SAMPLE"}).encode())


class BhPlaygroundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        Handler.seen.clear()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        env = {"LLM_BAWT_API_URL": f"http://127.0.0.1:{self.server.server_port}",
               "LLM_BAWT_TASK_TURN_CONTEXT": "turn-cap", "BAWT_UPLOAD_USER": ""}
        p = patch.dict(os.environ, env)
        p.start()
        self.addCleanup(p.stop)
        cwd = os.getcwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, cwd)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = bp.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_pull_writes_the_source_with_a_kind_extension(self):
        code, out, _ = self.run_cli("pull", PG)
        self.assertEqual(code, 0)
        self.assertEqual((self.dir / f"{PG}.html").read_text(), "<p>2</p>")
        self.assertIn("revision=2", out)
        code, _, _ = self.run_cli("pull", PG, "old/v1.html", "--revision", "1")
        self.assertEqual((self.dir / "old/v1.html").read_text(), "<p>1</p>")
        _, path, headers, _ = Handler.seen[-2]
        self.assertTrue(path.endswith("/source?revision=1"))
        self.assertEqual({k.lower(): v for k, v in headers.items()}["x-llm-bawt-task-turn-context"],
                         "turn-cap")

    def test_push_uploads_as_the_artifact_owner_and_prints_the_replace_call(self):
        (self.dir / "mock.html").write_text("<p>3</p>")
        code, out, _ = self.run_cli("push", "mock.html", "--replaces", PG)
        self.assertEqual(code, 0)
        method, path, headers, body = Handler.seen[-1]
        self.assertEqual((method, path), ("POST", "/v1/uploads?source=agent_attachment"))
        self.assertEqual({k.lower(): v for k, v in headers.items()}["x-entity-id"], "sample-user")
        self.assertIn(b"Content-Type: text/html", body)
        self.assertIn(b"<p>3</p>", body)
        self.assertIn('asset_id="ma_01SAMPLE", replaces="' + PG + '"', out)
        self.assertIn('title="Mock"', out)

    def test_pull_refuses_to_overwrite_local_edits_without_force(self):
        self.assertEqual(self.run_cli("pull", PG)[0], 0)
        (self.dir / f"{PG}.html").write_text("<p>my edit</p>")
        code, _, err = self.run_cli("pull", PG, "--revision", "1")
        self.assertEqual(code, 2)
        self.assertIn("--force", err)
        self.assertEqual((self.dir / f"{PG}.html").read_text(), "<p>my edit</p>")
        self.assertEqual(self.run_cli("pull", PG, "--revision", "1", "--force")[0], 0)
        self.assertEqual((self.dir / f"{PG}.html").read_text(), "<p>1</p>")

    def test_first_push_on_an_empty_playground_uploads_as_the_bot(self):
        (self.dir / "new.html").write_text("<p>new</p>")
        code, out, _ = self.run_cli("push", "new.html")
        self.assertEqual(code, 0)
        method, path, headers, _ = Handler.seen[-1]
        self.assertEqual((method, path), ("POST", "/v1/uploads?source=agent_attachment"))
        self.assertEqual({k.lower(): v for k, v in headers.items()}["x-entity-id"], "examplebot")
        self.assertNotIn("replaces", out)
        self.assertFalse(any(p.startswith("/v1/playground?") for _, p, _, _ in Handler.seen))

    def test_versions_lists_history_then_current(self):
        code, out, _ = self.run_cli("versions", PG)
        self.assertEqual(code, 0)
        lines = out.strip().splitlines()
        self.assertTrue(lines[0].startswith("rev 1  examplebot"))
        self.assertTrue(lines[1].startswith("rev 2  otherbot") and lines[1].endswith("(current)"))

    def test_bad_id_and_missing_file_are_usage_errors(self):
        self.assertEqual(self.run_cli("pull", "nope")[0], 2)
        self.assertEqual(self.run_cli("push", "missing.html")[0], 2)
        self.assertEqual(self.run_cli("frob")[0], 2)
        code, _, err = self.run_cli("pull", "pg_01ZZZZZZZZZZZZZZZZZZZZZZZZ")
        self.assertEqual(code, 1)
        self.assertIn("HTTP 404", err)


if __name__ == "__main__":
    unittest.main()
