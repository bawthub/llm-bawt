#!/usr/bin/env python3
"""bh api (TASK-3418, TASK-3684): routing, auth headers, spec listing, exit codes, wrapper."""
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import tempfile
import subprocess
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

loader = importlib.machinery.SourceFileLoader("bh_api", str(Path(__file__).resolve().parents[1] / "docker" / "bh-api.py"))
spec = importlib.util.spec_from_loader(loader.name, loader)
bh = importlib.util.module_from_spec(spec)
loader.exec_module(bh)

LLM_SPEC = {"paths": {
    "/v1/playground": {"get": {"summary": "List Artifacts"}},
    "/v1/playground/{artifact_id}/state": {"post": {"summary": "Set State",
        "parameters": [{"name": "artifact_id", "in": "path", "required": True}]}},
    "/v1/bots": {"get": {"summary": "List Bots"}},
}}
HUB_SPEC = {"paths": {"/api/tasks/{id}": {"get": {"responses": {}}}}}
PICTURE = b"RIFF\x9a\xff\x00\x00WEBP\n"


class Handler(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):
        pass

    def _reply(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        Handler.seen.append((self.command, self.path, dict(self.headers), body))
        if self.path == "/openapi.json":
            status, out = 200, LLM_SPEC
        elif self.path == "/v1/bawthub/api/openapi.json":
            status, out = 200, HUB_SPEC
        elif self.path.startswith("/v1/fail"):
            status, out = 403, {"detail": "nope"}
        else:
            status, out = 200, {"ok": True}
        picture = self.path == "/v1/picture"
        data = PICTURE if picture else json.dumps(out).encode()
        self.send_response(status)
        self.send_header("Content-Type", "image/webp" if picture else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _reply


class BhApiTest(unittest.TestCase):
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
        env = {"LLM_BAWT_API_URL": f"http://127.0.0.1:{self.server.server_port}",
               "LLM_BAWT_TASK_TURN_CONTEXT": "turn-cap", "XDG_CACHE_HOME": tmp.name,
               "BH_API_CACHE_TTL": "0"}
        p = patch.dict(os.environ, env)
        p.start()
        self.addCleanup(p.stop)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = bh.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_endpoints_grep_reads_both_specs(self):
        code, out, _ = self.run_cli("endpoints", "playground")
        self.assertEqual(code, 0)
        self.assertIn("GET    /v1/playground  List Artifacts", out)
        self.assertNotIn("/v1/bots", out)
        code, out, _ = self.run_cli("endpoints", "--api", "hub")
        self.assertIn("/api/tasks/{id}", out)

    def test_get_sends_turn_header_and_query(self):
        code, out, _ = self.run_cli("get", "/v1/playground", "view=all", "bot=examplebot")
        self.assertEqual(code, 0)
        method, path, headers, _ = Handler.seen[-1]
        self.assertEqual(path, "/v1/playground?view=all&bot=examplebot")
        lowered = {k.lower(): v for k, v in headers.items()}
        self.assertEqual(lowered["x-llm-bawt-task-turn-context"], "turn-cap")
        self.assertEqual(json.loads(out), {"ok": True})

    def test_post_pairs_become_body_and_hub_paths_use_relay(self):
        self.run_cli("post", "/api/x/y", "action=archive", "n:=3")
        method, path, _, body = Handler.seen[-1]
        self.assertEqual((method, path), ("POST", "/v1/bawthub/api/x/y"))
        self.assertEqual(json.loads(body), {"action": "archive", "n": 3})

    def test_http_error_exit_1_with_status(self):
        code, _, err = self.run_cli("get", "/v1/fail")
        self.assertEqual(code, 1)
        self.assertIn("HTTP 403", err)
        self.assertIn("nope", err)

    def test_a_picture_arrives_byte_for_byte(self):
        for flags in ([], ["--raw"]):
            done = subprocess.run(["sh", str(WRAPPER), "api", "get", "/v1/picture", *flags], capture_output=True)
            self.assertEqual((done.returncode, done.stdout), (0, PICTURE))

    def test_describe_matches_real_path(self):
        code, out, _ = self.run_cli("describe", "post", "/v1/playground/pg_1/state")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["path"], "/v1/playground/{artifact_id}/state")

    def test_no_credential_exit_3(self):
        with patch.dict(os.environ, {"LLM_BAWT_TASK_TURN_CONTEXT": "", "LLM_BAWT_API_KEY_FILE": ""}):
            code, _, err = self.run_cli("get", "/v1/bots")
        self.assertEqual(code, 3)
        self.assertNotIn("turn-cap", err)

    def test_dot_segments_refused(self):
        code, _, _ = self.run_cli("get", "/api/../v1/bots")
        self.assertEqual(code, 2)
        self.assertEqual(Handler.seen, [])

    def test_unreadable_spec_cache_is_a_miss(self):
        with patch.dict(os.environ, {"BH_API_CACHE_TTL": "120"}), \
                patch.object(bh.Path, "stat", side_effect=PermissionError(13, "denied")):
            code, out, _ = self.run_cli("endpoints", "--api", "llm", "playground")
        self.assertEqual(code, 0)
        self.assertIn("/v1/playground", out)

    def test_key_file_used_outside_a_turn(self):
        key = Path(os.environ["XDG_CACHE_HOME"]) / "api-key"
        key.write_text("install-key\n")
        with patch.dict(os.environ, {"LLM_BAWT_TASK_TURN_CONTEXT": "", "LLM_BAWT_API_KEY_FILE": str(key)}):
            code, out, err = self.run_cli("get", "/v1/bots")
        self.assertEqual(code, 0)
        lowered = {k.lower(): v for k, v in Handler.seen[-1][2].items()}
        self.assertEqual(lowered["x-llm-bawt-key"], "install-key")
        self.assertNotIn("x-llm-bawt-task-turn-context", lowered)
        self.assertNotIn("install-key", out + err)


WRAPPER = Path(__file__).resolve().parents[1] / "docker" / "bh"


class BhWrapperTest(unittest.TestCase):
    """The image's `bh`: `bh api` reaches the client; service commands are refused."""

    def run_bh(self, *argv):
        return subprocess.run(["sh", str(WRAPPER), *argv], capture_output=True, text=True,
                              env={**os.environ, "LLM_BAWT_TASK_TURN_CONTEXT": "", "LLM_BAWT_API_KEY_FILE": ""})

    def test_api_dispatches_to_client(self):
        done = self.run_bh("api", "--help")
        self.assertEqual(done.returncode, 0)
        self.assertIn("bh api endpoints", done.stdout)
        done = self.run_bh("api", "get", "/v1/bots")
        self.assertEqual(done.returncode, 3)
        self.assertIn("bh api: no credential", done.stderr)

    def test_service_commands_point_at_the_host(self):
        done = self.run_bh("status")
        self.assertEqual(done.returncode, 2)
        self.assertIn("machine that hosts BawtHub", done.stderr)
        self.assertEqual(self.run_bh().returncode, 0)


if __name__ == "__main__":
    unittest.main()
