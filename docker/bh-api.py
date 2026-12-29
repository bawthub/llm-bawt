#!/usr/bin/env python3
"""bh api — call this installation's llm-bawt and BawtHub APIs with auth handled.

Baked into the agent-bridge image (TASK-3684, from the TASK-3418 bh-api helper)
and run as `bh api`; LLM_BAWT_API_URL from the bridge's environment points it
at its own installation.

usage:
  bh api endpoints [--api llm|hub|all] [PATTERN]
      List METHOD PATH  summary, read from each API's live OpenAPI spec.
      PATTERN is a case-insensitive regex over method, path and summary.
  bh api describe METHOD PATH
      Parameters, request body and response schema of one endpoint.
      PATH may be the template (/v1/playground/{artifact_id}) or a real path.
  bh api get|post|put|patch|delete PATH [key=value ...] [key:=json ...]
         [--json '{...}' | --json @file | --json -] [--raw]
      Call an endpoint. For get/delete, key=value pairs are query parameters;
      for post/put/patch they are JSON body fields (key:=json for numbers,
      booleans, lists). --json gives the whole body and wins over pairs; a
      query string in PATH always works. Output is the JSON reply, indented
      on a terminal (--raw: the body as received).

APIs (picked from the path):
  /api/...          BawtHub (Hono), reached through llm-bawt's /v1/bawthub
                    relay as your bot. Task and project reads always work;
                    their writes go through the MCP task tools. Needs a bot
                    turn: the API key file alone (e.g. `bh api` run from the
                    host) gets 403 here. Spec: GET /api/openapi.json
  anything else     llm-bawt (FastAPI). Spec: /openapi.json

admin settings:
  Voices, preferences, models, skills, jobs, server access, updates, and
  deleting messages or memory work only when "Let bots change admin settings"
  is on (Tools > Approvals). You act for the user of your turn, and each write
  is recorded. Message and memory deletes need bot_id and user_id. For a saved
  avatar outfit, only its description can be changed. Approvals, sign-in and
  saved keys stay with a person. `endpoints` lists refused routes too; the
  reply to a refused call says why.

examples:
  # Playground cleanup: find, list, archive, delete
  bh api endpoints playground
  bh api get /v1/playground view=all bot=examplebot
  bh api post /v1/playground/pg_01ABC.../state action=archive
  bh api post /v1/playground/pg_01ABC.../state action=trash   # delete needs trash first
  bh api post /v1/playground/pg_01ABC.../delete
  # a BawtHub endpoint
  bh api endpoints --api hub tasks
  bh api get /api/tasks/tasks/TASK-3418
  bh api get /api/preferences
  bh api get /api/v1/tts/admin/config   # voice server settings; not in the spec

auth (never printed, never in argv):
  Your turn's signed capability ($LLM_BAWT_TASK_TURN_CONTEXT); outside a
  turn, the API key file ($LLM_BAWT_API_KEY_FILE). Prefer an endpoint over
  pgq: pgq is for reads no endpoint covers.

env:
  LLM_BAWT_API_URL   llm-bawt app (default http://app:8642)
  BH_API_CACHE_TTL   spec cache seconds (default 120; 0 disables)

exit codes:
  0 success  1 HTTP error (status and body on stderr)  2 usage
  3 no credential available  4 could not reach the API
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PROG = "bh api"
METHODS = ("get", "post", "put", "patch", "delete")
HUB_RELAY = "/v1/bawthub"
HUB_TASKS = ("/api/tasks/", "/api/tasks")
SPECS = {"llm": "/openapi.json", "hub": HUB_RELAY + "/api/openapi.json"}


class Fail(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def base_url() -> str:
    return os.environ.get("LLM_BAWT_API_URL", "http://app:8642").rstrip("/")


def auth_headers() -> dict[str, str]:
    turn = os.environ.get("LLM_BAWT_TASK_TURN_CONTEXT", "").strip()
    if turn:
        return {"X-LLM-Bawt-Task-Turn-Context": turn}
    key_file = os.environ.get("LLM_BAWT_API_KEY_FILE", "").strip()
    if key_file:
        try:
            key = Path(key_file).read_text().strip()
        except OSError:
            key = ""
        if key:
            return {"X-LLM-Bawt-Key": key}
    raise Fail(3, "no credential: run inside a bot turn (LLM_BAWT_TASK_TURN_CONTEXT) "
                  "or set LLM_BAWT_API_KEY_FILE")


def api_of(path: str) -> str:
    return "hub" if path == "/api" or path.startswith("/api/") else "llm"


def wire_path(path: str) -> str:
    return HUB_RELAY + path if api_of(path) == "hub" else path


def request(method: str, path: str, body: bytes | None = None) -> tuple[int, bytes, str]:
    """Return (status, body, content-type). Raises Fail(4) when unreachable."""
    headers = {"Accept": "application/json", **auth_headers()}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base_url() + path, data=body, method=method.upper(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as err:
        return err.code, err.read(), err.headers.get("Content-Type", "") if err.headers else ""
    except (urllib.error.URLError, OSError) as err:
        raise Fail(4, f"cannot reach {base_url()}: {getattr(err, 'reason', err)}") from None


# ── specs ────────────────────────────────────────────────────────────────

def cache_dir() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(root) / "bh-api"


def load_spec(api: str) -> dict:
    ttl = int(os.environ.get("BH_API_CACHE_TTL", "120") or 0)
    cached = cache_dir() / f"{api}.json"
    if ttl > 0:
        # An unreadable cache (another user's home, a read-only one) is a miss.
        try:
            if time.time() - cached.stat().st_mtime < ttl:
                return json.loads(cached.read_text())
        except (OSError, ValueError):
            pass
    status, raw, _ = request("GET", SPECS[api])
    if status != 200:
        raise Fail(1, f"{api} spec: HTTP {status}: {raw[:300].decode(errors='replace')}")
    try:
        spec = json.loads(raw)
    except ValueError:
        raise Fail(1, f"{api} spec is not JSON (this build may predate the spec route)") from None
    if ttl > 0:
        try:
            cache_dir().mkdir(parents=True, exist_ok=True)
            tmp = cached.with_suffix(".tmp")
            tmp.write_text(json.dumps(spec))
            tmp.replace(cached)
        except OSError:
            pass
    return spec


def operations(spec: dict):
    for path, item in sorted((spec.get("paths") or {}).items()):
        for method, op in item.items():
            if method in METHODS and isinstance(op, dict):
                yield method, path, op


def summary_of(op: dict) -> str:
    text = op.get("summary") or (op.get("description") or "").strip().split("\n")[0]
    return text.strip()


def cmd_endpoints(args: list[str]) -> int:
    api, pattern = "all", None
    while args:
        a = args.pop(0)
        if a == "--api":
            if not args:
                raise Fail(2, "--api needs llm, hub or all")
            api = args.pop(0)
        elif a.startswith("--api="):
            api = a.split("=", 1)[1]
        elif pattern is None:
            pattern = a
        else:
            raise Fail(2, f"unexpected argument {a}")
    if api not in ("llm", "hub", "all"):
        raise Fail(2, "--api must be llm, hub or all")
    try:
        rx = re.compile(pattern, re.I) if pattern else None
    except re.error as err:
        raise Fail(2, f"bad pattern: {err}") from None
    rows, errors = [], []
    for name in (["llm", "hub"] if api == "all" else [api]):
        try:
            spec = load_spec(name)
        except Fail as err:
            if api != "all":
                raise
            errors.append(str(err))
            continue
        for method, path, op in operations(spec):
            if name == "hub" and method != "get" and path.startswith(HUB_TASKS):
                continue  # task writes go through the MCP tools
            line = f"{method.upper():<7}{path}"
            summ = summary_of(op)
            if rx and not rx.search(f"{method} {path} {summ}"):
                continue
            rows.append(f"{line}  {summ}" if summ else line)
    print("\n".join(rows) if rows else f"{PROG}: no endpoints match", file=sys.stdout if rows else sys.stderr)
    for err in errors:
        print(f"{PROG}: skipped {err}", file=sys.stderr)
    return 0 if rows else 1


def template_match(template: str, path: str) -> bool:
    parts = re.split(r"(\{[^}]+\})", template)
    rx = "".join("[^/]+" if p.startswith("{") else re.escape(p) for p in parts)
    return re.fullmatch(rx, path) is not None


def resolve_refs(node, spec: dict, depth: int = 0):
    if depth > 6:
        return node
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            target = spec
            for key in ref[2:].split("/"):
                target = target.get(key, {}) if isinstance(target, dict) else {}
            return resolve_refs(target, spec, depth + 1)
        return {k: resolve_refs(v, spec, depth + 1) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve_refs(v, spec, depth + 1) for v in node]
    return node


def cmd_describe(args: list[str]) -> int:
    if len(args) != 2:
        raise Fail(2, "usage: bh api describe METHOD PATH")
    method, path = args[0].lower(), args[1].split("?", 1)[0]
    if method not in METHODS:
        raise Fail(2, f"method must be one of {', '.join(METHODS)}")
    spec = load_spec(api_of(path))
    hits = [(p, op) for m, p, op in operations(spec) if m == method and (p == path or template_match(p, path))]
    if not hits:
        raise Fail(1, f"no {method.upper()} {path} in the {api_of(path)} spec; try: bh api endpoints '{path.strip('/').split('/')[-1]}'")
    hits.sort(key=lambda h: h[0] != path)
    tpl, op = hits[0]
    out = {"method": method.upper(), "path": tpl, "summary": summary_of(op)}
    if op.get("description") and op.get("description") != out["summary"]:
        out["description"] = op["description"].strip()
    if op.get("parameters"):
        out["parameters"] = [
            {"name": p.get("name"), "in": p.get("in"), "required": bool(p.get("required")),
             "schema": resolve_refs(p.get("schema", {}), spec)}
            for p in resolve_refs(op["parameters"], spec)
        ]
    body = (op.get("requestBody") or {}).get("content", {}).get("application/json")
    if body:
        out["body"] = resolve_refs(body.get("schema", {}), spec)
    responses = {}
    for status, resp in (op.get("responses") or {}).items():
        schema = ((resp or {}).get("content", {}).get("application/json") or {}).get("schema")
        responses[status] = resolve_refs(schema, spec) if schema else (resp or {}).get("description", "")
    if responses:
        out["responses"] = responses
    print(json.dumps(out, indent=2))
    return 0


# ── calls ────────────────────────────────────────────────────────────────

def parse_pairs(pairs: list[str]) -> list[tuple[str, object, bool]]:
    """key=value (string) or key:=json. Returns (key, value, is_json)."""
    out = []
    for pair in pairs:
        m = re.match(r"^([^=:]+)(:?=)(.*)$", pair, re.S)
        if not m:
            raise Fail(2, f"expected key=value or key:=json, got {pair!r}")
        key, op, value = m.groups()
        if op == ":=":
            try:
                out.append((key, json.loads(value), True))
            except ValueError:
                raise Fail(2, f"{key}:= is not valid JSON") from None
        else:
            out.append((key, value, False))
    return out


def read_json_arg(value: str) -> bytes:
    if value == "-":
        text = sys.stdin.read()
    elif value.startswith("@"):
        try:
            text = Path(value[1:]).read_text()
        except OSError as err:
            raise Fail(2, f"--json {value}: {err.strerror}") from None
    else:
        text = value
    try:
        json.loads(text)
    except ValueError:
        raise Fail(2, "--json is not valid JSON") from None
    return text.encode()


def cmd_call(method: str, args: list[str]) -> int:
    path, pairs, body, raw = None, [], None, False
    while args:
        a = args.pop(0)
        if a == "--json":
            if not args:
                raise Fail(2, "--json needs a value, @file or -")
            body = read_json_arg(args.pop(0))
        elif a.startswith("--json="):
            body = read_json_arg(a.split("=", 1)[1])
        elif a == "--raw":
            raw = True
        elif path is None:
            path = a
        else:
            pairs.append(a)
    if not path or not path.startswith("/"):
        raise Fail(2, f"usage: bh api {method} PATH [key=value ...]  (PATH starts with /)")
    if any(seg in ("..", ".") for seg in path.split("?", 1)[0].split("/")):
        raise Fail(2, "path may not contain . or .. segments")
    parsed = parse_pairs(pairs)
    query = []
    if method in ("get", "delete"):
        for key, value, is_json in parsed:
            query.append((key, json.dumps(value) if is_json and not isinstance(value, str) else str(value)))
    elif body is None and parsed:
        body = json.dumps({k: v for k, v, _ in parsed}).encode()
    if query:
        path += ("&" if "?" in path else "?") + urllib.parse.urlencode(query)
    if body is None and method in ("post", "put", "patch"):
        body = b"{}"
    status, data, ctype = request(method, wire_path(path), body)
    text = data.decode(errors="replace")
    if not 200 <= status < 300:
        print(f"{PROG}: {method.upper()} {path} -> HTTP {status}", file=sys.stderr)
        if text:
            print(text[:4000], file=sys.stderr)
        return 1
    if raw or "json" not in ctype:
        if not sys.stdout.isatty():  # a picture or other file must arrive byte for byte
            sys.stdout.buffer.write(data)
            return 0
        sys.stdout.write(text)
        if text and not text.endswith("\n"):
            sys.stdout.write("\n")
        return 0
    try:
        parsed_body = json.loads(text) if text else None
    except ValueError:
        sys.stdout.write(text)
        return 0
    print(json.dumps(parsed_body, indent=2 if sys.stdout.isatty() else None))
    return 0


def usage() -> str:
    return (__doc__ or "").strip()


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0 if argv else 2
    cmd, rest = argv[0].lower(), argv[1:]
    if "-h" in rest or "--help" in rest:
        print(usage())
        return 0
    try:
        if cmd in ("endpoints", "ls"):
            return cmd_endpoints(rest)
        if cmd == "describe":
            return cmd_describe(rest)
        if cmd in METHODS:
            return cmd_call(cmd, rest)
        raise Fail(2, f"unknown command {argv[0]!r}; see bh api --help")
    except Fail as err:
        print(f"{PROG}: {err}", file=sys.stderr)
        return err.code
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
