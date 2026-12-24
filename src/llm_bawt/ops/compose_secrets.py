"""Move bootstrap secrets into the root-only Compose secrets volume (TASK-2386).
STANDARD LIBRARY ONLY.

The renderer (``compose_render``) reads bootstrap secrets from the Docker
volume ``llm-bawt-compose-secrets``, one Compose env file per name. Only the
Docker daemon (and so only the ops worker) can write it. This action fills it
from the files the values live in today, without any value leaving Docker:

* ``write``: a sealed helper from the immutable worker image reads each
  declared source (the Compose project's ``.env``, or the master key file),
  first copies those source files byte-for-byte into the root-only recovery
  volume, then publishes ``<NAME>.env`` atomically (mode 0400), reads each one
  back through the same parser and compares.
* ``purge_recovery``: after acceptance, delete every recovery copy.

The helper has no network, a read-only root, every capability dropped except
``DAC_READ_SEARCH`` (the key file is the operator's 0600 file) and binds only
the named source files (read-only, refused by Docker if absent) and the two
volumes. Its output and every error carry names and lengths, never a value.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import sys
import time
from urllib.parse import quote, urlencode

ACTION = "compose_secrets_write"
WORKER_CAPABILITY_LABEL = "llm-bawt.ops.compose-secrets-write"
SECRETS_VOLUME = "llm-bawt-compose-secrets"  # == compose_render.COMPOSE_SECRETS_VOLUME
RECOVERY_VOLUME = "llm-bawt-env-recovery"
# == compose_render.COMPOSE_SECRET_NAMES (kept literal: this file also runs alone
# inside the helper, where no sibling module is importable).
SECRET_NAMES = frozenset({"LLM_BAWT_SECRET_KEY", "LLM_BAWT_POSTGRES_PASSWORD", "POSTGRES_PASSWORD", "DATABASE_URL",
                          "LLM_BAWT_REDIS_PASSWORD", "LLM_BAWT_REDIS_URL"})
# TASK-2842: secrets a container reads only as /run/secrets/NAME (a raw file
# bound from this volume), never as a renderer --env-file input.
FILE_ONLY_NAMES = frozenset({"ANTHROPIC_API_KEY", "LOCAL_ANTHROPIC_API_KEY", "LLM_BAWT_REDDIT_CLIENT_SECRET",
                             "LLM_BAWT_TALK_PROVISIONER_TOKEN", "HF_TOKEN"})
# "published": the value already in this volume as NAME.env (TASK-2842: lets a
# host whose .env no longer holds it still get the raw NAME file).
SOURCE_KINDS = frozenset({"project_env", "key_file", "published"})
# TASK-2890: the master key; a write that publishes it carries one stored
# ciphertext (or null: no records yet) bound at approval as master_key_check.
MASTER_KEY = "LLM_BAWT_SECRET_KEY"
_TOKEN = re.compile(r"[A-Za-z0-9_=-]{1,8192}")
MODES = frozenset({"write", "purge_recovery"})
IN_PROJECT_ENV = "/in/project.env"
IN_KEY_FILE = "/in/secret.key"
OUT_DIR = "/out"
RECOVERY_DIR = "/recovery"
OUTPUT_LIMIT = 8192
_PROJECT = "com.docker.compose.project"
_WORKING_DIR = "com.docker.compose.project.working_dir"
_SAFE_PATH = re.compile(r"/[A-Za-z0-9._/-]{1,255}")
_PROJECT_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_KEY_FILE_SUFFIX = "/.config/llm-bawt/secret.key"
# A value the helper can carry with no ambiguity: unquoted in the source
# without whitespace, quotes, ``#``, ``$`` or backslashes (Compose reads those
# literally), or single-quoted (literal in Compose) without a single quote.
_PLAIN = re.compile(r"[^\s'\"#$\\]+")
_LINE = re.compile(r"(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*=(.*)")


class SecretsError(RuntimeError):
    """Fixed code plus names; never a value."""

    outcome_known = True

    def __init__(self, code: str, names=()):
        self.code, self.names = code, sorted(set(names))
        super().__init__(code + (": " + ", ".join(self.names) if self.names else ""))


def _clean_path(value) -> bool:
    return (isinstance(value, str) and bool(_SAFE_PATH.fullmatch(value)) and os.path.normpath(value) == value
            and ".." not in value.split("/"))


def validate_spec(spec: dict) -> dict:
    if not isinstance(spec, dict) or spec.get("action") != ACTION or spec.get("mode") not in MODES:
        raise ValueError("compose_secrets_write requires action and mode (write or purge_recovery)")
    if spec["mode"] == "purge_recovery":
        if set(spec) != {"action", "mode"}:
            raise ValueError("purge_recovery takes no other fields")
        return spec
    allowed = {"action", "mode", "compose_project", "sources", "key_file"}
    if not {"action", "mode", "compose_project", "sources"} <= set(spec) <= allowed:
        raise ValueError("write requires compose_project and sources (and key_file for a key_file source)")
    if not isinstance(spec["compose_project"], str) or not _PROJECT_NAME.fullmatch(spec["compose_project"]):
        raise ValueError("compose_project is invalid")
    sources = spec["sources"]
    if (not isinstance(sources, dict) or not sources
            or not all(n in SECRET_NAMES | FILE_ONLY_NAMES and k in SOURCE_KINDS for n, k in sources.items())
            or any(k == "published" and n not in SECRET_NAMES for n, k in sources.items())):
        raise ValueError("sources must map compose secret names to project_env, key_file or published")
    kinds = list(sources.values())
    if kinds.count("key_file") > 1 or ("key_file" in kinds) != ("key_file" in spec):
        raise ValueError("key_file is required by, and only by, exactly one key_file source")
    if "key_file" in spec and not (_clean_path(spec["key_file"]) and spec["key_file"].endswith(_KEY_FILE_SUFFIX)):
        raise ValueError("key_file must be an absolute path ending in " + _KEY_FILE_SUFFIX)
    return spec


# ── helper side (runs inside the sealed container) ───────────────────────
def parse_env(text: str) -> dict[str, str | None]:
    """Compose env-file lines this helper can read unambiguously. A name whose
    value has any other shape maps to None, so it is refused, never guessed."""
    values: dict[str, str | None] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE.fullmatch(line)
        if not match:
            continue
        name, value = match.group(1), match.group(2).strip()
        if len(value) >= 3 and value[0] == value[-1] == "'" and "'" not in value[1:-1]:
            values[name] = value[1:-1]  # Compose reads single quotes literally
        elif _PLAIN.fullmatch(value) or value == "":
            values[name] = value
        else:
            values[name] = None
    return values


def _write_atomic(directory: str, name: str, data: bytes, mode: int = 0o400) -> None:
    tmp = os.path.join(directory, f".{name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp, mode)
    os.replace(tmp, os.path.join(directory, name))
    dfd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def collect(sources: dict, *, project_env: str = IN_PROJECT_ENV, key_file: str = IN_KEY_FILE,
            out_dir: str = OUT_DIR) -> dict[str, str]:
    env = None
    values = {}
    for name, kind in sorted(sources.items()):
        if kind == "published":
            try:
                with open(os.path.join(out_dir, f"{name}.env"), encoding="utf-8") as handle:
                    published = parse_env(handle.read())
            except FileNotFoundError:
                raise SecretsError("source_missing", [name]) from None
            if set(published) != {name} or not published[name]:
                raise SecretsError("source_missing", [name])
            values[name] = published[name]
        elif kind == "key_file":
            with open(key_file, encoding="ascii") as handle:
                value = handle.read().strip()
            values[name] = value if _PLAIN.fullmatch(value) else None
        else:
            if env is None:
                with open(project_env, encoding="utf-8") as handle:
                    env = parse_env(handle.read())
            blank = name not in env or env[name] == ""
            if blank and name not in FILE_ONLY_NAMES:
                raise SecretsError("source_missing", [name])
            # TASK-2842: an optional key still gets its (empty) file, so a
            # bind of it never makes the daemon create a directory there.
            values[name] = "" if blank else env[name]
    bad = [n for n, v in values.items() if v is None]
    if bad:
        raise SecretsError("source_unsupported", bad)
    return values


def key_opens(key: str, token: str) -> bool:
    """True when the Fernet ``key`` signed ``token`` (a stored ``enc:v1:`` body).

    Standard library only: Fernet's HMAC-SHA256 over the token, keyed by the
    first half of the key, proves the key would decrypt it."""
    try:
        raw_key = base64.urlsafe_b64decode(key.encode("ascii"))
        raw = base64.urlsafe_b64decode(token.encode("ascii"))
    except (ValueError, binascii.Error):
        return False
    if len(raw_key) != 32 or len(raw) < 1 + 8 + 16 + 16 + 32 or raw[0] != 0x80:
        return False
    return hmac.compare_digest(hmac.new(raw_key[:16], raw[:-32], hashlib.sha256).digest(), raw[-32:])


def helper_write(spec: dict, *, project_env: str = IN_PROJECT_ENV, key_file: str = IN_KEY_FILE,
                 out_dir: str = OUT_DIR, recovery_dir: str = RECOVERY_DIR, stamp: str | None = None,
                 master_key_check: str | None = None) -> dict:
    values = collect(spec["sources"], project_env=project_env, key_file=key_file, out_dir=out_dir)
    # TASK-2890: never publish a master key that can't open the stored records
    # (on Dec 6 a key file regenerated on Dec 2 replaced the working key).
    if (MASTER_KEY in values and master_key_check is not None
            and not key_opens(values[MASTER_KEY], master_key_check)):
        raise SecretsError("master_key_mismatch", [MASTER_KEY])
    # Recovery first: nothing is published until the originals are kept.
    stamp = stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    folder = f"{spec['compose_project']}-{stamp}"
    target = os.path.join(recovery_dir, folder)
    os.mkdir(target, 0o700)
    kinds = set(spec["sources"].values())
    if "project_env" in kinds:
        with open(project_env, "rb") as handle:
            _write_atomic(target, "project.env", handle.read())
    if "key_file" in kinds:
        with open(key_file, "rb") as handle:
            _write_atomic(target, "secret.key", handle.read())
    written = []
    for name, value in sorted(values.items()):
        if name in SECRET_NAMES:
            _write_atomic(out_dir, f"{name}.env", f"{name}='{value}'\n".encode())
            with open(os.path.join(out_dir, f"{name}.env"), encoding="utf-8") as handle:
                if parse_env(handle.read()) != {name: value}:
                    raise SecretsError("readback_mismatch", [name])
        # TASK-2842: the raw value services bind read-only at /run/secrets/NAME.
        # 0444 so non-root container users can read it; the volume directory
        # itself stays root-only on the host.
        _write_atomic(out_dir, name, value.encode(), 0o444)
        with open(os.path.join(out_dir, name), encoding="utf-8") as handle:
            if handle.read() != value:
                raise SecretsError("readback_mismatch", [name])
        written.append({"name": name, "length": len(value)})
    return {"written": written, "recovery": folder}


def helper_purge(*, recovery_dir: str = RECOVERY_DIR) -> dict:
    removed = 0
    for folder in sorted(os.listdir(recovery_dir)):
        path = os.path.join(recovery_dir, folder)
        if os.path.isdir(path) and not os.path.islink(path):
            for entry in os.listdir(path):
                os.unlink(os.path.join(path, entry))
            os.rmdir(path)
        else:
            os.unlink(path)
        removed += 1
    return {"purged": removed}


def needs_master_key_check(spec: dict) -> bool:
    return spec.get("mode") == "write" and MASTER_KEY in (spec.get("sources") or {})


def valid_master_key_check(value) -> bool:
    """None (no stored records) or one Fernet token body."""
    return value is None or (isinstance(value, str) and bool(_TOKEN.fullmatch(value)))


def main() -> int:
    spec = validate_spec(json.loads(sys.argv[1]))
    check = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
    if not valid_master_key_check(check) or (len(sys.argv) <= 2 and needs_master_key_check(spec)):
        print(json.dumps({"error": "master_key_check_missing", "names": [MASTER_KEY]}), flush=True)
        return 1
    try:
        result = helper_write(spec, master_key_check=check) if spec["mode"] == "write" else helper_purge()
    except SecretsError as exc:
        print(json.dumps({"error": exc.code, "names": exc.names}), flush=True)
        return 1
    except OSError as exc:  # the path names a fixed in-container location, never a value
        print(json.dumps({"error": "io_" + type(exc).__name__, "names": []}), flush=True)
        return 1
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


# ── worker side ───────────────────────────────────────────────────────────
def project_dir(api, project: str) -> str:
    """The checkout every running container of the Compose project agrees on."""
    rows = api.request("GET", "/containers/json?" + urlencode(
        {"filters": json.dumps({"label": [f"{_PROJECT}={project}"], "status": ["running"]})})) or []
    dirs = {(row.get("Labels") or {}).get(_WORKING_DIR) for row in rows} - {None, ""}
    if len(dirs) != 1:
        raise SecretsError("project_dir_unresolved")
    (found,) = dirs
    if not _clean_path(found) or found == "/":
        raise SecretsError("project_dir_unresolved")
    return found


def helper_body(spec: dict, image: str, job_id: str, directory: str | None, *,
                master_key_check: str | None = None) -> dict:
    cmd = [json.dumps(spec, sort_keys=True)]
    if needs_master_key_check(spec):
        cmd.append(json.dumps(master_key_check))
    mounts = [{"Type": "volume", "Source": RECOVERY_VOLUME, "Target": RECOVERY_DIR, "ReadOnly": False}]
    if spec["mode"] == "write":
        mounts.append({"Type": "volume", "Source": SECRETS_VOLUME, "Target": OUT_DIR, "ReadOnly": False})
        kinds = set(spec["sources"].values())
        # Type=bind refuses a missing source instead of creating a directory there.
        if "project_env" in kinds:
            mounts.append({"Type": "bind", "Source": f"{directory}/.env", "Target": IN_PROJECT_ENV,
                           "ReadOnly": True})
        if "key_file" in kinds:
            mounts.append({"Type": "bind", "Source": spec["key_file"], "Target": IN_KEY_FILE, "ReadOnly": True})
    if __package__:
        from .sealed_container import OPS_HELPER_LABEL, OPS_JOB_LABEL
    else:  # pragma: no cover - standalone worker image
        from sealed_container import OPS_HELPER_LABEL, OPS_JOB_LABEL
    return {
        "Image": image, "Entrypoint": ["python3", "-I", "/ops/compose_secrets.py"],
        "Cmd": cmd, "Env": [], "WorkingDir": "/",
        "AttachStdout": True, "AttachStderr": True, "Tty": False, "NetworkDisabled": True,
        "Labels": {OPS_JOB_LABEL: job_id, OPS_HELPER_LABEL: "1",
                   "com.docker.compose.project": "llm-bawt-ops-worker",
                   "com.docker.compose.service": "compose-secrets-helper"},
        "HostConfig": {
            "NetworkMode": "none", "Binds": [], "Mounts": mounts, "ReadonlyRootfs": True,
            "CapDrop": ["ALL"], "CapAdd": ["DAC_READ_SEARCH"] if spec["mode"] == "write" else [],
            "SecurityOpt": ["no-new-privileges:true"], "Privileged": False,
            "LogConfig": {"Type": "none", "Config": {}}, "RestartPolicy": {"Name": "no"},
            "Memory": 64 * 1024 * 1024, "PidsLimit": 16,
        },
    }


def run_worker(api, snapshot: dict, job_id: str, receipt: dict) -> str:
    if __package__:
        from .sealed_container import demux_streams
    else:  # pragma: no cover - standalone worker image
        from sealed_container import demux_streams
    spec = validate_spec(snapshot["spec"])
    if snapshot.get("resolved_args"):
        raise ValueError("compose_secrets_write accepts no caller arguments")
    image = snapshot["execution"]["worker_image"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}|[A-Za-z0-9._:/-]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("compose secrets helper requires the immutable worker image")
    check = snapshot.get("master_key_check")
    if needs_master_key_check(spec) and ("master_key_check" not in snapshot or not valid_master_key_check(check)):
        raise SecretsError("master_key_check_missing", [MASTER_KEY])
    directory = None
    if spec["mode"] == "write" and "project_env" in spec["sources"].values():
        directory = project_dir(api, spec["compose_project"])
        receipt["compose_secrets_project_dir"] = directory
    name = "llm-bawt-ops-secrets-" + hashlib.sha256(job_id.encode()).hexdigest()[:24]
    created = api.request("POST", "/containers/create?" + urlencode({"name": name}),
                          body=helper_body(spec, image, job_id, directory, master_key_check=check))["Id"]
    cid = quote(created, safe="")
    try:
        stream = api.attach_stream(created)
        try:
            api.side_effect_started = True
            api.request("POST", f"/containers/{cid}/start")
            raw = stream.read(OUTPUT_LIMIT + 1)
        finally:
            stream.close()
        status = api.request("POST", f"/containers/{cid}/wait").get("StatusCode")
        if len(raw) > OUTPUT_LIMIT:
            raise RuntimeError("compose secrets helper output exceeded limit")
        out, _err = demux_streams(raw)  # stderr is never echoed
        try:
            result = json.loads(out)
        except ValueError:
            raise RuntimeError("compose secrets helper returned invalid result") from None
        if not isinstance(result, dict):
            raise RuntimeError("compose secrets helper returned invalid result")
        receipt["compose_secrets"] = result
        if status != 0 or "error" in result:
            raise SecretsError(str(result.get("error") or "helper_failed"), result.get("names") or [])
        return "compose secrets " + spec["mode"] + ": " + json.dumps(result, sort_keys=True)
    finally:
        try:
            api.request("DELETE", f"/containers/{cid}?force=1&v=1")
        except (OSError, RuntimeError):
            receipt["compose_secrets_cleanup"] = {"removed": False, "container_id": created}


if __name__ == "__main__":  # pragma: no cover - helper image entrypoint
    sys.exit(main())
