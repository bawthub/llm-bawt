"""Register the installing host for the bots at install time (TASK-2895).

The installer runs on the host itself, so it reads the host's SSH keys from
``/etc/ssh`` (no trust-on-first-use) and authorizes the bridge key on the
installing user, who holds Docker. This helper records that destination in the
host-access registry with the keys pinned, hands back the managed ssh files the
bridge needs, and after the installer's own login check records the result, so
bots see a verified host in their inventory from their first conversation.

    python -m llm_bawt.ops.host_access_local register   < {"label","host","port","login_user","host_keys"}
    python -m llm_bawt.ops.host_access_local verified --host-id N
    python -m llm_bawt.ops.host_access_local failed --host-id N --reason connection_refused
"""
from __future__ import annotations

import argparse
import json
import sys

from sqlmodel import Session, select

from . import host_access, host_key
from .host_access import HostAccessError, OpsHostAccess

REASONS = ("new_key_login_failed", "timeout", "host_key_mismatch", "key_refused", "dns_failed", "connection_refused",
           "unreachable", "ssh_failed")


def register(engine, fields: dict, *, actor: str = "installer") -> dict:
    """Upsert the record by label with the given host keys pinned; returns ssh trust files."""
    keys = list(dict.fromkeys(fields.get("host_keys") or []))
    try:
        host_key.validate_host_keys(keys)
    except ValueError as exc:
        raise HostAccessError(str(exc)) from exc
    if not keys:
        raise HostAccessError("no host keys to pin")
    destination = {k: fields[k] for k in ("label", "host", "port", "login_user") if k in fields}
    with Session(engine) as session:
        row = session.exec(select(OpsHostAccess).where(OpsHostAccess.label == destination.get("label"))).first()
        host_id = row.id if row else None
    if host_id is None:
        host_id = host_access.create_host(engine, destination, actor=actor)["id"]
    else:
        host_access.update_host(engine, host_id, destination)
    with Session(engine) as session:
        row = session.get(OpsHostAccess, host_id)
        if json.loads(row.known_host_keys_json) != keys:
            row.known_host_keys_json = json.dumps(keys)
            row.status, row.passwordless_sudo = "trusted", None
            row.updated_at = host_access._utcnow()
            session.add(row)
            session.commit()
            session.refresh(row)
        target = {"host_id": row.id, "host": row.host, "port": row.port, "login_user": row.login_user,
                  "known_host_keys": keys}
    stem, known, conf = host_key.trust_files(target)
    return {"host_id": target["host_id"], "alias": host_key.ssh_alias(target), "trust_dir": host_key.TRUST_DIR,
            "stem": stem, "known_hosts": known, "conf": conf, "install_script": host_key._INSTALL_TRUST}


def record_check(engine, host_id: int, *, ok: bool, reason: str | None = None) -> dict:
    """Record the installer's login check the way a verify job's settle would."""
    with Session(engine) as session:
        row = session.get(OpsHostAccess, host_id)
        if row is None:
            raise KeyError(host_id)
        if ok:
            result = {"op": "verify", "host_id": host_id, "login_ok": True, "bot_ssh_config": "installed",
                      "checked_by": "installer"}
            row.status = "verified"
        else:
            result = {"state": "failed", "error": f"login check failed: {reason if reason in REASONS else 'ssh_failed'}"}
            if key := host_access.login_key(row):
                result["login_key_fingerprint"] = key
            row.status = "login_failed"
        row.last_op, row.last_job_id = "verify", None
        row.last_result_json = json.dumps(result, sort_keys=True)
        row.last_checked_at = row.updated_at = host_access._utcnow()
        session.add(row)
        session.commit()
        session.refresh(row)
        return row.to_api()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    ok = sub.add_parser("verified")
    ok.add_argument("--host-id", type=int, required=True)
    bad = sub.add_parser("failed")
    bad.add_argument("--host-id", type=int, required=True)
    bad.add_argument("--reason", default="ssh_failed")
    args = parser.parse_args(argv)

    from ..utils.config import Config
    from .store import OpsStore

    store = OpsStore(Config())
    if store.engine is None:
        print("ops store unavailable", file=sys.stderr)
        return 2
    try:
        if args.cmd == "register":
            out = register(store.engine, json.load(sys.stdin))
        else:
            out = record_check(store.engine, args.host_id, ok=args.cmd == "verified", reason=getattr(args, "reason", None))
    except (HostAccessError, KeyError, ValueError) as exc:
        print(f"host access: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
