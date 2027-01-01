"""TASK-2430: fixed host-key action — validation, argv and remote scripts."""
from __future__ import annotations

import base64
import os
import struct
import subprocess

import pytest

from llm_bawt.ops import host_key as hk


def _blob(seed: bytes = b"a") -> str:
    name = b"ssh-ed25519"
    raw = len(name).to_bytes(4, "big") + name + (32).to_bytes(4, "big") + (seed * 32)[:32]
    return base64.b64encode(raw).decode()


def _p384() -> str:
    parts = (b"ecdsa-sha2-nistp384", b"nistp384", b"\x04" + b"p" * 96)
    return base64.b64encode(b"".join(len(p).to_bytes(4, "big") + p for p in parts)).decode()


ALG = "ecdsa-sha2-nistp384"
BLOB = _p384()
OTHER = _blob(b"b")
OLD = _blob(b"o")
KEY = f"{ALG} {BLOB} bridge@bots"


def _target(**over):
    target = {"host_id": 1, "host": "box.example", "port": 22, "login_user": "deploy",
              "key_fingerprint": hk.fingerprint(BLOB), "known_host_keys": [f"ssh-ed25519 {OTHER}"]}
    target.update(over)
    return target


def _run(op: str, home, blobs=(BLOB,)) -> str:
    script = hk.remote_command(op, ALG, *blobs)
    env = {"HOME": str(home), "PATH": os.environ["PATH"], "LC_ALL": "C"}
    proc = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_spec_is_closed():
    assert hk.validate_spec({"action": "host_key", "op": "verify", "key_container": "bridge"})
    for bad in ({"action": "host_key", "op": "exec", "key_container": "b"},
                {"action": "host_key", "op": "add", "key_container": "b", "target_host": "x"},
                {"action": "host_key", "op": "add", "key_container": "-x"}):
        with pytest.raises(ValueError):
            hk.validate_spec(bad)


@pytest.mark.parametrize("host", ["-oProxyCommand=x", "a b", "a;b", "", "x" * 254, "a..b"])
def test_host_rejects_unsafe(host):
    with pytest.raises(ValueError):
        hk.validate_host(host)


def test_host_accepts_names_and_ips():
    for host in ("box", "box.lan.example", "10.0.0.5", "fe80::1"):
        assert hk.validate_host(host) == host


def test_target_rejects_bad_user_and_keys():
    with pytest.raises(ValueError):
        hk.validate_target(_target(login_user="Root;x"))
    with pytest.raises(ValueError):
        hk.validate_target(_target(known_host_keys=["ssh-ed25519 x; rm"]))
    with pytest.raises(ValueError):
        hk.validate_target({**_target(), "command": "id"})


def test_public_key_parsing_ignores_comment_and_checks_blob():
    assert hk.parse_public_key(KEY + "\n") == (ALG, BLOB)
    assert hk.parse_public_key(f"{ALG} {BLOB}") == (ALG, BLOB)
    # A multi-word comment (as ssh-keygen -C "agents@host TASK-1" writes) is fine.
    assert hk.parse_public_key(f"{ALG} {BLOB} agents@host TASK-1\n") == (ALG, BLOB)
    with pytest.raises(ValueError):
        hk.parse_public_key(f"{ALG} {BLOB} evil'quote")
    with pytest.raises(ValueError):
        hk.parse_public_key(f"{ALG} {BLOB} two  spaces")
    rsa_named = base64.b64encode(b"\x00\x00\x00\x07ssh-rsa" + b"\x00" * 40).decode()
    with pytest.raises(ValueError):
        hk.parse_public_key(f"ssh-ed25519 {rsa_named[:68]}", "ssh-ed25519")
    with pytest.raises(ValueError):  # the previous key is read only where it is asked for
        hk.parse_public_key(f"ssh-ed25519 {OLD}")
    assert hk.parse_public_key(f"ssh-ed25519 {OLD} bots", "ssh-ed25519") == ("ssh-ed25519", OLD)


def test_argv_forces_identity_and_strict_pinned_trust():
    argv = hk.ssh_argv(_target(), "remove", "cmd", "/tmp/j")
    joined = " ".join(argv)
    assert argv[:4] == ["timeout", "-k", "5", "45"]
    for opt in ("-F none", "IdentitiesOnly=yes", "IdentityAgent=none", "ControlPath=none",
                "PasswordAuthentication=no", "StrictHostKeyChecking=yes", "GlobalKnownHostsFile=none",
                "UserKnownHostsFile=/tmp/j/known_hosts"):
        assert opt in joined
    assert argv[-3:] == ["--", "box.example", "cmd"]


def test_no_login_without_pinned_host_key():
    # TASK-2520: no trust on first use; the operator confirms a scanned key.
    target = _target(known_host_keys=[])
    for op in ("verify", "add", "remove"):
        with pytest.raises(ValueError):
            hk.ssh_argv(target, op, "c", "/tmp/j")
    assert "StrictHostKeyChecking=yes" in hk.ssh_argv(_target(), "verify", "c", "/tmp/j")


def test_keyscan_argv_and_parse():
    argv = hk.keyscan_argv(_target(port=2222))
    assert argv[4:] == ["ssh-keyscan", "-T", "10", "-p", "2222", "-t", "rsa,ecdsa,ed25519", "--", "box.example"]
    out = f"# box.example:2222 SSH-2.0\n[box.example]:2222 ssh-ed25519 {OTHER}\nbad line\n"
    assert hk.parse_keyscan(out) == [f"ssh-ed25519 {OTHER}"]


def test_trust_files_pin_host_block():
    stem, known, conf = hk.trust_files(_target(port=2222))
    assert stem == "host-1"
    assert known == f"[box.example]:2222 ssh-ed25519 {OTHER}\n"
    for line in ("Host bawthub-host-1", "HostName box.example", "Port 2222", "User deploy", "IdentitiesOnly yes",
                 "StrictHostKeyChecking yes", f"UserKnownHostsFile {hk.TRUST_DIR}/host-1.known_hosts"):
        assert line in conf


def test_two_records_for_one_host_get_distinct_aliases():
    first = hk.trust_files(_target(port=2222))[2]
    second = hk.trust_files({**_target(port=22), "host_id": 2})[2]
    assert "Host bawthub-host-1" in first and "Host bawthub-host-2" in second


def test_install_trust_script_prepends_include_once(tmp_path):
    d = tmp_path / ".ssh" / "bawthub"
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "config").write_text("Host other\n    User x\n")
    for _ in range(2):
        proc = subprocess.run(["sh", "-c", hk._INSTALL_TRUST, "sh", str(d), "K\n", "host-1", "C\n"],
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0 and "HK_TRUST=installed" in proc.stdout, proc.stderr
    config = (tmp_path / ".ssh" / "config").read_text().splitlines()
    assert config == [f"Include {d}/*.conf", "Host other", "    User x"]
    assert (d / "host-1.known_hosts").read_text() == "K\n" and (d / "host-1.conf").read_text() == "C\n"
    proc = subprocess.run(["sh", "-c", hk._REMOVE_TRUST, "sh", str(d), "host-1"], capture_output=True, text=True)
    assert "HK_TRUST=removed" in proc.stdout and not list(d.iterdir())


def test_known_hosts_lines_use_port_form():
    assert hk.known_hosts_text(_target(port=2222)).startswith("[box.example]:2222 ssh-ed25519 ")
    assert hk.known_hosts_text(_target()).startswith("box.example ssh-ed25519 ")


def test_add_is_idempotent_and_preserves_other_keys(tmp_path):
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    (ssh / "authorized_keys").write_text(f"ssh-ed25519 {OTHER} someone\n")
    assert "HK_ADD=added" in _run("add", tmp_path)
    assert "HK_ADD=present" in _run("add", tmp_path)
    lines = (ssh / "authorized_keys").read_text().splitlines()
    assert lines[0] == f"ssh-ed25519 {OTHER} someone"
    assert sum(BLOB in line for line in lines) == 1
    assert oct((ssh / "authorized_keys").stat().st_mode & 0o777) == "0o600"


def test_add_creates_missing_ssh_dir(tmp_path):
    out = _run("add", tmp_path)
    assert "HK_DONE=add" in out
    assert BLOB in (tmp_path / ".ssh" / "authorized_keys").read_text()


def test_remove_matches_blob_across_comments_and_options(tmp_path):
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    keys = ssh / "authorized_keys"
    keys.write_text(f"{ALG} {BLOB} bridge@one\n"
                    f"ssh-ed25519 {OTHER} keep-me\n"
                    f'from="10.0.0.0/8" {ALG} {BLOB} another-comment\n'
                    f"# comment line {BLOB}x\n")
    keys.chmod(0o640)
    out = _run("remove", tmp_path)
    assert "HK_REMOVE=removed" in out and "HK_DONE=remove" in out
    text = keys.read_text()
    assert f" {BLOB} " not in text
    assert f"ssh-ed25519 {OTHER} keep-me" in text
    assert f"# comment line {BLOB}x" in text
    assert oct(keys.stat().st_mode & 0o777) == "0o640"
    assert BLOB in (ssh / "authorized_keys.bawthub-bak").read_text()


def test_remove_absent_file(tmp_path):
    assert "HK_REMOVE=absent" in _run("remove", tmp_path)


def test_verify_markers_are_closed_fields(tmp_path):
    fields = hk.verify_fields(hk.parse_markers(_run("verify", tmp_path)))
    assert set(fields) == {"user", "groups", "passwordless_sudo_probe", "docker"}


@pytest.mark.parametrize("code,stderr,reason", [
    (255, "deploy@h: Permission denied (publickey).", "key_refused"),
    (255, "Host key verification failed.", "host_key_mismatch"),
    (255, "ssh: Could not resolve hostname x", "dns_failed"),
    (255, "connect to host x port 22: Connection refused", "connection_refused"),
    (124, "", "timeout"),
    (255, "kex_exchange_identification: read: Connection reset", "ssh_failed"),
])
def test_failure_classification(code, stderr, reason):
    assert hk.classify_failure(code, stderr) == reason


class FakeApi:
    """Docker API stub: answers the key read and scripted ssh results."""

    def __init__(self, ssh_results, pubkey=KEY, old=None, trust="HK_TRUST=installed"):
        self.ssh_results = list(ssh_results)
        self.pubkey, self.old, self.trust = pubkey, old, trust
        self.identities = []
        self.calls = []
        self.side_effect_started = False
        self._next = None

    def request(self, method, path, *, body=None, raw=False, headers=None):
        self.calls.append((method, path, body))
        if path.endswith("/exec"):
            assert body["User"] == "bridge"  # the container's own user may be root
            argv = body["Cmd"]
            if argv[0] == "cat":
                key = self.old if argv[-1] == hk.OLD_KEY_PATH + ".pub" else self.pubkey
                self._next = (0, key, "") if key else (1, "", "No such file")
            elif argv[0] == "timeout":
                if "-i" in argv:
                    self.identities.append(argv[argv.index("-i") + 1].rsplit("_", 1)[1])
                self._next = self.ssh_results.pop(0)
            elif argv[:3] == ["sh", "-c", hk._INSTALL_TRUST]:
                self._next = (0, self.trust, "")
            else:
                self._next = (0, "", "")
            return {"Id": "e1"}
        if path.endswith("/start"):
            return b"".join(struct.pack(">BxxxI", stream, len(text)) + text.encode()
                            for stream, text in enumerate(self._next[1:], 1))
        if path.endswith("/json"):
            return {"ExitCode": self._next[0]}
        raise AssertionError(path)


def _snapshot(op, **target):
    return {"spec": {"action": "host_key", "op": op, "key_container": "bridge"},
            "execution": {"timeout_seconds": 150}, "host_key": _target(**target)}


def _run_worker(op, results, api=None, **target):
    api = api or FakeApi(results)
    receipt = {}
    out = hk.run_worker(api, _snapshot(op, **target), "job-1", receipt)
    return api, receipt, out


def test_worker_refuses_changed_bot_key():
    api = FakeApi([])
    snap = _snapshot("verify", key_fingerprint=hk.fingerprint(OTHER))
    with pytest.raises(hk.HostKeyFailed):
        hk.run_worker(api, snap, "j", {})
    assert not any(c[2] and c[2].get("Cmd", [""])[0] == "timeout" for c in api.calls)


def test_worker_verify_installs_bot_ssh_trust():
    api, receipt, _out = _run_worker("verify", [], FakeApi([(
        0, "HK_USER=deploy\nHK_GROUPS=deploy,docker\nHK_SUDO_N=0\nHK_DOCKER=1\nHK_DONE=verify\n", "")], trust=""))
    assert receipt["host_key"]["docker"] is True
    # No acknowledgement from the write: reported, not fatal.
    assert receipt["host_key"]["bot_ssh_config"] == "not_writable"
    assert any(c[2] and c[2].get("Cmd", [""])[:3] == ["sh", "-c", hk._INSTALL_TRUST] for c in api.calls)


def test_worker_scan_returns_fingerprints_without_login():
    api, receipt, out = _run_worker("scan", [(0, f"box.example ssh-ed25519 {OTHER}\n", "")], known_host_keys=[])
    scanned = receipt["host_key"]["scanned_host_keys"]
    assert scanned == [{"key": f"ssh-ed25519 {OTHER}", "fingerprint": hk.fingerprint(OTHER)}]
    assert out.startswith("host keys scanned: ") and api.side_effect_started is False
    assert not any(c[2] and "ssh" in c[2].get("Cmd", []) for c in api.calls)


def test_execute_action_creates_missing_lock_root(tmp_path, monkeypatch):
    from llm_bawt.ops import worker
    monkeypatch.setattr(hk, "run_worker", lambda *a, **k: "ok")
    lock_root = tmp_path / "fresh-volume" / ".target-locks"
    out = worker.execute_action(None, _snapshot("scan", known_host_keys=[]), "job-1",
                                lock_root=lock_root, receipt={})
    assert out == "ok" and lock_root.is_dir()


def test_worker_scan_without_keys_fails():
    with pytest.raises(hk.HostKeyFailed):
        _run_worker("scan", [(1, "", "connect to host box.example port 22: Connection refused")])


def test_worker_remove_requires_ack_and_corroborates():
    _api, receipt, _ = _run_worker("remove", [(0, "HK_REMOVE=removed\nHK_DONE=remove\n", ""),
                                              (255, "", "Permission denied (publickey).")])
    assert receipt["host_key"]["corroboration"] == "login_refused"


def test_worker_remove_network_drop_is_unknown_not_success():
    with pytest.raises(hk.HostKeyUnknown):
        _run_worker("remove", [(255, "", "Connection reset by peer")])


def test_worker_remove_refused_key_before_script_is_unknown():
    with pytest.raises(hk.HostKeyUnknown):
        _run_worker("remove", [(255, "", "Permission denied (publickey).")])


def test_worker_remove_still_logging_in_fails():
    with pytest.raises(hk.HostKeyFailed):
        _run_worker("remove", [(0, "HK_REMOVE=removed\nHK_DONE=remove\n", ""),
                               (0, "HK_USER=deploy\nHK_DONE=verify\n", "")])


def test_worker_add_timeout_is_unknown():
    with pytest.raises(hk.HostKeyUnknown):
        _run_worker("add", [(124, "", "")])


# --- Codex implementation review cmwlnc39b01750mqwyr3lcub9 ---

def test_add_after_final_line_without_newline_makes_a_real_entry(tmp_path):
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    keys = ssh / "authorized_keys"
    keys.write_text(f"ssh-ed25519 {OTHER} existing-owner")  # no trailing newline
    assert "HK_ADD=added" in _run("add", tmp_path)
    lines = keys.read_text().splitlines()
    assert lines == [f"ssh-ed25519 {OTHER} existing-owner", f"{ALG} {BLOB} bawthub-bots"]


def test_blob_in_another_keys_comment_is_not_a_match(tmp_path):
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    keys = ssh / "authorized_keys"
    owner = f"ssh-ed25519 {OTHER} owner copied-key {BLOB}"
    keys.write_text(owner + "\n" + f"# {BLOB}\n")
    assert "HK_ADD=added" in _run("add", tmp_path)
    assert "HK_REMOVE=removed" in _run("remove", tmp_path)
    assert keys.read_text().splitlines() == [owner, f"# {BLOB}"]


def test_quoted_options_with_spaces_still_find_the_key(tmp_path):
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    keys = ssh / "authorized_keys"
    keys.write_text(f'command="echo a b",no-pty {ALG} {BLOB} x\n  {ALG} {BLOB} indented\n')
    assert "HK_ADD=present" in _run("add", tmp_path)
    _run("remove", tmp_path)
    assert BLOB not in keys.read_text()


def test_worker_remove_inconclusive_corroboration_is_unknown():
    with pytest.raises(hk.HostKeyUnknown):
        _run_worker("remove", [(0, "HK_REMOVE=removed\nHK_DONE=remove\n", ""), (124, "", "")])


def test_approval_text_names_frozen_destination_and_key():
    text = hk.approval_text({"action": "host_key", "op": "remove", "key_container": "b"}, _target(port=2222), None)
    assert "deploy@box.example:2222" in text and hk.fingerprint(BLOB) in text and "pinned host key" in text
    scan = hk.approval_text({"action": "host_key", "op": "scan", "key_container": "b"},
                            _target(known_host_keys=[]), "Scan?")
    assert scan.startswith("Scan?") and "box.example:22" in scan and "No login" in scan


def test_catalog_approval_keeps_frozen_host_key_details():
    from llm_bawt.ops.approval_prompt import approval_text

    snapshot = _snapshot("remove", port=2222)
    snapshot["operation"] = {"approval_prompt_prefix": "Remove this bot key?"}
    text = approval_text(snapshot)
    assert text.startswith("Remove this bot key?")
    assert "deploy@box.example:2222" in text
    assert hk.fingerprint(BLOB) in text and "pinned host key" in text
    assert "other keys kept" in text


def test_host_key_ops_pass_the_self_target_guard():
    # TASK-2520: host-key jobs name no container; the guard must not refuse them.
    from llm_bawt.ops.self_target import self_target
    snapshot = {"spec": {"action": hk.ACTION}, "resolved_args": {"host_id": 1}}
    assert self_target(snapshot, own=lambda: object(), inspect=lambda _: pytest.fail("no target")) is None


# --- TASK-5097: replacing an installation's previous key ---

REFUSED = (255, "", "Permission denied (publickey).")
LOGGED_IN = (0, "HK_USER=deploy\nHK_DONE=verify\n", "")
ADDED = (0, "HK_ADD=added\nHK_DONE=add\n", "")
PRESENT = (0, "HK_ADD=present\nHK_DONE=add\n", "")
REMOVED = (0, "HK_REMOVE=removed\nHK_DONE=remove\n", "")
OFF = (255, "", "connect to host box.example port 22: No route to host")


def _old_api(*results, **kw):
    return FakeApi(results, old=f"ssh-ed25519 {OLD} bots", **kw)


def _trust_written(api):
    return any(c[2] and c[2].get("Cmd", [""])[:3] == ["sh", "-c", hk._INSTALL_TRUST] for c in api.calls)


def test_check_says_when_only_the_old_key_signs_in():
    api, receipt = _old_api(REFUSED, LOGGED_IN), {}
    with pytest.raises(hk.HostKeyFailed, match="old_key_in_use"):
        hk.run_worker(api, _snapshot("verify"), "j", receipt)
    assert api.identities == ["ecdsa", "ed25519"] and not _trust_written(api)


def test_add_replaces_the_old_key_after_the_new_one_signs_in():
    api, receipt, _ = _run_worker("add", [], _old_api(REFUSED, ADDED, LOGGED_IN, REMOVED))
    assert api.identities == ["ecdsa", "ed25519", "ecdsa", "ecdsa"]
    assert receipt["host_key"]["old_key"] == "removed" and _trust_written(api)
    last = [c[2]["Cmd"] for c in api.calls if c[2] and "-i" in c[2].get("Cmd", [])][-1][-1]
    assert OLD in last and BLOB not in last


def test_add_finishes_a_replacement_that_was_interrupted():
    api, receipt, _ = _run_worker("add", [], _old_api(PRESENT, REMOVED))
    assert api.identities == ["ecdsa", "ecdsa"] and receipt["host_key"]["old_key"] == "removed"


def test_add_keeps_the_old_key_when_the_new_login_fails():
    api, receipt = _old_api(REFUSED, ADDED, REFUSED), {}
    with pytest.raises(hk.HostKeyFailed, match="new_key_login_failed"):
        hk.run_worker(api, _snapshot("add"), "j", receipt)
    assert receipt["host_key"]["old_key"] == "in_use" and not _trust_written(api)
    assert not api.ssh_results  # no remove was attempted


def test_add_changes_nothing_on_a_computer_that_is_off():
    api = _old_api(OFF)
    with pytest.raises(hk.HostKeyUnknown):
        hk.run_worker(api, _snapshot("add"), "j", {})
    assert api.identities == ["ecdsa"] and not _trust_written(api)


def test_add_keeps_the_old_key_when_the_bots_settings_cannot_change():
    api, receipt, _ = _run_worker("add", [], _old_api(REFUSED, ADDED, LOGGED_IN, trust=""))
    assert receipt["host_key"]["old_key"] == "kept" and not api.ssh_results


def test_remove_takes_both_keys_and_checks_both_logins(tmp_path):
    api, receipt, _ = _run_worker("remove", [], _old_api(REFUSED, REMOVED, REFUSED, REFUSED))
    assert api.identities == ["ecdsa", "ed25519", "ecdsa", "ed25519"]
    assert receipt["host_key"]["corroboration"] == "login_refused"
    (tmp_path / ".ssh").mkdir()
    keys = tmp_path / ".ssh" / "authorized_keys"
    keys.write_text(f"# mine\n\nssh-ed25519 {OLD} a\nssh-ed25519 {OTHER} b\n{ALG} {BLOB} c\n")
    assert "HK_REMOVE=removed" in _run("remove", tmp_path, (BLOB, OLD))
    assert keys.read_text() == f"# mine\n\nssh-ed25519 {OTHER} b\n"


def test_remove_also_takes_an_old_entry_that_add_could_not():
    _, receipt, _ = _run_worker("add", [], _old_api(REFUSED, ADDED, LOGGED_IN, OFF))
    assert receipt["host_key"]["old_key"] == "kept"
    api, _, _ = _run_worker("remove", [], _old_api(REMOVED, REFUSED, REFUSED))
    assert any(OLD in str(call) for call in api.calls)


def test_remove_fails_while_the_old_key_still_signs_in():
    with pytest.raises(hk.HostKeyFailed, match="still logs in"):
        _run_worker("remove", [], _old_api(REMOVED, REFUSED, LOGGED_IN))
