"""docker/run-as-app-user.py: who the container runs as, and what it may change on disk."""

import errno
import json
import os
import re
import runpy
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
entry = runpy.run_path(str(ROOT / "docker/run-as-app-user.py"))


def _owned(monkeypatch, owners):
    """``os.stat`` reports ``owners`` (path -> (uid, gid)) for these paths."""
    real = os.stat

    def fake(path, **kwargs):
        if path in owners:
            return SimpleNamespace(st_uid=owners[path][0], st_gid=owners[path][1], st_mode=0o40755)
        return real(path, **kwargs)

    monkeypatch.setattr(os, "stat", fake)


@pytest.mark.parametrize(("environ", "owners", "expected"), [
    ({}, {"/a": (0, 0), "/b": (1001, 1002)}, (1001, 1002)),  # an earlier root container made /a
    ({}, {"/a": (0, 0), "/b": (65534, 65534)}, (1000, 1000)),  # nobody is not a person's folder
    ({"LLM_BAWT_UID": "1500"}, {"/a": (1001, 1001), "/b": (0, 0)}, (1500, 1500)),
    ({"LLM_BAWT_UID": "1500", "LLM_BAWT_GID": "100"}, {"/a": (1001, 1001), "/b": (0, 0)}, (1500, 100)),
    ({"LLM_BAWT_UID": ""}, {"/a": (1001, 0), "/b": (0, 0)}, (1001, 1001)),  # never the root group
])
def test_the_user_is_the_setting_or_the_data_owner(monkeypatch, environ, owners, expected):
    _owned(monkeypatch, owners)
    assert entry["choose_user"](environ, ["/a", "/b"]) == expected


@pytest.mark.parametrize("value", ["0", "root", "-1", "1000:1000", str(2**32 - 1)])
def test_root_or_a_name_is_refused(value):
    with pytest.raises(SystemExit):
        entry["configured_id"]({"LLM_BAWT_UID": value}, "LLM_BAWT_UID")


def test_only_roots_files_change_owner(monkeypatch):
    calls = []
    monkeypatch.setattr(os, "chown", lambda name, uid, gid, **kw: calls.append((name, uid, gid, kw["follow_symlinks"])))
    entries = [(name, None, SimpleNamespace(st_uid=uid, st_gid=gid)) for name, uid, gid in (
        ("roots", 0, 0), ("roots-in-a-group", 0, 44), ("users", 1001, 0), ("someone-elses", 999, 999))]
    monkeypatch.setitem(entry["take_root_files"].__globals__, "_entries", lambda top, problems: iter(entries))
    assert entry["take_root_files"]("/data", 1001, 1002, []) == 2
    assert calls == [("roots", 1001, 1002, False), ("roots-in-a-group", 1001, -1, False)]


def test_the_walk_never_leaves_the_folder(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "host-file").write_text("x")
    top = tmp_path / "data"
    (top / "sub").mkdir(parents=True)
    (top / "sub/file").write_text("x")
    (top / "link").symlink_to(outside)
    seen = {os.path.basename(name): stat.S_IFMT(info.st_mode) for name, _fd, info in entry["_entries"](str(top), [])}
    assert seen == {"data": stat.S_IFDIR, "sub": stat.S_IFDIR, "file": stat.S_IFREG, "link": stat.S_IFLNK}


def test_a_share_opens_public_entries_and_keeps_private_ones(tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("x")
    outside.chmod(0o644)
    top = tmp_path / "share"
    (top / "blobs").mkdir(parents=True)
    (top / "private").mkdir()
    (top / "blobs/photo").write_text("photo")
    (top / "token").write_text("secret")
    (top / "link").symlink_to(outside)
    for path, mode in ((top, 0o755), (top / "blobs", 0o755), (top / "private", 0o700),
                       (top / "blobs/photo", 0o644), (top / "token", 0o600)):
        path.chmod(mode)

    assert entry["open_to_all"](str(top), os.getuid(), []) == 3
    modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in (top, *top.rglob("*"))}
    assert modes == {"share": 0o757, "blobs": 0o757, "photo": 0o646, "private": 0o700, "token": 0o600, "link": 0o644}
    assert entry["open_to_all"](str(top), os.getuid(), []) == 0  # the next start changes nothing
    assert entry["open_to_all"](str(top), os.getuid() + 1, []) == 0  # someone else's files


def test_a_folder_that_stays_closed_is_named_with_its_fix(tmp_path, capsys):
    closed = tmp_path / "closed"
    closed.mkdir(mode=0o700)
    other = os.getuid() + 1
    entry["prepare"](other, other, [str(closed)], home_dirs=())
    err = capsys.readouterr().err
    assert f"can't write {closed}" in err and f"LLM_BAWT_UID={os.getuid()}" in err


def test_a_share_that_fails_mid_walk_is_reported_and_never_stops_the_start(tmp_path, monkeypatch, capsys):
    def broken(top, **kwargs):
        raise OSError(errno.EREMOTEIO, "Remote I/O error", top)
        yield

    monkeypatch.setattr(os, "fwalk", broken)
    entry["prepare"](os.getuid(), os.getgid(), [str(tmp_path)], home_dirs=())
    err = capsys.readouterr().err
    assert f"entries under {tmp_path} could not be checked" in err and "Remote I/O error" in err


def test_the_app_takes_every_folder_it_exports_tokens_to():
    text = (ROOT / "docker-compose.yml").read_text()
    environ = dict(re.findall(r"^      - ([A-Z0-9_]+_EXPORT_FILE)=(\S+)$", text, re.M))
    environ["LLM_BAWT_API_KEY_EXPORTS"] = "app=/run/keys/app,web=/run/keys/web:1001:1001"
    environ["LLM_BAWT_OPS_SECRETS_EXPORT_DIR"] = "/run/ops-secrets"
    dirs = entry["export_dirs"](environ)
    assert {"/run/keys/app", "/run/keys/web", "/run/ops-secrets", "/run/bawthub-service-token",
            "/run/llm-bawt-bridge-tokens", "/run/llm-bawt-crawl4ai-token"} == set(dirs)


def test_the_command_keeps_no_way_back_to_root():
    drop = entry["drop_command"]
    plain = drop(1001, 1002, ["python", "-m", "x"], keep_chown=False)
    assert plain[-4:] == ["--", "python", "-m", "x"]
    assert {"--reuid=1001", "--regid=1002", "--clear-groups", "--no-new-privs", "--bounding-set=-all"} <= set(plain)
    assert "--bounding-set=-all,+chown" in drop(1001, 1002, ["x"], keep_chown=True)


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "Dockerfile.app-cpu", "Dockerfile.embed-cpu"])
def test_every_image_starts_through_it(dockerfile):
    lines = (ROOT / dockerfile).read_text().splitlines()
    entrypoint = next(i for i, line in enumerate(lines) if line.startswith("ENTRYPOINT "))
    argv = json.loads(lines[entrypoint].removeprefix("ENTRYPOINT "))
    assert "/usr/local/libexec/run-as-app-user.py" in argv
    assert ("--token-exports" in argv) == (dockerfile == "Dockerfile.app-cpu")
    # ENTRYPOINT clears an earlier CMD.
    assert any(line.startswith("CMD ") for line in lines[entrypoint:])
