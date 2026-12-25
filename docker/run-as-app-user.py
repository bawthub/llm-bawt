"""Image entrypoint: hand the data folders to a normal user, then run as it.

The container starts as root only for this script. It picks the user, makes
that user the owner of files an earlier root container left in the data
folders, and replaces itself with the command under ``setpriv``: no root, no
capabilities, no way to regain either.

The user is ``LLM_BAWT_UID`` (and ``LLM_BAWT_GID``) when set, else the owner
of the first mounted data folder that isn't root's, else 1000, the uid of the
published agent-bridge image.

What it changes on disk:

* Only files owned by root get a new owner. Contents, modes and files that
  belong to anyone else stay as they are, so a second start changes nothing
  and an older image that runs as root can still use the same folders.
* A share that maps root to an anonymous user (NFS ``root_squash``) refuses
  that change. There, what the root container wrote as the anonymous user and
  everyone could already read becomes writable by everyone too, so a running
  install keeps its uploads. Private files stay private.

``--token-exports`` (the app): it writes token files for containers that run
as other users, and giving a file away needs CAP_CHOWN. The app keeps that one
capability and takes the folders its export settings name.

STANDARD LIBRARY ONLY: runs under ``python3 -I`` in every image that uses it.
"""

import errno
import os
import re
import stat
import sys
import tempfile

DEFAULT_UID = 1000
NOBODY = 65534
CONFIG_DIR = "/root/.config/llm-bawt"
#: Every folder the images' processes write, in the order that decides the user.
DATA_DIRS = (
    CONFIG_DIR, "/app/.logs", "/app/storage", "/app/models", "/root/.cache/huggingface",
    "/root/.cache/llm-bawt/models", "/var/lib/llm-bawt/media", "/var/lib/bawthub/skill-sources",
    "/models", "/app/.run",
)
#: The home directory and the parents Docker creates for the mounts below it.
HOME_DIRS = ("/root", "/root/.config", "/root/.cache", "/root/.cache/llm-bawt")
_ID = re.compile(r"[1-9][0-9]{0,9}")


def log(message):
    print(f"[entrypoint] {message}", file=sys.stderr, flush=True)


def configured_id(environ, name):
    raw = (environ.get(name) or "").strip()
    if not raw:
        return None
    if not _ID.fullmatch(raw) or int(raw) > 2**32 - 2:
        raise SystemExit(f"[entrypoint] {name} must be a user or group number above 0, not {raw!r}")
    return int(raw)


def choose_user(environ, data_dirs):
    """``(uid, gid)`` to run as."""
    uid, gid = configured_id(environ, "LLM_BAWT_UID"), configured_id(environ, "LLM_BAWT_GID")
    if uid is None:
        for path in data_dirs:
            try:
                info = os.stat(path)
            except OSError:
                continue
            if info.st_uid not in (0, NOBODY):
                uid = info.st_uid
                gid = gid or info.st_gid or None
                break
    uid = uid or DEFAULT_UID
    return uid, gid or uid


def root_is_unprivileged(path="/proc/self/uid_map"):
    """True in a user namespace (rootless Docker, userns-remap): container root
    already is an ordinary host user, and the host's folders show as root's."""
    try:
        with open(path) as handle:
            return handle.read().split() != ["0", "0", "4294967295"]
    except OSError:
        return False


def export_dirs(environ):
    """The folders the app's token export settings name."""
    paths = [os.path.dirname(value) for name, value in environ.items() if name.endswith("_EXPORT_FILE")]
    paths += [value for name, value in environ.items() if name.endswith("_EXPORT_DIR")]
    for entry in (environ.get("LLM_BAWT_API_KEY_EXPORTS") or "").split(","):
        paths.append(entry.partition("=")[2].split(":")[0])
    paths = {os.path.normpath(path.strip()) for path in paths if path.strip().startswith("/")}
    # The vault token's host copy goes into the config folder, which is data.
    return sorted(path for path in paths if path not in DATA_DIRS and path != "/")


def _entries(top, problems):
    """``(name, dir_fd, lstat)`` for ``top`` and everything below it. Never
    follows a symlink; what can't be read is added to ``problems``."""
    try:
        yield top, None, os.lstat(top)
        for _root, dirs, files, dir_fd in os.fwalk(top, follow_symlinks=False, onerror=problems.append):
            for name in dirs + files:
                try:
                    info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                except OSError as exc:
                    problems.append(exc)
                    continue
                yield name, dir_fd, info
    except OSError as exc:
        problems.append(exc)


def take_root_files(top, uid, gid, problems):
    """Give root's files under ``top`` to the user; the number changed."""
    changed = 0
    for name, dir_fd, info in _entries(top, problems):
        if info.st_uid != 0:
            continue
        try:
            os.chown(name, uid, gid if info.st_gid == 0 else -1, dir_fd=dir_fd, follow_symlinks=False)
            changed += 1
        except OSError as exc:
            problems.append(exc)
    return changed


def anonymous_owner(top):
    """The uid a share gives root's files (``root_squash``), else None."""
    try:
        with tempfile.TemporaryFile(dir=top) as probe:
            owner = os.fstat(probe.fileno()).st_uid
    except OSError:
        return None
    return owner or None


def open_to_all(top, owner, problems):
    """Let everyone write what the anonymous ``owner`` holds under ``top`` and
    everyone can already read."""
    changed = 0
    for name, dir_fd, info in _entries(top, problems):
        folder = stat.S_ISDIR(info.st_mode)
        if info.st_uid != owner or not (folder or stat.S_ISREG(info.st_mode)) or not info.st_mode & stat.S_IROTH:
            continue
        mode = stat.S_IMODE(info.st_mode) | (0o007 if folder else 0o006)
        if mode == stat.S_IMODE(info.st_mode):
            continue
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
            try:
                os.fchmod(fd, mode)
            finally:
                os.close(fd)
            changed += 1
        except OSError as exc:
            problems.append(exc)
    return changed


def writable_by(info, uid, gid):
    bits = 6 if info.st_uid == uid else 3 if info.st_gid == gid else 0
    return (info.st_mode >> bits) & 0o3 == 0o3


def prepare(uid, gid, data_dirs, *, home_dirs=HOME_DIRS, exports=()):
    """Make every folder usable by the user. Never fails the start: a folder
    that stays closed is named with the command that opens it."""
    changed = 0
    for path in home_dirs:
        try:
            os.chown(path, uid, gid)
        except OSError:
            pass
    for path in exports:
        changed += take_root_files(path, uid, gid, [])
        try:  # replacing a token file needs the folder itself
            os.chown(path, uid, gid)
        except OSError:
            pass
    for path in data_dirs:
        problems = []
        changed += take_root_files(path, uid, gid, problems)
        owner = anonymous_owner(path)
        if owner not in (None, uid):
            opened = open_to_all(path, owner, problems)
            if opened:
                log(f"{path} is on a share that maps root to user {owner}: opened {opened} entries to all "
                    f"users. To close it again, run on the file server: chown -R {uid}:{gid} <the folder>")
        # Gone while being read, and read-only mounts, are nothing to act on.
        problems = [exc for exc in problems if exc.errno not in (errno.ENOENT, errno.EROFS)]
        if problems:
            log(f"WARNING: {len(problems)} entries under {path} could not be checked or handed over "
                f"(last: {problems[-1]}). The next start tries them again")
    for path in (*data_dirs, *exports):
        try:
            info = os.stat(path)
        except OSError:
            continue
        if not writable_by(info, uid, gid):
            instead = f", or set LLM_BAWT_UID={info.st_uid}" if info.st_uid else ""
            log(f"WARNING: user {uid} can't write {path} (owner {info.st_uid}). On the host, run "
                f"chown -R {uid}:{gid} on the folder mounted there{instead}")
    return changed


def name_user(uid, gid, passwd="/etc/passwd"):
    """Give the uid a passwd entry; ssh and Python's getpass refuse without one."""
    try:
        with open(passwd, "r+") as handle:
            if not any(line.split(":")[2:3] == [str(uid)] for line in handle):
                handle.write(f"llm-bawt:x:{uid}:{gid}::/root:/bin/sh\n")
    except OSError:
        pass  # a read-only container


def drop_command(uid, gid, command, *, keep_chown):
    caps = "-all,+chown" if keep_chown else "-all"
    return ["setpriv", f"--reuid={uid}", f"--regid={gid}", "--clear-groups", "--no-new-privs",
            f"--inh-caps={caps}", f"--ambient-caps={caps}", f"--bounding-set={caps}", "--", *command]


def main(argv, environ):
    token_exports = argv[:1] == ["--token-exports"]
    command = argv[1:] if token_exports else argv
    if not command:
        raise SystemExit("[entrypoint] no command given")
    # The build's own uv cache belongs to root and is large; use a fresh one.
    environ.setdefault("UV_CACHE_DIR", "/tmp/uv-cache")
    named = configured_id(environ, "LLM_BAWT_UID") is not None
    if os.geteuid() != 0 or (root_is_unprivileged() and not named):
        os.execvpe(command[0], command, environ)
    uid, gid = choose_user(environ, DATA_DIRS)
    data_dirs = [path for path in DATA_DIRS if os.path.isdir(path)]
    changed = prepare(uid, gid, data_dirs, exports=export_dirs(environ) if token_exports else ())
    name_user(uid, gid)
    log(f"running as {uid}:{gid}" + (f"; took over {changed} files root owned" if changed else ""))
    command = drop_command(uid, gid, command, keep_chown=token_exports)
    os.execvpe(command[0], command, environ)


if __name__ == "__main__":
    main(sys.argv[1:], os.environ)
