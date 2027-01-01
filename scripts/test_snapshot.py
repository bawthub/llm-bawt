"""Gate exactly BASE + patches in a throwaway git worktree (TASK-1137).

A checkout can carry uncommitted work, so ``make test-all`` there tests a mix.
This runs the same Make suite in a detached
worktree that holds only BASE plus the given patches, writes a receipt, and
removes the worktree on every exit path, including failure and interrupt.

    make test-snapshot BASE=<sha> PATCHES="/abs/approved.patch /abs/mutant.patch"
    make test-snapshot BASE=<sha> SUITE=target NODES="tests/test_x.py"

Run it on the test host (echo), never inside a bridge container. It reads the
canonical repository only: its working tree, index, HEAD, branches and stash
are never written. Git writes the snapshot's ``.git/worktrees/<id>`` metadata
and any new blob objects, and the metadata is removed with the worktree.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Iterator

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "llm-bawt-test-snapshot"
DEFAULT_LOCK_WAIT_S = 2700  # long enough for another suite to finish
STOP_GRACE_S = (30.0, 10.0)  # SIGINT → SIGTERM → SIGKILL
RUN_RETENTION_S = 14 * 24 * 3600
# A patch touching these changes the runner that judges it; the receipt says so.
RUNNER_FILES = ("Makefile", "pyproject.toml", "uv.lock", "scripts/test_suite.py",
                "scripts/test_snapshot.py", "scripts/general_use_contract.py",
                "general-use-baseline.json", "tests/conftest.py")
# gate = lint, then test-all, at exactly REV, recorded as the SHIP receipt (TASK-1457).
# The repeated stress step is an optional diagnostic (make test-stress), not part of it.
SUITE_TARGETS = {"offline": "test-all", "target": "test-target", "gate": "test-all",
                 "sweep": "test-sweep"}
LOCK_WAIT_ENV = "LLM_BAWT_TEST_LOCK_WAIT_SECONDS"
# Never inherit a caller's Make or git context into the snapshot.
SCRUBBED_ENV = ("MAKEFLAGS", "MAKELEVEL", "MFLAGS", "MAKEOVERRIDES", "GIT_DIR",
                "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_PREFIX")
EXIT_PASSED, EXIT_FAILED, EXIT_REFUSED, EXIT_INTERRUPTED = 0, 1, 2, 130
SUMMARY_RE = re.compile(r"\b\d+ (?:passed|failed|errors?|skipped|deselected)\b.* in [\d.]+s")
RUNNER_RE = re.compile(r"^(?:Offline coverage|Target selection|Test runner lock|Test runner|Stress):")


class Refused(Exception):
    """A precondition failed before any test ran."""


class Interrupted(BaseException):
    """SIGTERM or SIGHUP; handled like Ctrl-C so cleanup always runs."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in SCRUBBED_ENV}
    # Read-only git commands must not refresh (rewrite) the canonical index.
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env.update(extra)
    return env


class Git:
    def __init__(self, cwd: Path, env: dict[str, str] | None = None) -> None:
        self.cwd = cwd
        self.env = env or clean_env()

    def run(self, *args: str, check: bool = True, env: dict[str, str] | None = None,
            input: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
        result = subprocess.run(["git", *args], cwd=self.cwd, env=env or self.env,
                                capture_output=True, input=input)
        if check and result.returncode:
            raise Refused(f"git {' '.join(args)} failed ({result.returncode}): "
                          f"{result.stderr.decode(errors='replace').strip()}")
        return result

    def out(self, *args: str, **kwargs: Any) -> str:
        return self.run(*args, **kwargs).stdout.decode().strip()


# ── Receipt ────────────────────────────────────────────────────────────────


@dataclass
class PatchRecord:
    source: str
    saved_as: str
    sha256: str


@dataclass
class Receipt:
    run_id: str
    repo: str
    status: str = "error"
    exit_code: int = EXIT_FAILED
    mode: str = "base"
    author: str | None = None
    base: str | None = None
    canonical_head: str | None = None
    patches: list[PatchRecord] = field(default_factory=list)
    diff_sha256: str | None = None
    diff_sha256_short: str | None = None
    files: list[str] = field(default_factory=list)
    runner_touched: list[str] = field(default_factory=list)
    suite: str = "offline"
    nodes: list[str] = field(default_factory=list)
    suite_exit: int | None = None
    runner: list[str] = field(default_factory=list)
    summaries: list[str] = field(default_factory=list)
    error: str | None = None
    log: str | None = None
    receipt: str | None = None
    worktree: str | None = None
    started_at: str = field(default_factory=lambda: dt.datetime.now(dt.UTC).isoformat())
    duration_s: float | None = None

    def write(self, path: Path) -> None:
        self.receipt = str(path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2) + "\n")
        tmp.replace(path)

    def summary(self) -> str:
        lines = [f"Snapshot receipt: {self.status.upper()} (exit {self.exit_code})",
                 f"  run:     {self.run_id}",
                 f"  base:    {self.base}  mode={self.mode}"
                 + (f" author={self.author}" if self.author else "")]
        for patch in self.patches:
            lines.append(f"  patch:   sha256:{patch.sha256[:16]}  {patch.saved_as}")
        if self.diff_sha256:
            lines.append(f"  diff:    sha256:{self.diff_sha256_short}  "
                         f"(git diff {self.base[:12] if self.base else '?'}; {len(self.files)} files)")
        if self.runner_touched:
            lines.append(f"  note:    the patch changes the test runner ({', '.join(self.runner_touched)}); "
                         "this gate ran the patched runner")
        lines += [f"  runner:  {line}" for line in self.runner]
        lines += [f"  pytest:  {line}" for line in self.summaries]
        if self.error:
            lines.append(f"  error:   {self.error}")
        lines += [f"  log:     {self.log}", f"  receipt: {self.receipt}"]
        return "\n".join(lines)


# ── Worktree lifecycle ─────────────────────────────────────────────────────


def process_start(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[19]


def owner_alive(owner: dict) -> bool:
    pid = owner.get("pid")
    return isinstance(pid, int) and process_start(pid) == owner.get("start")


def remove_worktree(repo: Path, worktree: Path) -> None:
    git = Git(repo)
    git.run("worktree", "remove", "--force", "--force", str(worktree), check=False)
    if worktree.exists():
        shutil.rmtree(worktree, ignore_errors=True)
    # Drop only this worktree's metadata; a global prune would also drop other
    # people's worktrees whose paths this host can't see.
    common = Path(git.out("rev-parse", "--path-format=absolute", "--git-common-dir"))
    meta_root = common / "worktrees"
    if meta_root.is_dir():
        for meta in meta_root.iterdir():
            gitdir = meta / "gitdir"
            try:
                points_at = Path(gitdir.read_text().strip()).parent.resolve()
            except OSError:
                continue
            if points_at == worktree.resolve():
                shutil.rmtree(meta, ignore_errors=True)


def sweep_stale(root: Path) -> list[str]:
    """Remove snapshots whose owning process is gone (e.g. killed with SIGKILL)."""
    swept = []
    wt_root = root / "wt"
    if not wt_root.is_dir():
        return swept
    for owner_file in wt_root.glob("*.owner.json"):
        try:
            owner = json.loads(owner_file.read_text())
        except (OSError, json.JSONDecodeError):
            owner = {}
        if owner_alive(owner):
            continue
        worktree = wt_root / owner_file.name.removesuffix(".owner.json")
        repo = Path(owner.get("repo") or REPO)
        if repo.is_dir():
            remove_worktree(repo, worktree)
        elif worktree.exists():
            shutil.rmtree(worktree, ignore_errors=True)
        owner_file.unlink(missing_ok=True)
        swept.append(worktree.name)
    return swept


def prune_old_runs(root: Path, now: float | None = None) -> None:
    runs = root / "runs"
    if not runs.is_dir():
        return
    cutoff = (now or time.time()) - RUN_RETENTION_S
    for run_dir in runs.iterdir():
        if run_dir.is_dir() and run_dir.stat().st_mtime < cutoff:
            shutil.rmtree(run_dir, ignore_errors=True)


@contextmanager
def snapshot_worktree(repo: Path, root: Path, run_id: str, base: str) -> Iterator[Path]:
    wt_root = root / "wt"
    wt_root.mkdir(parents=True, exist_ok=True)
    worktree = wt_root / run_id
    owner_file = wt_root / f"{run_id}.owner.json"
    # Atomic, so a concurrent sweep never reads a half-written owner as dead.
    partial = owner_file.with_suffix(".partial")
    partial.write_text(json.dumps({"pid": os.getpid(), "start": process_start(os.getpid()),
                                   "repo": str(repo), "worktree": str(worktree)}))
    partial.replace(owner_file)
    try:
        # --no-checkout skips the post-checkout hook's off-canonical warning;
        # --lock keeps any concurrent `git worktree prune` away from it.
        Git(repo).run("worktree", "add", "--detach", "--no-checkout", "--lock",
                      "--reason", f"test-snapshot pid {os.getpid()}", str(worktree), base)
        Git(worktree).run("read-tree", "--reset", "-u", "HEAD")
        yield worktree
    finally:
        with signals_blocked():
            remove_worktree(repo, worktree)
            owner_file.unlink(missing_ok=True)


@contextmanager
def signals_blocked() -> Iterator[None]:
    blocked = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


# ── Patches ────────────────────────────────────────────────────────────────


def pin_patches(sources: list[Path], run_dir: Path) -> list[PatchRecord]:
    records = []
    for number, source in enumerate(sources, 1):
        data = source.read_bytes()
        if not data.strip():
            raise Refused(f"patch {source} is empty")
        saved = run_dir / f"{number:02d}-{source.name}"
        if saved != source:
            saved.write_bytes(data)
        records.append(PatchRecord(source=str(source), saved_as=str(saved), sha256=sha256(data)))
    return records


# ── Suite ──────────────────────────────────────────────────────────────────


def suite_command(suite: str, nodes: list[str]) -> list[str]:
    command = ["make", "--no-print-directory", SUITE_TARGETS[suite]]
    if suite == "gate":
        command.insert(-1, "lint")  # first: an error stops make before the long suite
    if suite == "target":
        command.append("NODES=" + " ".join(nodes))
    return command


def run_suite(command: list[str], cwd: Path, log_path: Path, lock_wait: int,
              receipt: Receipt, stop_grace: tuple[float, float] = STOP_GRACE_S) -> int:
    env = clean_env(**{LOCK_WAIT_ENV: str(lock_wait)})
    echo = True
    with log_path.open("wb") as log:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, b""):
                log.write(line)
                log.flush()
                text = line.decode(errors="replace").rstrip()
                if RUNNER_RE.match(text):
                    receipt.runner.append(text)
                elif SUMMARY_RE.search(text):
                    receipt.summaries.append(text.strip("= "))
                if echo:
                    try:
                        sys.stdout.buffer.write(line)
                        sys.stdout.flush()
                    except (BrokenPipeError, OSError):
                        echo = False  # caller went away; finish the run and the receipt
            code = proc.wait()
        except BaseException:
            # A second Ctrl-C must not abort the escalation and orphan a suite that
            # still holds the runner lock; it is delivered once the group is gone.
            with signals_blocked():
                stop_group(proc, stop_grace)
            raise
        # A finished suite must not leave a descendant behind (it could hold the
        # runner lock's inherited fd). Nothing to do in the normal case.
        if group_alive(proc.pid):
            with signals_blocked():
                stop_group(proc, stop_grace)
        return code


def group_alive(pgid: int) -> bool:
    """True while any non-zombie process is still in the process group."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # killpg also succeeds for zombies awaiting reaping; only live members count.
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return True
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(fields) > 2 and fields[2] == str(pgid) and fields[0] not in ("Z", "X"):
            return True
    return False


def _wait_group_gone(proc: subprocess.Popen, pgid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while True:
        proc.poll()  # reap the leader so it never lingers as a zombie
        if not group_alive(pgid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def stop_group(proc: subprocess.Popen, grace: tuple[float, float] = STOP_GRACE_S) -> None:
    """Stop the suite's whole process group, not just its leader: SIGINT first so
    pytest runs its teardown (e.g. private PostgreSQL), then SIGTERM, then SIGKILL,
    each to the group, until no live member is left. A descendant that ignores the
    soft signals is killed even after the leader has exited. Bounded: at most
    grace[0] + grace[1] + 5 seconds. (A descendant that left the group with setsid
    is out of reach by design; nothing in the suite does that.)"""
    pgid = proc.pid
    for sig, wait in ((signal.SIGINT, grace[0]), (signal.SIGTERM, grace[1]), (signal.SIGKILL, 5.0)):
        if not group_alive(pgid):
            break
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        if _wait_group_gone(proc, pgid, wait):
            break
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass


# ── Main ───────────────────────────────────────────────────────────────────


def in_container() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--patch", action="append", default=[], help="repeatable; applied in order")
    parser.add_argument("--author", default="", help="bot id, recorded in the receipt")
    parser.add_argument("--suite", choices=sorted(SUITE_TARGETS), default="offline")
    parser.add_argument("--node", action="append", default=[], help="repeatable; suite=target")
    parser.add_argument("--receipt-for", metavar="REV",
                        help="print the newest gate receipt for REV and exit (0 only if it PASSED)")
    parser.add_argument("--lock-wait", type=int, default=DEFAULT_LOCK_WAIT_S)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--allow-container", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--suite-command", help=argparse.SUPPRESS)  # tests: JSON argv
    parser.add_argument("--stop-grace", default=",".join(str(s) for s in STOP_GRACE_S),
                        help=argparse.SUPPRESS)  # tests: "SIGINT_s,SIGTERM_s"
    args = parser.parse_args(argv)
    try:
        sigint_s, sigterm_s = (float(part) for part in args.stop_grace.split(","))
    except ValueError:
        parser.error("--stop-grace must be two numbers, e.g. 30,10")
    args.stop_grace = (sigint_s, sigterm_s)
    args.patch = [p for p in args.patch if p]
    args.node = [n for n in args.node if n]
    args.author = args.author.strip().lower()
    return args


def check_args(args: argparse.Namespace) -> None:
    if args.suite == "target" and not args.node:
        raise Refused("SUITE=target requires NODES")
    if args.node and args.suite != "target":
        raise Refused("NODES requires SUITE=target")
    if not 0 <= args.lock_wait <= 24 * 3600:
        raise Refused("LOCK_WAIT must be 0-86400 seconds")
    if in_container() and not args.allow_container:
        raise Refused("run on the test host (ssh echo), never inside a bridge container")


def execute(args: argparse.Namespace, receipt: Receipt, run_dir: Path) -> int:
    check_args(args)
    repo, root = args.repo, args.root
    git = Git(repo)
    receipt.base = git.out("rev-parse", "--verify", f"{args.base}^{{commit}}")
    receipt.canonical_head = git.out("rev-parse", "HEAD")
    receipt.suite, receipt.nodes, receipt.author = args.suite, args.node, args.author or None
    swept = sweep_stale(root)
    if swept:
        print(f"Snapshot: removed {len(swept)} stale snapshot(s): {', '.join(swept)}", flush=True)
    prune_old_runs(root)

    sources: list[Path] = []
    if args.patch:
        receipt.mode = "patches"
        sources = [Path(p).expanduser().resolve() for p in args.patch]
        missing = [str(p) for p in sources if not p.is_file()]
        if missing:
            raise Refused(f"patch file(s) not found: {', '.join(missing)}")
    receipt.patches = pin_patches(sources, run_dir)

    with snapshot_worktree(repo, root, receipt.run_id, receipt.base) as worktree:
        receipt.worktree = str(worktree)
        snap = Git(worktree)
        for patch in receipt.patches:
            applied = snap.run("apply", "--index", patch.saved_as, check=False)
            if applied.returncode:
                receipt.status = "apply_failed"
                receipt.error = (f"{Path(patch.saved_as).name} does not apply on "
                                 f"{receipt.base[:12]}: {applied.stderr.decode(errors='replace').strip()}")
                return EXIT_FAILED
        diff = snap.run("diff", "--cached", "--no-color", "--no-ext-diff", receipt.base).stdout
        receipt.diff_sha256 = sha256(diff)
        receipt.diff_sha256_short = receipt.diff_sha256[:16]
        receipt.files = snap.out("diff", "--cached", "--name-status", receipt.base).splitlines()
        changed = set(snap.out("diff", "--cached", "--name-only", receipt.base).splitlines())
        receipt.runner_touched = [path for path in RUNNER_FILES if path in changed]
        if snap.run("diff", "--quiet", check=False).returncode:
            raise RuntimeError("snapshot working tree differs from its index after apply")
        command = (json.loads(args.suite_command) if args.suite_command
                   else suite_command(args.suite, args.node))
        print(f"Snapshot: {receipt.base[:12]} + {len(receipt.patches)} patch(es), "
              f"diff sha256:{receipt.diff_sha256_short}; running {' '.join(command)}", flush=True)
        receipt.suite_exit = run_suite(command, worktree, Path(receipt.log or run_dir / "test.log"),
                                       args.lock_wait, receipt, args.stop_grace)
    if receipt.suite_exit == 0:
        receipt.status = "passed"
        return EXIT_PASSED
    receipt.status = "failed"
    receipt.error = f"suite exited {receipt.suite_exit}"
    return EXIT_FAILED


def find_gate_receipt(root: Path, sha: str) -> dict[str, Any] | None:
    """Newest gate run at exactly ``sha`` with no patches (a PATCHES trial tests
    other bytes, so it doesn't count)."""
    newest: dict[str, Any] | None = None
    for path in (root / "runs").glob("*/receipt.json"):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if data.get("suite") != "gate" or data.get("mode") != "base" or data.get("base") != sha:
            continue
        if newest is None or data.get("started_at", "") > newest.get("started_at", ""):
            newest = data
    return newest


def show_gate_receipt(args: argparse.Namespace) -> int:
    git = Git(args.repo)
    try:
        sha = git.out("rev-parse", "--verify", f"{args.receipt_for}^{{commit}}")
    except Refused as exc:
        print(f"Gate receipt: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    data = find_gate_receipt(args.root, sha)
    if data is None:
        print(f"Gate receipt: none for {sha} under {args.root / 'runs'}; "
              f"run make gate REV={sha} AUTHOR=<bot> on the test host", file=sys.stderr)
        return EXIT_REFUSED
    known = {item.name for item in fields(Receipt)}
    receipt = Receipt(**{key: value for key, value in data.items() if key in known})
    receipt.patches = [PatchRecord(**patch) for patch in data.get("patches", [])]
    print(receipt.summary())
    return EXIT_PASSED if receipt.status == "passed" else EXIT_FAILED


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.repo = args.repo.resolve()
    args.root = args.root.resolve()
    if args.receipt_for:
        return show_gate_receipt(args)
    if args.root == args.repo or args.repo in args.root.parents:
        print(f"Snapshot refused: root {args.root} must be outside the repository", file=sys.stderr)
        return EXIT_REFUSED
    started = time.monotonic()
    tag = re.sub(r"[^a-z0-9-]", "", args.author)[:24] or "anon"
    run_id = f"{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%SZ}-{tag}-{secrets.token_hex(3)}"
    run_dir = args.root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    receipt = Receipt(run_id=run_id, repo=str(args.repo), log=str(run_dir / "test.log"))
    receipt_path = run_dir / "receipt.json"
    print(f"Snapshot: run {run_id}; receipt will be {receipt_path}", flush=True)

    def interrupt(signum: int, _frame: object) -> None:
        raise Interrupted(signal.Signals(signum).name)

    # Own SIGINT even if the parent ignored it (background jobs); keep a nohup'd SIGHUP ignored.
    handlers = {signal.SIGINT: signal.default_int_handler, signal.SIGTERM: interrupt}
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        handlers[signal.SIGHUP] = interrupt
    previous = {sig: signal.signal(sig, handler) for sig, handler in handlers.items()}
    try:
        receipt.exit_code = execute(args, receipt, run_dir)
    except Refused as exc:
        receipt.status, receipt.exit_code, receipt.error = "refused", EXIT_REFUSED, str(exc)
    except (KeyboardInterrupt, Interrupted) as exc:
        receipt.status, receipt.exit_code = "interrupted", EXIT_INTERRUPTED
        receipt.error = f"interrupted ({exc or 'SIGINT'})"
    except Exception as exc:  # noqa: BLE001 - every failure must still produce a receipt
        receipt.status, receipt.exit_code, receipt.error = "error", EXIT_FAILED, repr(exc)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        receipt.duration_s = round(time.monotonic() - started, 1)
        with signals_blocked():
            receipt.write(receipt_path)
    try:
        print(receipt.summary(), flush=True)
    except (BrokenPipeError, OSError):
        pass
    return receipt.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
