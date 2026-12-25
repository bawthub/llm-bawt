"""TASK-1218: per-turn Git snapshots attribute command-tool edits."""

from __future__ import annotations

import base64
import os
import subprocess
import time
from pathlib import Path

import pytest

from agent_bridge import turn_snapshots
from agent_bridge.turn_snapshots import (
    PROVENANCE,
    REF_PREFIX,
    MAX_BYTES_PER_SIDE,
    TurnSnapshotObserver,
    file_identity,
    referenced_paths,
)

ENV = {
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@x",
}


def git(cwd: Path, *args: str, env: dict | None = None) -> str:
    return subprocess.run(
        ("git", "-C", str(cwd), *args), check=True, capture_output=True, text=True,
        env={**os.environ, **ENV, **(env or {})},
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "dev" / "proj"
    root.mkdir(parents=True)
    git(root, "init", "-q", "-b", "main")
    (root / "a.txt").write_text("one\ntwo\n")
    (root / "b.txt").write_text("bee\n")
    (root / ".gitignore").write_text("ignored/\n")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "init")
    return root


def bash(observer: TurnSnapshotObserver, request: str, command: str, cwd: Path, bot: str = "nova") -> None:
    observer.observe_tool(request_id=request, bot_id=bot, tool_input={"command": command}, cwd=str(cwd))


def by_path(files: list[dict]) -> dict[str, dict]:
    return {Path(f["path"]).name: f for f in files}


def test_listed_same_size_edit_is_hashed_despite_matching_cached_stat(repo: Path) -> None:
    """TASK-2931: Git compares cached mtimes to the second. When status lists a
    same-size edit whose stat still matches the cached entry, the snapshot tree
    must hold the new content, not the cached blob."""
    git(repo, "config", "core.trustctime", "false")
    target = repo / "b.txt"
    past = target.stat().st_mtime_ns - 10_000_000_000
    os.utime(target, ns=(past, past))
    git(repo, "add", "b.txt")  # cache the past mtime in the index
    target.write_text("bea\n")
    os.utime(target, ns=(past, past))

    obs = TurnSnapshotObserver()
    state = obs._new_state(repo)
    assert state is not None
    tree = obs._write_tree(state, ["b.txt"])

    blob = git(repo, "rev-parse", f"{tree}:b.txt")
    assert git(repo, "cat-file", "-p", blob) == "bea"


def test_sed_after_relative_cd_is_observed(repo: Path) -> None:
    obs = TurnSnapshotObserver()
    dev = repo.parent
    bash(obs, "r1", "cd proj && sed -i s/one/ONE-EDIT/ a.txt", dev)
    # Change size so Git's stat cache detects the edit even within one clock tick.
    (repo / "a.txt").write_text("ONE-EDIT\ntwo\n")
    files, receipts = obs.finish("r1")
    assert [f["change_kind"] for f in files] == ["modified"]
    f = files[0]
    assert f["provenance"] == PROVENANCE
    assert f["path"] == str(repo / "a.txt") and f["absolute_path"] == f["path"]
    assert base64.b64decode(f["before_b64"]) == b"one\ntwo\n"
    assert base64.b64decode(f["after_b64"]) == b"ONE-EDIT\ntwo\n"
    assert (f["additions"], f["deletions"]) == (1, 1)
    assert receipts[0]["status"] == "observed"


def test_alias_mount_path_is_one_tree(repo: Path, tmp_path: Path) -> None:
    alias = tmp_path / "alias-dev"
    alias.symlink_to(repo.parent, target_is_directory=True)
    obs = TurnSnapshotObserver()
    bash(obs, "r1", f"ssh host 'sed -i s/bee/BEE-EDIT/ {alias}/proj/b.txt'", tmp_path)
    bash(obs, "r1", f"cat {repo}/b.txt", tmp_path)
    # Change size so Git's stat cache detects the edit even within one clock tick.
    (repo / "b.txt").write_text("BEE-EDIT\n")
    files, receipts = obs.finish("r1")
    assert len([r for r in receipts if "status" in r]) == 1
    assert [Path(f["path"]).name for f in files] == ["b.txt"]


def test_heredoc_untracked_file_and_formatter_multi_file(repo: Path) -> None:
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "cat > new.py <<'EOF'\nx=1\nEOF\nruff format .", repo)
    (repo / "new.py").write_text("x = 1\n")
    (repo / "a.txt").write_text("one\ntwo\nthree\n")
    (repo / "b.txt").unlink()
    (repo / "ignored").mkdir()
    (repo / "ignored" / "cache.bin").write_bytes(b"x")
    files, _ = obs.finish("r1")
    kinds = {name: f["change_kind"] for name, f in by_path(files).items()}
    assert kinds == {"new.py": "added", "a.txt": "modified", "b.txt": "deleted"}


def test_commit_during_turn_is_kept(repo: Path) -> None:
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "sed -i s/two/TWO/ a.txt && git commit -am x", repo)
    (repo / "a.txt").write_text("one\nTWO\n")
    git(repo, "commit", "-qam", "turn work", env={"GIT_AUTHOR_NAME": "nova", "GIT_AUTHOR_EMAIL": "nova@bots.x"})
    files, receipts = obs.finish("r1")
    assert [Path(f["path"]).name for f in files] == ["a.txt"]
    assert files[0]["git_head_sha"] == git(repo, "rev-parse", "HEAD")


def test_pulled_in_older_commits_are_not_attributed(repo: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", str(repo), str(other))
    (other / "b.txt").write_text("theirs\n")
    old = "2020-01-01T00:00:00Z"
    git(other, "commit", "-qam", "theirs", env={"GIT_COMMITTER_DATE": old, "GIT_AUTHOR_DATE": old})
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "bawt-wt sync proj TASK-1", repo)
    git(repo, "pull", "-q", "--ff-only", str(other), "main")
    files, receipts = obs.finish("r1")
    assert files == []
    assert receipts[0]["status"] == "unchanged"


def test_rebase_onto_other_work_credits_nothing(repo: Path) -> None:
    old = {"GIT_COMMITTER_DATE": "2020-01-01T00:00:00Z", "GIT_AUTHOR_DATE": "2020-01-01T00:00:00Z"}
    (repo / "a.txt").write_text("someone else's main work\n")
    git(repo, "commit", "-qam", "main", env=old)
    git(repo, "checkout", "-q", "-b", "side", "HEAD~1")
    (repo / "b.txt").write_text("side\n")
    git(repo, "commit", "-qam", "side", env=old)
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "bawt-wt sync proj TASK-1", repo)
    git(repo, "rebase", "-q", "main")
    files, receipts = obs.finish("r1")
    assert files == [] and receipts[0]["status"] == "unchanged"


NOVA = {"GIT_AUTHOR_NAME": "nova", "GIT_AUTHOR_EMAIL": "nova@bots.x"}


def others_branch(repo: Path) -> None:
    """``other`` is one fresh commit by someone else ahead of ``main``, which stays checked out."""
    git(repo, "checkout", "-q", "-b", "other")
    (repo / "b.txt").write_text("theirs\n")
    (repo / ".env").write_text("tracked by mistake\n")
    git(repo, "add", "-f", ".")
    git(repo, "commit", "-q", "-m", "theirs", env={"GIT_AUTHOR_NAME": "gavel", "GIT_AUTHOR_EMAIL": "gavel@bots.x"})
    git(repo, "checkout", "-q", "main")


def test_edits_after_a_branch_switch_are_kept_and_the_switch_is_not(repo: Path) -> None:
    """TASK-4136: a bot starts each task by switching its one workspace."""
    others_branch(repo)
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "bawt-wt start proj TASK-1", repo)
    git(repo, "checkout", "-q", "-b", "task", "other")
    (repo / "a.txt").write_text("one\nTWO\n")
    git(repo, "commit", "-qam", "mine", env=NOVA)
    (repo / "new.py").write_text("print()\n")
    files, receipts = obs.finish("r1")
    assert receipts[0]["status"] == "observed"
    assert {n: f["change_kind"] for n, f in by_path(files).items()} == {"a.txt": "modified", "new.py": "added"}
    assert base64.b64decode(by_path(files)["a.txt"]["before_b64"]) == b"one\ntwo\n"


def test_a_rebase_keeps_this_turns_commits_and_not_older_ones(repo: Path) -> None:
    others_branch(repo)
    (repo / "old.py").write_text("from an earlier turn\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "older", env={**NOVA, "GIT_AUTHOR_DATE": "2020-01-01T00:00:00Z"})
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "sed -i s/two/TWO/ a.txt && git commit -am x && git rebase other", repo)
    (repo / "a.txt").write_text("one\nTWO\n")
    git(repo, "commit", "-qam", "mine", env=NOVA)
    git(repo, "rebase", "-q", "other")
    files, _ = obs.finish("r1")
    assert list(by_path(files)) == ["a.txt"]


def test_work_already_there_before_a_move_is_left_out(repo: Path) -> None:
    others_branch(repo)
    (repo / "a.txt").write_text("unfinished\n")
    (repo / "notes.md").write_text("unfinished\n")
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "git checkout other && edit", repo)
    git(repo, "checkout", "-q", "other")
    (repo / "a.txt").write_text("unfinished, and more\n")  # whose part is whose can't be told
    (repo / "b.txt").write_text("mine\n")
    files, _ = obs.finish("r1")
    assert list(by_path(files)) == ["b.txt"]


def test_a_move_that_stopped_halfway_credits_nothing(repo: Path) -> None:
    others_branch(repo)
    (repo / "b.txt").write_text("clash\n")
    git(repo, "commit", "-qam", "clash", env=NOVA)
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "git rebase other", repo)
    with pytest.raises(subprocess.CalledProcessError):
        git(repo, "rebase", "-q", "other")
    files, receipts = obs.finish("r1")
    assert files == [] and receipts[0]["status"] == "ineligible_head_moved"


def test_worktree_created_mid_turn_has_no_false_edits(repo: Path) -> None:
    wt = repo.parent / ".wt-proj-nova-TASK-1"
    obs = TurnSnapshotObserver()
    bash(obs, "r1", f"git worktree add -q {wt} && cd {wt} && sed -i s/one/1/ a.txt", repo)
    git(repo, "worktree", "add", "-q", "-b", "task", str(wt))
    (wt / "a.txt").write_text("1\ntwo\n")
    files, receipts = obs.finish("r1")
    trees = {r["tree"]: r for r in receipts if "status" in r}
    assert trees[str(repo)]["status"] == "unchanged"
    assert [f["path"] for f in files] == [str(wt / "a.txt")]


def test_refs_survive_worktree_removal(repo: Path) -> None:
    wt = repo.parent / ".wt-proj-nova-TASK-2"
    git(repo, "worktree", "add", "-q", "-b", "t2", str(wt))
    obs = TurnSnapshotObserver()
    bash(obs, "r9", "sed -i s/bee/b/ b.txt", wt)
    (wt / "b.txt").write_text("b\n")
    obs.finish("r9")
    git(repo, "worktree", "remove", "--force", str(wt))
    refs = git(repo, "for-each-ref", "--format=%(refname)", REF_PREFIX).splitlines()
    start = next(r for r in refs if r.endswith("/start"))
    end = start[: -len("start")] + "end"
    assert "b.txt" in git(repo, "diff", "--name-only", start, end)


def test_overlapping_turns_on_one_tree_are_both_ineligible(repo: Path) -> None:
    a, b = TurnSnapshotObserver(), TurnSnapshotObserver()
    bash(a, "ra", "sed -i s/one/A/ a.txt", repo, bot="al")
    bash(b, "rb", "sed -i s/bee/B/ b.txt", repo, bot="byte")
    (repo / "a.txt").write_text("A\ntwo\n")
    (repo / "b.txt").write_text("B\n")
    files_b, receipts_b = b.finish("rb")
    files_a, receipts_a = a.finish("ra")
    assert files_a == files_b == []
    assert receipts_a[0]["status"] == receipts_b[0]["status"] == "ineligible_shared_tree_busy"
    # The registry is clean afterwards: a later solo turn is eligible again.
    c = TurnSnapshotObserver()
    bash(c, "rc", "sed -i s/two/2/ a.txt", repo)
    (repo / "a.txt").write_text("A\n2\n")
    files_c, _ = c.finish("rc")
    assert [Path(f["path"]).name for f in files_c] == ["a.txt"]


def test_large_file_changed_past_prefix_is_detected(repo: Path) -> None:
    big = repo / "big.txt"
    big.write_bytes(b"x" * (MAX_BYTES_PER_SIDE + 10))
    git(repo, "add", "big.txt")
    git(repo, "commit", "-qm", "big")
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "printf y >> big.txt", repo)
    with big.open("ab") as handle:
        handle.write(b"y")
    files, _ = obs.finish("r1")
    (f,) = files
    assert f["truncated"] is True and f["additions"] is None
    assert f["git_before_blob"] != f["git_after_blob"]


def test_real_index_and_head_are_untouched(repo: Path) -> None:
    (repo / "a.txt").write_text("staged\n")
    git(repo, "add", "a.txt")
    (repo / "b.txt").write_text("unstaged\n")
    (repo / "u.txt").write_text("untracked\n")
    index = (repo / ".git" / "index").read_bytes()
    head = (repo / ".git" / "HEAD").read_bytes()
    branch = git(repo, "rev-parse", "main")
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "true", repo)
    (repo / "u.txt").write_text("changed\n")
    files, _ = obs.finish("r1")
    assert [Path(f["path"]).name for f in files] == ["u.txt"]
    assert (repo / ".git" / "index").read_bytes() == index
    assert (repo / ".git" / "HEAD").read_bytes() == head
    assert git(repo, "rev-parse", "main") == branch
    assert git(repo, "status", "--porcelain") == "M  a.txt\n M b.txt\n?? u.txt"


def test_edit_tool_covered_paths_are_skipped(repo: Path) -> None:
    obs = TurnSnapshotObserver()
    obs.observe_tool(request_id="r1", bot_id="nova", tool_input={"file_path": str(repo / "a.txt")}, cwd=None)
    (repo / "a.txt").write_text("via edit\n")
    (repo / "b.txt").write_text("via sed\n")
    files, _ = obs.finish("r1", covered=[file_identity(repo / "a.txt")])
    assert [Path(f["path"]).name for f in files] == ["b.txt"]


def test_paths_outside_repos_and_discard() -> None:
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "echo hi > /tmp/x", Path("/"))
    obs.discard("r1")
    assert obs.finish("r1") == ([], [])


def test_referenced_paths_parses_command_text() -> None:
    found = referenced_paths({"command": "cd sub && sed -i x /abs/f.py; ssh h 'cat /home/u/dev/r/a'"}, "/base")
    assert {str(p) for p in found} >= {"/base", "/base/sub", "/abs/f.py", "/home/u/dev/r/a"}


def test_stale_registry_marker_is_ignored(repo: Path) -> None:
    registry = repo / ".git" / "bawt-turns"
    registry.mkdir()
    stale = registry / "dead.json"
    stale.write_text("{}")
    old = time.time() - 7 * 3600
    os.utime(stale, (old, old))
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "sed", repo)
    (repo / "a.txt").write_text("z\n")
    files, _ = obs.finish("r1")
    assert len(files) == 1 and not stale.exists()


def test_fresh_commits_by_another_author_are_not_attributed(repo: Path, tmp_path: Path) -> None:
    """Byte SF1: an integrator's rebased publish has fresh dates but isn't ours."""
    other = tmp_path / "other"
    git(tmp_path, "clone", "-q", str(repo), str(other))
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "cat a.txt", repo)
    (other / "b.txt").write_text("integrated\n")
    git(other, "commit", "-qam", "publish", env={"GIT_AUTHOR_NAME": "gavel", "GIT_AUTHOR_EMAIL": "gavel@bots.x"})
    git(repo, "pull", "-q", "--ff-only", str(other), "main")
    files, receipts = obs.finish("r1")
    assert files == [] and receipts[0]["status"] == "unchanged"


def test_refs_kept_only_for_observed_trees(repo: Path, tmp_path: Path) -> None:
    """Byte SF2: read-only references leave no refs behind."""
    quiet = tmp_path / "quiet"
    git(tmp_path, "clone", "-q", str(repo), str(quiet))
    obs = TurnSnapshotObserver()
    bash(obs, "r1", f"cat {quiet}/a.txt && sed -i s/one/1/ a.txt", repo)
    (repo / "a.txt").write_text("1\ntwo\n")
    obs.finish("r1")
    assert git(quiet, "for-each-ref", REF_PREFIX) == ""
    assert len(git(repo, "for-each-ref", REF_PREFIX).splitlines()) == 2
    obs2 = TurnSnapshotObserver()
    bash(obs2, "r2", "true", repo)
    obs2.discard("r2")
    assert len(git(repo, "for-each-ref", REF_PREFIX).splitlines()) == 2


def test_content_budget_makes_later_rows_metadata_only(repo: Path, monkeypatch) -> None:
    """Byte SF3: a repo-wide formatter can't ship unbounded diff bytes."""
    monkeypatch.setattr(turn_snapshots, "MAX_CONTENT_BYTES_PER_TURN", 20)
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "ruff format .", repo)
    (repo / "a.txt").write_text("one\ntwo!\n")
    (repo / "b.txt").write_text("bee!\n")
    files, _ = obs.finish("r1")
    rows = by_path(files)
    assert rows["a.txt"]["after_b64"] is not None
    assert rows["b.txt"]["after_b64"] is None and rows["b.txt"]["truncated"] is True


def test_too_many_changed_paths_skips_tree(repo: Path, monkeypatch) -> None:
    monkeypatch.setattr(turn_snapshots, "MAX_STATUS_PATHS", 2)
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "codegen", repo)
    for n in range(3):
        (repo / f"gen{n}.txt").write_text("x\n")
    files, receipts = obs.finish("r1")
    assert files == [] and receipts[0]["status"] == "skipped_too_many_paths"


def test_a_staged_deletion_does_not_stop_tracking(repo: Path) -> None:
    git(repo, "rm", "-q", "a.txt")
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "sed b.txt", repo)
    (repo / "b.txt").write_text("changed\n")
    files, receipts = obs.finish("r1")
    assert receipts[0]["status"] == "observed"
    assert [(Path(f["path"]).name, f["change_kind"]) for f in files] == [("b.txt", "modified")]


def test_a_file_untracked_and_now_ignored_does_not_stop_tracking(repo: Path) -> None:
    git(repo, "rm", "-q", "--cached", "a.txt")
    (repo / "a.txt").write_text("private now\n")
    (repo / ".gitignore").write_text("ignored/\na.txt\n")
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "sed b.txt", repo)
    (repo / "b.txt").write_text("changed\n")
    files, receipts = obs.finish("r1")
    assert receipts[0]["status"] == "observed"
    assert [(Path(f["path"]).name, f["change_kind"]) for f in files] == [("b.txt", "modified")]
    # The ignored file's content never became a Git object.
    blob = git(repo, "hash-object", "a.txt")
    assert subprocess.run(("git", "-C", str(repo), "cat-file", "-e", blob), capture_output=True).returncode != 0


def test_edits_to_a_tracked_file_that_matches_gitignore_are_kept(repo: Path) -> None:
    (repo / ".gitignore").write_text("ignored/\na.txt\n")
    (repo / "a.txt").write_text("before the turn\n")
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "sed a.txt b.txt", repo)
    (repo / "a.txt").write_text("during the turn, longer\n")
    (repo / "b.txt").write_text("changed\n")
    files, receipts = obs.finish("r1")
    assert receipts[0]["status"] == "observed"
    found = by_path(files)
    assert set(found) == {"a.txt", "b.txt"}
    assert base64.b64decode(found["a.txt"]["before_b64"]) == b"before the turn\n"
    assert base64.b64decode(found["a.txt"]["after_b64"]) == b"during the turn, longer\n"


def test_files_and_folders_can_trade_places(repo: Path) -> None:
    (repo / "d").mkdir()
    (repo / "d" / "x.txt").write_text("x\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "folder")
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "mv things", repo)
    (repo / "a.txt").unlink()
    (repo / "a.txt").mkdir()
    (repo / "a.txt" / "inner.txt").write_text("in\n")
    (repo / "d" / "x.txt").unlink()
    (repo / "d").rmdir()
    (repo / "d").write_text("a file now\n")
    files, receipts = obs.finish("r1")
    assert receipts[0]["status"] == "observed"
    assert {(str(Path(f["path"]).relative_to(repo)), f["change_kind"]) for f in files} == {
        ("a.txt", "deleted"), ("a.txt/inner.txt", "added"), ("d/x.txt", "deleted"), ("d", "added"),
    }


def test_a_folder_replaced_by_a_symlink_does_not_stop_tracking(repo: Path) -> None:
    (repo / "d").mkdir()
    (repo / "d" / "x.txt").write_text("x\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "folder")
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "mv d e && ln -s e d", repo)
    (repo / "d").rename(repo / "e")
    (repo / "d").symlink_to("e")
    files, receipts = obs.finish("r1")
    assert receipts[0]["status"] == "observed"
    assert {(str(Path(f["path"]).relative_to(repo)), f["change_kind"]) for f in files} == {
        ("d/x.txt", "deleted"), ("d", "added"), ("e/x.txt", "added"),
    }


def test_a_snapshot_with_nothing_left_to_add_still_works(repo: Path) -> None:
    (repo / "d").mkdir()
    (repo / "d" / "x.txt").write_text("x\n")
    (repo / ".gitignore").write_text("ignored/\n/d\n/e\n")
    git(repo, "add", "-f", ".gitignore", "d/x.txt")
    git(repo, "commit", "-q", "-m", "folder")
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "mv d e && ln -s e d", repo)
    (repo / "d").rename(repo / "e")
    (repo / "d").symlink_to("e")
    files, receipts = obs.finish("r1")
    assert receipts[0]["status"] == "observed"
    assert [(Path(f["path"]).name, f["change_kind"]) for f in files] == [("x.txt", "deleted")]


def test_marker_from_previous_bridge_process_is_dead(repo: Path) -> None:
    import json
    import socket

    registry = repo / ".git" / "bawt-turns"
    registry.mkdir()
    (registry / "crashed.json").write_text(json.dumps({
        "turn_id": "crashed", "host": socket.gethostname(), "process": "old", "registered_at": 0,
    }))
    obs = TurnSnapshotObserver()
    bash(obs, "r1", "sed", repo)
    (repo / "a.txt").write_text("z\n")
    files, _ = obs.finish("r1")
    assert len(files) == 1 and not (registry / "crashed.json").exists()


@pytest.mark.parametrize("directory", [
    "site-packages", "node_modules", ".venv", ".venv-bridge", ".venv310",
    "venv", "__pycache__", ".git", "NODE_MODULES", ".pnpm-store", ".mypy_cache",
])
@pytest.mark.parametrize("prefix", ["", "nested/"])
def test_ignored_dependencies_never_become_sensitive_candidates(
    repo: Path, directory: str, prefix: str,
) -> None:
    relative = f"{prefix}{directory}"
    with (repo / ".gitignore").open("a") as handle:
        handle.write(f"/{relative}/\n")
    git(repo, "commit", "-qam", "ignore dependency fixture")
    obs = TurnSnapshotObserver()
    bash(obs, "r-dependencies", "create dependency tree", repo)
    for name in ("pkg/secrets.pyi", "pkg/secret.js", "pkg/.env", "pkg/private.key"):
        target = repo / relative / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("dependency fixture\n")
    files, receipts = obs.finish("r-dependencies")
    assert files == []
    assert receipts[0]["status"] == "unchanged"


def test_sensitive_files_inside_ignored_folders_are_still_seen(repo: Path) -> None:
    (repo / "ignored" / "deep" / "node_modules").mkdir(parents=True)
    (repo / "ignored" / "deep" / "node_modules" / "secret.js").write_text("x\n")
    (repo / "ignored" / "deep" / ".env").write_text("x\n")
    (repo / "ignored" / "notes.txt").write_text("x\n")
    (repo / "ignored" / "my-secrets").symlink_to(repo.parent)
    other = repo / "ignored" / "other-repo"
    other.mkdir()
    git(other, "init", "-q")
    (other / ".env").write_text("x\n")
    assert turn_snapshots._ignored_sensitive_files(repo) == {"ignored/deep/.env", "ignored/my-secrets"}


def test_busy_tree_takes_no_end_snapshot(repo: Path, monkeypatch) -> None:
    a, b = TurnSnapshotObserver(), TurnSnapshotObserver()
    bash(a, "ra", "sed a.txt", repo, bot="al")
    bash(b, "rb", "sed b.txt", repo, bot="byte")
    monkeypatch.setattr(b, "_snapshot", lambda *_: pytest.fail("snapshot taken for a busy tree"))
    files, receipts = b.finish("rb")
    assert files == [] and receipts[0]["status"] == "ineligible_shared_tree_busy"


def test_fresh_worktree_dependency_creation_keeps_real_ignored_env_metadata(
    repo: Path, tmp_path: Path,
) -> None:
    (repo / ".gitignore").write_text(".venv*/\nnode_modules/\n.env\n")
    git(repo, "commit", "-qam", "ignore local environment")
    worktree = tmp_path / "fresh-worktree"
    git(repo, "worktree", "add", "-qb", "fixture-worktree", str(worktree))
    obs = TurnSnapshotObserver()
    bash(obs, "r-fresh-dependencies", "create virtualenv and node modules", worktree)
    for relative in (
        ".venv-bridge/lib/python3.12/site-packages/x/secrets.pyi",
        "node_modules/y/secret.js",
    ):
        target = worktree / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("dependency fixture\n")
    files, receipts = obs.finish("r-fresh-dependencies")
    assert files == []
    assert receipts[0]["status"] == "unchanged"
    env = worktree / ".env"
    env.write_text("fixture-before\n")
    bash(obs, "r-fresh-env", "change local environment", worktree)
    env.write_text("fixture-after-longer\n")
    (row,), receipts = obs.finish("r-fresh-env")
    assert row["path"] == str(env)
    assert row["change_kind"] == "modified"
    assert row["before_b64"] is row["after_b64"] is None
    assert row["git_before_blob"] is row["git_after_blob"] is None
    assert row["truncated"] is True
    assert receipts[0]["status"] == "observed"
    # Metadata-only observation must not make ignored files stageable through
    # ordinary Git staging. Commit-prompt classification is a separate concern.
    assert git(worktree, "check-ignore", "--", ".env") == ".env"
    git(worktree, "add", "-A")
    assert git(worktree, "diff", "--cached", "--name-only") == ""


def test_tracked_source_inside_dependency_named_tree_keeps_normal_diff(repo: Path) -> None:
    target = repo / "node_modules" / "secret_store.py"
    target.parent.mkdir()
    target.write_text("before\n")
    git(repo, "add", "--", "node_modules/secret_store.py")
    git(repo, "commit", "-qm", "tracked source fixture")
    obs = TurnSnapshotObserver()
    bash(obs, "r-tracked-dependency-name", "update tracked source", repo)
    target.write_text("after\n")
    (row,), _ = obs.finish("r-tracked-dependency-name")
    assert base64.b64decode(row["before_b64"]) == b"before\n"
    assert base64.b64decode(row["after_b64"]) == b"after\n"


@pytest.mark.parametrize("name", [".env", ".env.bak", ".env.local", "private.key", "secret-data.json", "nested/.env.bak"])
@pytest.mark.parametrize("placement", ["untracked", "staged", "tracked", "ignored"])
def test_sensitive_paths_have_metadata_but_no_snapshot_content(repo: Path, name: str, placement: str) -> None:
    target = repo / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("fixture-before\n")
    if placement == "ignored":
        with (repo / ".gitignore").open("a") as handle:
            handle.write(f"{name}\n")
    elif placement in {"staged", "tracked"}:
        git(repo, "add", "--", name)
        if placement == "tracked":
            git(repo, "commit", "-qm", "fixture")
    index = (repo / ".git" / "index").read_bytes()
    obs = TurnSnapshotObserver()
    bash(obs, "r-sensitive", "update configuration", repo)
    target.write_text("fixture-after-longer\n")
    files, receipts = obs.finish("r-sensitive")
    (row,) = files
    assert row["path"] == str(target)
    assert row["change_kind"] == "modified"
    assert row["before_b64"] is row["after_b64"] is None
    assert row["git_before_blob"] is row["git_after_blob"] is None
    assert row["additions"] is row["deletions"] is None
    assert row["truncated"] is True
    assert receipts[0]["status"] == "observed"
    assert (repo / ".git" / "index").read_bytes() == index
    refs = git(repo, "for-each-ref", "--format=%(refname)", REF_PREFIX).splitlines()
    assert len(refs) == 2
    for ref in refs:
        assert name not in git(repo, "ls-tree", "-r", "--name-only", ref).splitlines()
    # Untracked/ignored data must never even become a Git object.
    if placement in {"untracked", "ignored"}:
        for fixture in ("fixture-before\n", "fixture-after-longer\n"):
            oid = subprocess.run(
                ("git", "-C", str(repo), "hash-object", "--stdin"),
                input=fixture, text=True, capture_output=True, check=True,
            ).stdout.strip()
            assert subprocess.run(
                ("git", "-C", str(repo), "cat-file", "-e", oid),
                capture_output=True,
            ).returncode != 0


@pytest.mark.parametrize("name", [".env.example", ".env.template", ".env.docker", "secret_store.py", "connection_secrets.py", "test_secrets.py"])
def test_tracked_source_and_templates_keep_normal_diffs(repo: Path, name: str) -> None:
    target = repo / name
    target.write_text("before\n")
    git(repo, "add", "--", name)
    git(repo, "commit", "-qm", "fixture")
    obs = TurnSnapshotObserver()
    bash(obs, "r-normal", "update source", repo)
    target.write_text("after\n")
    files, _ = obs.finish("r-normal")
    (row,) = files
    assert base64.b64decode(row["before_b64"]) == b"before\n"
    assert base64.b64decode(row["after_b64"]) == b"after\n"


def test_sensitive_payload_guard_precedes_every_blob_read(repo: Path, monkeypatch) -> None:
    obs = TurnSnapshotObserver()
    bash(obs, "r-guard", "update configuration", repo)
    turn = obs._turns["r-guard"]
    state = next(iter(turn.trees.values()))

    def forbidden(*args):
        raise AssertionError("sensitive blob lookup")

    monkeypatch.setattr(obs, "_blob_size", forbidden)
    monkeypatch.setattr(obs, "_read_blob", forbidden)
    row = obs._file_payload(turn, state, state.start, ".env.bak", "M", "a" * 40, "b" * 40)
    assert row["before_b64"] is row["after_b64"] is None
    assert row["git_before_blob"] is row["git_after_blob"] is None
    obs.discard("r-guard")


def test_sensitive_add_delete_and_covered_capture(repo: Path) -> None:
    obs = TurnSnapshotObserver()
    bash(obs, "r-add", "update configuration", repo)
    target = repo / ".env"
    target.write_text("fixture\n")
    files, _ = obs.finish("r-add")
    assert files[0]["change_kind"] == "added"
    bash(obs, "r-delete", "update configuration", repo)
    target.unlink()
    files, _ = obs.finish("r-delete")
    assert files[0]["change_kind"] == "deleted"
    target.write_text("fixture\n")
    bash(obs, "r-covered", "update configuration", repo)
    target.write_text("fixture-next\n")
    files, _ = obs.finish("r-covered", covered=[file_identity(target)])
    assert files == []
