"""TASK-3494: a source restart that would migrate the DB past the pinned ops
reconciler is refused at approval, before anything migrates."""
from __future__ import annotations

import subprocess

import pytest

from llm_bawt.ops.executor import ConfigCheckError, DockerExecutor
from llm_bawt.ops.runtime_source import reconciler_migration_lag


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def commit(repo, path, text):
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", path)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    return tmp_path


def spec(paths=("src", "migrations")):
    return {"action": "restart", "runtime_source": {"paths": list(paths)}}


def test_migration_diff_refuses_and_names_the_repin(repo):
    pinned = commit(repo, "migrations/versions/0012_a.py", "a")
    commit(repo, "src/app.py", "code only")
    code_only = git(repo, "rev-parse", "HEAD")
    assert reconciler_migration_lag(spec(), code_only, pinned=pinned, repo=str(repo)) is None

    migrated = commit(repo, "migrations/versions/0013_b.py", "b")
    text = reconciler_migration_lag(spec(), migrated, pinned=pinned, repo=str(repo))
    assert text and "changes migrations/" in text
    assert f"make ops-images SHA={migrated} WRITE_ENV=.env" in text
    # Once repinned to the migrated commit the same restart passes.
    assert reconciler_migration_lag(spec(), migrated, pinned=migrated, repo=str(repo)) is None


def test_fails_closed_when_trees_unreadable(repo):
    pinned = commit(repo, "migrations/versions/0012_a.py", "a")
    assert "cannot compare" in reconciler_migration_lag(spec(), "f" * 40, pinned=pinned, repo=str(repo))


def test_skips_targets_without_migrations_or_without_a_pin(repo):
    pinned = commit(repo, "migrations/versions/0012_a.py", "a")
    migrated = commit(repo, "migrations/versions/0013_b.py", "b")
    assert reconciler_migration_lag(spec(("src",)), migrated, pinned=pinned, repo=str(repo)) is None
    assert reconciler_migration_lag(spec(), migrated, pinned="", repo=str(repo)) is None


def test_executor_approval_raises_reconciler_stale(repo, monkeypatch):
    pinned = commit(repo, "migrations/versions/0012_a.py", "a")
    migrated = commit(repo, "migrations/versions/0013_b.py", "b")
    monkeypatch.setenv("LLM_BAWT_OPS_RECONCILER_SOURCE_SHA", pinned)
    monkeypatch.setenv("LLM_BAWT_OPS_GATE_REPOSITORY", str(repo))
    executor = DockerExecutor.__new__(DockerExecutor)
    monkeypatch.setattr(executor, "_check_spec_capabilities", lambda *a: None, raising=False)
    monkeypatch.setattr(executor, "execution_settings", lambda s: {}, raising=False)
    full = {"action": "restart", "container_name": "app", "runtime_source": {
        "project_dir": str(repo), "checker_image": "x", "paths": ["src", "migrations"],
        "mounts": {}, "data_mounts": []}}
    with pytest.raises(ConfigCheckError) as caught:
        executor.runtime_source_approval(full, {"expected_runtime_sha": migrated})
    assert caught.value.code == "reconciler_stale"


def test_break_glass_dirty_migration_refused_even_when_committed_trees_match(repo, monkeypatch):
    # Codex review: HEAD at the pin, a new uncommitted revision, allow_dirty=true.
    import llm_bawt.ops.executor as executor_module

    pinned = commit(repo, "migrations/versions/0012_a.py", "a")
    monkeypatch.setenv("LLM_BAWT_OPS_RECONCILER_SOURCE_SHA", pinned)
    monkeypatch.setenv("LLM_BAWT_OPS_GATE_REPOSITORY", str(repo))
    bound = {"dirty_paths": ["migrations/versions/0013_dirty.py", "src/app.py"]}
    monkeypatch.setattr(executor_module, "bind_runtime_source", lambda *a, **k: bound)

    class Target:
        attrs = {}

        def reload(self):
            pass

    class Client:
        class containers:
            @staticmethod
            def get(name):
                return Target()

    executor = DockerExecutor.__new__(DockerExecutor)
    monkeypatch.setattr(executor, "_check_spec_capabilities", lambda *a: None, raising=False)
    monkeypatch.setattr(executor, "execution_settings", lambda s: {}, raising=False)
    monkeypatch.setattr(executor, "_render_api_factory", lambda: None, raising=False)
    executor._client = Client()
    full = {"action": "restart", "container_name": "app", "runtime_source": {
        "project_dir": str(repo), "checker_image": "x", "paths": ["src", "migrations"],
        "mounts": {}, "data_mounts": []}}
    args = {"expected_runtime_sha": pinned, "allow_dirty": True}
    with pytest.raises(ConfigCheckError) as caught:
        executor.runtime_source_approval(full, args)
    assert caught.value.code == "reconciler_stale"
    assert "0013_dirty.py" in str(caught.value)
    bound["dirty_paths"] = ["src/app.py"]
    assert executor.runtime_source_approval(full, args) is bound
