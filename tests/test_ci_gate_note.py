"""TASK-2075: master pushes skip the offline suite only for a SHA the gate
already passed, and tenant images publish only on demand."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def test_the_offline_suite_is_skipped_only_behind_a_passed_gate_note():
    workflow = _load("tests.yml")
    assert workflow["permissions"] == {"contents": "read"}
    # A branch with a pull request must not run the suite twice.
    assert workflow[True]["push"] == {"branches": ["master"]}
    jobs = workflow["jobs"]
    note, offline = jobs["gate-note"], jobs["offline"]
    assert note["if"] == "github.event_name == 'push' && github.ref == 'refs/heads/master'"
    assert offline["needs"] == "gate-note"
    # A skipped note job (pull requests) or a failed one runs the suite.
    assert offline["if"] == "${{ !cancelled() && needs.gate-note.outputs.covered != 'true' }}"
    # The note says tests ran, not lint, so lint never waits on it.
    assert not {"needs", "if"} & jobs["lint"].keys()
    assert jobs["lint"]["steps"][-1] == {"run": "make lint"}


@pytest.mark.parametrize(
    ("note", "covered", "full", "said"),
    [
        (None, False, False, "no PASSED gate note"),
        ("FAILED g1", False, False, "no PASSED gate note"),
        ("PASSED g2", False, False, "doesn't say"),
        # The message never claims a full pass for a focused run.
        ("PASSED ops-test-run:a1 focused", True, False, "only focused tests ran"),
        ("PASSED ops-test-run:a1 gate", True, True, "full offline suite already passed"),
    ],
)
def test_the_note_decides_what_a_commit_may_skip_and_ship(tmp_path, note, covered, full, said):
    """A push skips the suite after either run; a public image build needs the
    full one (TASK-5086)."""
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]

    def run(*args: str) -> str:
        return subprocess.run([*git, "-C", str(origin), *args], check=True, capture_output=True, text=True).stdout.strip()

    subprocess.run([*git, "init", "-q", str(origin)], check=True)
    # The commit to build is older than the script, which is only on master.
    run("commit", "-q", "--allow-empty", "-m", "a")
    sha = run("rev-parse", "HEAD")
    (origin / "scripts").mkdir()
    shutil.copy(WORKFLOWS.parents[1] / "scripts/gate_note.sh", origin / "scripts")
    run("add", "scripts")
    run("commit", "-q", "-m", "b")
    if note:
        run("notes", "--ref=bawthub-gate", "add", "-m", f"bawthub-gate {note}", sha)
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)

    def step(script: str) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "SHA": sha, "GITHUB_SHA": run("rev-parse", "HEAD"), "GITHUB_OUTPUT": str(tmp_path / "out")}
        return subprocess.run(["bash", "-e", "-c", script], cwd=clone, env=env, capture_output=True, text=True)

    push = step(_load("tests.yml")["jobs"]["gate-note"]["steps"][1]["run"])
    assert push.returncode == 0 and said in push.stderr
    assert (tmp_path / "out").read_text().split() == [f"covered={covered}".lower(), f"full={full}".lower()]

    subprocess.run(["git", "-C", str(clone), "checkout", "-q", sha], check=True)
    steps = _load("publish-tenant-app.yml")["jobs"]["build"]["steps"]
    names = [s.get("name") or s.get("uses", "") for s in steps]
    at = names.index("The full test suite passed at this commit")
    assert at < next(i for i, name in enumerate(names) if name.startswith("docker/"))
    assert steps[at]["if"] == "inputs.packages == 'public'"
    build = step(steps[at]["run"])
    assert (build.returncode == 0) is full, build.stderr
    assert ("::error::a public release needs a full test pass" in build.stdout) is not full


def test_tenant_images_publish_only_for_a_dispatched_sha_on_master():
    source = (WORKFLOWS / "publish-tenant-app.yml").read_text()
    workflow = yaml.safe_load(source)
    assert set(workflow[True]) == {"pull_request", "workflow_dispatch"}  # PyYAML reads `on:` as True
    assert workflow[True]["workflow_dispatch"]["inputs"]["sha"]["required"] is True
    assert "workflow_run" not in source
    dispatch = "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/master'"
    jobs = workflow["jobs"]
    assert jobs["build"]["if"] == dispatch
    # A pull request runs the same builds without permission to write packages.
    assert jobs["check"]["if"] == "github.event_name == 'pull_request'"
    assert jobs["check"]["permissions"] == {"contents": "read"}
    assert jobs["check"]["steps"] == jobs["build"]["steps"]
    assert jobs["publish"]["if"] == dispatch
    check = next(s for s in jobs["build"]["steps"] if s.get("name") == "The SHA is a commit on master")
    assert check["env"] == {"SHA": "${{ inputs.sha }}"}
    assert 'git merge-base --is-ancestor "$SHA" origin/master' in check["run"]


def test_public_images_go_to_public_packages_and_are_signed():
    """TASK-2676: existing packages are never made public. `packages: public`
    publishes to ghcr.io/bawthub/public-* and signs each index; the default
    keeps today's package names and signs nothing."""
    workflow = _load("publish-tenant-app.yml")
    choice = workflow[True]["workflow_dispatch"]["inputs"]["packages"]
    assert choice["default"] == "private" and choice["options"] == ["private", "public"]
    assert workflow["env"]["IMAGE_NAMESPACE"] == (
        "ghcr.io/bawthub/${{ inputs.packages == 'public' && 'public-' || '' }}"
    )
    build, publish = workflow["jobs"]["build"], workflow["jobs"]["publish"]
    push = next(s for s in build["steps"] if s.get("uses", "").startswith("docker/build-push-action"))
    assert push["with"]["tags"].startswith("${{ env.IMAGE_NAMESPACE }}${{ matrix.image }}:")
    for job in (build, publish):
        assert "self-hosted" not in str(job["runs-on"]) and "vars." not in str(job["runs-on"])
    assert publish["permissions"] == {
        "packages": "write", "id-token": "write", "attestations": "write", "artifact-metadata": "write",
    }
    combine = next(s for s in publish["steps"] if s.get("id") == "combine")
    assert combine["env"]["IMAGE"] == "${{ env.IMAGE_NAMESPACE }}${{ matrix.image }}"
    sign = next(s for s in publish["steps"] if s.get("name") == "Sign the public index")
    assert sign["if"] == "inputs.packages == 'public'"
    assert sign["uses"] == "actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8"
    assert sign["with"] == {
        "subject-name": "${{ env.IMAGE_NAMESPACE }}${{ matrix.image }}",
        "subject-digest": "${{ steps.combine.outputs.digest }}",
        "push-to-registry": True,
    }


def test_a_lost_cache_layer_never_fails_an_image_build():
    """TASK-4031: GitHub evicts layers past 10 GB while the cache index still
    lists them, which fails the build; it runs once more without the cache."""
    steps = _load("publish-tenant-app.yml")["jobs"]["build"]["steps"]
    cached, forget, retry = steps[-3:]
    assert cached["id"] == "cached" and cached["continue-on-error"] is True
    assert cached["with"]["cache-from"].startswith("${{ !env.UNCACHED && ")
    assert cached["with"]["cache-to"].endswith(",ignore-error=true")
    assert retry["uses"] == cached["uses"] and retry["with"] == cached["with"]
    assert "continue-on-error" not in retry
    assert forget["if"] == retry["if"] == "steps.cached.outcome == 'failure'"
    assert 'UNCACHED=1" >> "$GITHUB_ENV"' in forget["run"]
