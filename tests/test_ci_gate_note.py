"""TASK-2075: master pushes skip the offline suite only for a SHA the gate
already passed, and tenant images publish only on demand."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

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


def test_the_note_check_reads_only_a_passed_note(tmp_path):
    script = _load("tests.yml")["jobs"]["gate-note"]["steps"][1]["run"]
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q", str(origin)], check=True)
    subprocess.run([*git, "-C", str(origin), "commit", "-q", "--allow-empty", "-m", "a"], check=True)
    sha = subprocess.run(["git", "-C", str(origin), "rev-parse", "HEAD"], check=True,
                         capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)

    def check() -> tuple[str, str]:
        out = tmp_path / "out"
        out.write_text("")
        env = {**os.environ, "SHA": sha, "GITHUB_OUTPUT": str(out)}
        log = subprocess.run(["bash", "-c", script], cwd=clone, env=env, check=True,
                             capture_output=True, text=True).stdout
        return out.read_text().strip(), log

    def covered() -> str:
        return check()[0]

    assert covered() == "covered=false"
    notes = [*git, "-C", str(origin), "notes", "--ref=bawthub-gate", "add", "-f", "-m"]
    subprocess.run([*notes, "bawthub-gate FAILED g1", sha], check=True)
    assert covered() == "covered=false"
    subprocess.run([*notes, "bawthub-gate PASSED g2", sha], check=True)
    assert covered() == "covered=false"  # it doesn't say which run passed
    # The message never claims a full pass for a focused run.
    for suite, said in (("focused", "only focused tests ran"), ("gate", "full offline suite already passed")):
        subprocess.run([*notes, f"bawthub-gate PASSED ops-test-run:a1 {suite}", sha], check=True)
        result, log = check()
        assert result == "covered=true" and said in log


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
