"""TASK-2765: plain `docker compose` must refuse to load the project.

Plain compose skips the bootstrap secrets and recreated the app with empty DB
passwords. The base file requires a non-secret marker that only
scripts/compose-secrets and the ops renderer set, so every scoped render keeps
its own secret inputs while plain compose fails before touching a service."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from llm_bawt.ops.compose_render import renderer_env

ROOT = Path(__file__).resolve().parents[1]
GUARD = "LLM_BAWT_COMPOSE_GUARD"


def test_base_file_requires_the_marker_outside_every_service():
    doc = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert doc["x-compose-guard"].startswith("${" + GUARD + ":?")
    assert GUARD not in yaml.safe_dump(doc["services"])


def test_compose_secrets_and_the_ops_renderer_set_the_marker():
    assert f"export {GUARD}=1" in (ROOT / "scripts/compose-secrets").read_text()
    spec = {"renderer_image": "docker.io/library/docker@sha256:" + "0" * 64}
    assert f"{GUARD}=1" in renderer_env(spec, "img", "/srv/project")


@pytest.mark.skipif(not shutil.which("docker"), reason="needs the docker CLI")
def test_plain_compose_refuses_and_the_marker_renders_a_narrow_service(tmp_path):
    compose = tmp_path / "c.yml"
    compose.write_text(
        "x-compose-guard: ${" + GUARD + ":?use scripts/compose-secrets}\n"
        "services:\n  a:\n    image: busybox\n    environment:\n      - DB_PASSWORD\n")
    argv = ["docker", "compose", "-f", str(compose), "config", "--hash", "a"]
    plain = subprocess.run(argv, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert plain.returncode != 0 and "use scripts/compose-secrets" in plain.stderr
    marked = subprocess.run(argv, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", GUARD: "1"})
    assert marked.returncode == 0, marked.stderr
