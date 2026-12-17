"""TASK-3392: pre-dispatch tenant-pin check (mirror of BawtHub check_tenant_pins.py)."""

from llm_bawt.ops import tenant_pins

OLD = "a" * 40
ENV = f"""# voice from BawtHub source {OLD}
POCKET_IMAGE_REF=ghcr.io/x/voice@sha256:1
# moshi from BawtHub source {OLD}
MOSHI_IMAGE_REF=ghcr.io/x/moshi@sha256:2
"""
WORKFLOW = """on:
  pull_request:
    paths:
      - 'services/voice/**'
      - .github/workflows/publish-tenant-voice.yml
  workflow_dispatch:
"""
DOCKERFILE = "FROM x\nCOPY --from=b /a /a\nCOPY server/ /app/\n"
FILES = {tenant_pins.ENV_FILE: ENV, tenant_pins.VOICE_WORKFLOW: WORKFLOW, tenant_pins.MOSHI_DOCKERFILE: DOCKERFILE}


def _check(changed, files=FILES):
    return tenant_pins.check(files.get, lambda base: changed, "org/private")


def test_current_pins_pass():
    assert _check(["frontend/src/a.ts", ".github/workflows/publish-tenant-voice.yml"]) == []


def test_voice_input_change_is_stale_and_names_repo():
    errors = _check(["services/voice/app.py"])
    assert len(errors) == 1 and errors[0].startswith("voice")
    assert "publish-tenant-voice.yml in org/private" in errors[0]
    assert "full 40-char SHA of org/private main" in errors[0]


def test_moshi_copy_source_change_is_stale():
    errors = _check(["services/moshi-server/server/main.rs"])
    assert len(errors) == 1 and errors[0].startswith("moshi")


def test_unknowable_inputs_are_left_to_the_workflow():
    assert tenant_pins.check({}.get, lambda base: [], "r") is None
    assert _check(None) == []


def test_missing_source_comment_is_an_error():
    files = {**FILES, tenant_pins.ENV_FILE: "POCKET_IMAGE_REF=x\nMOSHI_IMAGE_REF=y\n"}
    assert len(_check([], files)) == 2


def test_glob_star_stays_in_one_directory():
    assert tenant_pins.matching(["a/b/c.py", "a/c.py"], ["a/*.py"]) == ["a/c.py"]
    assert tenant_pins.matching(["a/b/c.py"], ["a/**"]) == ["a/b/c.py"]


def test_wildcard_pattern_does_not_cover_a_lookalike_directory():
    from llm_bawt.ops.tenant_pins import matching
    globs = ["Dockerfile.voice-backend*", "bawthub/**", "services/moshi-server/configs"]
    assert matching(["Dockerfile.voice-backend-examples/demo"], globs) == []
    assert matching(["Dockerfile.voice-backend.dockerignore"], globs) == ["Dockerfile.voice-backend.dockerignore"]
    assert matching(["services/moshi-server/configs/a.toml"], globs) == ["services/moshi-server/configs/a.toml"]
