"""TASK-2842: secrets mounted as files reach the environment as NAME."""
from llm_bawt import secret_files


def test_loads_unset_name_from_its_file(tmp_path):
    path = tmp_path / "s"
    path.write_text("value-1\n", encoding="utf-8")
    env = {"LLM_BAWT_SECRET_KEY_FILE": str(path)}
    assert secret_files.load(environ=env) == ["LLM_BAWT_SECRET_KEY"]
    assert env["LLM_BAWT_SECRET_KEY"] == "value-1"


def test_explicit_value_wins_over_file(tmp_path):
    path = tmp_path / "s"
    path.write_text("from-file", encoding="utf-8")
    env = {"POSTGRES_PASSWORD": "explicit", "POSTGRES_PASSWORD_FILE": str(path)}
    assert secret_files.load(environ=env) == []
    assert env["POSTGRES_PASSWORD"] == "explicit"


def test_missing_empty_or_directory_leaves_name_unset(tmp_path):
    empty = tmp_path / "empty"
    empty.write_text("", encoding="utf-8")
    env = {
        "ANTHROPIC_API_KEY_FILE": str(tmp_path / "absent"),
        "LLM_BAWT_REDIS_URL_FILE": str(empty),
        "LOCAL_ANTHROPIC_API_KEY_FILE": str(tmp_path),
    }
    assert secret_files.load(environ=env) == []
    assert not {"ANTHROPIC_API_KEY", "LLM_BAWT_REDIS_URL", "LOCAL_ANTHROPIC_API_KEY"} & env.keys()


def test_every_bound_secret_file_has_a_reader_and_a_writer():
    """Each /run/secrets/NAME a service binds is one the reader loads and
    compose_secrets_write publishes."""
    import re
    from pathlib import Path

    from llm_bawt.ops.compose_secrets import FILE_ONLY_NAMES, SECRET_NAMES

    root = Path(__file__).resolve().parents[1]
    text = "".join((root / f).read_text() for f in ("docker-compose.yml", "docker-compose.ops.yml"))
    bound = set(re.findall(
        r"source: \$\{LLM_BAWT_SECRET_FILES_DIR:\?[^}]*\}/(\w+)\n\s+target: /run/secrets/\1\n"
        r"\s+read_only: true\n\s+bind:\n\s+create_host_path: false", text))
    # TASK-2842: every secret bind is long syntax that refuses a missing file.
    assert len(bound) and text.count("LLM_BAWT_SECRET_FILES_DIR:?") == text.count("create_host_path: false")
    assert bound <= set(secret_files.NAMES)
    assert bound <= SECRET_NAMES | FILE_ONLY_NAMES
