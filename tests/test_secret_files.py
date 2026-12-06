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


def test_every_compose_secret_has_a_reader():
    """Each top-level Compose secret is one the reader knows."""
    import yaml
    from pathlib import Path

    compose = yaml.safe_load(Path(__file__).resolve().parents[1].joinpath("docker-compose.yml").read_text())
    assert set(compose["secrets"]) <= set(secret_files.NAMES)
