"""A new PostgreSQL test file must be registered before any test run accepts it."""
from pathlib import Path

from tests.suite_manifest import RULE_CHECKS, unregistered_pg_files


def test_every_pg_file_is_registered():
    assert unregistered_pg_files(Path(__file__).parent) == []


def test_an_unregistered_pg_file_is_named(tmp_path):
    for name in ("test_brand_new_pg.py", "test_playground_pg.py", "test_plain.py"):
        (tmp_path / name).touch()
    assert unregistered_pg_files(tmp_path) == ["test_brand_new_pg.py"]


def test_every_rule_check_exists_once():
    assert [name for name in RULE_CHECKS if not (Path(__file__).parents[1] / name).is_file()] == []
    assert len(set(RULE_CHECKS)) == len(RULE_CHECKS)
