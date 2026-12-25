"""The rule-check list names real files, each once."""
from pathlib import Path

from tests.suite_manifest import RULE_CHECKS


def test_every_rule_check_exists_once():
    assert [name for name in RULE_CHECKS if not (Path(__file__).parents[1] / name).is_file()] == []
    assert len(set(RULE_CHECKS)) == len(RULE_CHECKS)
