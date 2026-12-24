"""Validation of a bot's terminal color (TASK-2028)."""
from __future__ import annotations

import pytest

from llm_bawt.bot_colors import normalize_cli_color


def test_normalize_rejects_unknown_names_and_clears_blank():
    assert normalize_cli_color("  ") is None
    assert normalize_cli_color(None) is None
    assert normalize_cli_color("Red") == "red"
    with pytest.raises(ValueError):
        normalize_cli_color("rose")
