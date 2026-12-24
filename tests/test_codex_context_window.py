"""The per-run CLI compaction cap is also the usage gauge denominator."""
import pytest

from codex_bridge.context_window import compact_config_overrides, effective_context_window


@pytest.mark.parametrize("value", [None, "", "bad", "1.5", 1.5, True, False, 0, -1, "0",
                                  "225000\nother=true", 2**63])
def test_absent_or_invalid_compact_threshold_has_no_override(value):
    assert compact_config_overrides(value) == ()


@pytest.mark.parametrize("value", [225000, "225000"])
def test_valid_compact_threshold_becomes_an_override(value):
    assert compact_config_overrides(value) == ("model_auto_compact_token_limit=225000",)


@pytest.mark.parametrize("window,limit,expected", [
    (475000, 225000, 225000), (100000, 225000, 100000), (475000, None, 475000),
    (None, 225000, None), (0, 225000, None), (475000, "bad", 475000),
])
def test_effective_window(window, limit, expected):
    assert effective_context_window(window, compact_config_overrides(limit)) == expected
