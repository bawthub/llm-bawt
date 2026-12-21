"""Credential errors must name settings pages that exist (TASK-3683)."""
import pathlib

from llm_bawt.settings_locations import INTEGRATIONS_SETTINGS, MODELS_SETTINGS

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def test_locations_name_real_pages():
    assert MODELS_SETTINGS == "Settings → Models (/settings/models)"
    assert INTEGRATIONS_SETTINGS == "Settings → Integrations (/settings/integrations)"


def test_bridge_copy_matches_the_app():
    from claude_code_bridge import settings_locations as bridge

    assert bridge.MODELS_SETTINGS == MODELS_SETTINGS


def test_no_source_points_at_the_removed_providers_page():
    stale = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py")
             if "Settings → Providers" in p.read_text(encoding="utf-8")]
    assert stale == []
