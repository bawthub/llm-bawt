"""Every page in docs/ is in its index, and links between pages work."""
from __future__ import annotations

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
_LINK = re.compile(r"\]\((?!https?:|#|mailto:)([^)#\s]+)")


def test_every_page_is_in_the_index():
    listed = {Path(link).name for link in _LINK.findall((DOCS / "README.md").read_text())}
    pages = {path.name for path in DOCS.glob("*.md")} - {"README.md"}
    assert pages - listed == set(), "add these pages to docs/README.md"


def test_links_point_at_files_that_exist():
    broken = [
        f"{page.name}: {link}"
        for page in sorted([*DOCS.glob("*.md"), DOCS.parent / "README.md"])
        for link in _LINK.findall(page.read_text())
        if not (page.parent / link).exists()
    ]
    assert broken == []
