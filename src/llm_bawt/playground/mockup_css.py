"""Spot an app mockup that is drawn with its own CSS (TASK-3875).

``<meta name="bawthub-styles" content="app">`` gives a page the app's real
stylesheet. A page that opts in and then styles its own look-alike classes
shows the user something the app doesn't look like. This only words a warning
for the sender; it never stops a send.

The two limits come from the app-styled artifacts already sent. Pages built
from the app's markup defined at most 34% of the classes they used, even with
8 KB of layout CSS; made-up ones defined 44% or more. Size alone can't tell
them apart, so it only excuses small page scaffolding.
"""
from __future__ import annotations

import re

MIN_CSS_CHARS = 1500
MIN_OWN_SHARE = 0.4

_META = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
_META_NAME = re.compile(r"""\bname\s*=\s*(["']?)bawthub-styles\1(?=[\s/>])""", re.IGNORECASE)
_META_APP = re.compile(r"""\bcontent\s*=\s*(["']?)app\1(?=[\s/>])""", re.IGNORECASE)
_STYLE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.IGNORECASE | re.DOTALL)
_CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_CLASS = re.compile(r"\.([A-Za-z_][\w-]*)")
# Script strings count too: many mockups build their markup in JavaScript.
_CLASS_ATTR = re.compile(r"""\bclass(?:Name)?\s*=\s*\\?["'`]([^"'`]*)""")

WARNING = (
    "Sent, but this mockup is mostly its own CSS, so it won't look like the app. "
    "Copy the component's real markup and classes from source, keep <style> for page "
    "layout, then resend with replaces."
)


def uses_app_styles(html: str) -> bool:
    return any(_META_NAME.search(tag) and _META_APP.search(tag) for tag in _META.findall(html))


def own_css_warning(html: str) -> str | None:
    """The warning for an app-styled page that mostly styles itself, else None."""
    if not uses_app_styles(html):
        return None
    css = _CSS_COMMENT.sub("", "\n".join(_STYLE.findall(html)))
    if len(css) < MIN_CSS_CHARS:
        return None
    defined = set(_CSS_CLASS.findall(css))
    used = [name for value in _CLASS_ATTR.findall(_STYLE.sub("", html)) for name in value.split()]
    own = sum(name in defined for name in used)
    # No classes at all means every rule targets ids and elements: all its own.
    return WARNING if own >= MIN_OWN_SHARE * len(used) else None
