"""Take secrets, addresses and names out of a report's text.

It finds what has a recognisable form or is known to this install. It can miss some, so the
person still reads the whole report before it goes. Cleaning cleaned text changes nothing.
"""
from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

from agent_bridge.secret_scrub import scrub_text
from sqlalchemy import text

#: Most characters of each text, as the service counts them (UTF-16 units).
LIMITS = {"title": 120, "asked": 1000, "happened": 2000, "expected": 1000, "error": 1500}

# The service refuses these: characters nobody can see, and markup that loads or runs something.
_HIDDEN = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b\u200e\u200f\u202a-\u202e\u2060-\u2069\ufeff\ud800-\udfff]")

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_MAC = re.compile(r"(?<![\w:-])[0-9A-Fa-f]{2}(?:([:-])[0-9A-Fa-f]{2})(?:\1[0-9A-Fa-f]{2}){4}(?![\w:-])")
_IPV4 = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?![\w]|\.\d)")
_IPV6 = re.compile(r"(?<![\w:.])[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?:\.\d{1,3}){0,3}(?![\w:])")
_PHONE = re.compile(r"(?<![\w.])(?:\+\d[\d ().-]{7,}\d|\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4})(?!\w)")
_HOME = re.compile(r"((?:/home/|/Users/|[A-Za-z]:\\{1,2}Users\\{1,2}))(?!\[name\])[^/\\\s:\"'<>|]+")
_PRIVATE_HOST = re.compile(
    r"(?i)(?<![\w.-])(?:[a-z0-9_](?:[a-z0-9_-]*[a-z0-9_])?\.)+(?:local|lan|internal|home|localdomain|home\.arpa|ts\.net)(?![\w-]|\.\w)")
#: Names that are also everyday words are only taken out when capitalised.
_WORDS = frozenset("admin art bill chase default drew echo frank grace grant guest hope joy local mark may me "
                   "owner pat rich rob rose sue system test user will".split())
_PRODUCT = frozenset({"bawthub", "bawt"})


def _ipv6(match: re.Match) -> str:
    try:
        ipaddress.IPv6Address(match[0])
    except ValueError:
        return match[0]
    return "[address]" if any(c.isalnum() for c in match[0]) else match[0]


def _named(names: set[str], mask: str):
    wanted = sorted((n for n in names if len(n) > 1), key=len, reverse=True)
    if not wanted:
        return lambda value: value
    # Not inside a mask, or someone called "Name" would be replaced without end.
    pattern = re.compile(rf"(?<![\w\[])(?:{'|'.join(map(re.escape, wanted))})(?!\w)")
    return lambda value: pattern.sub(mask, value)


class Cleaner:
    """Cleans text with this install's own address and the names people and bots have here."""

    def __init__(self, people: list[str], bots: list[str], origin: str = "") -> None:
        def forms(name: str) -> set[str]:
            name = name.strip()
            words = {name, *(w for w in name.split() if len(w) > 2)}
            return {f for w in words if w.casefold() not in _PRODUCT
                    for f in (w[:1].upper() + w[1:], *(() if w.casefold() in _WORDS else (w, w.lower())))}

        self._people = _named({f for name in people for f in forms(name)}, "[name]")
        self._bots = _named({f for name in bots for f in forms(name)}, "[bot]")
        host = (urlsplit(origin).hostname or "") if origin else ""
        try:
            ipaddress.ip_address(host)
            host = ""  # an address, found by its form
        except ValueError:
            pass
        labels = host.split(".")
        parent = ".".join(labels[1:]) if len(labels) > 2 else host
        self._own = re.compile(rf"(?i)(?<![\w-])(?:[\w-]+\.)*{re.escape(parent)}(?![\w-]|\.\w)") if "." in host else None

    def text(self, value: str) -> str:
        value = _HIDDEN.sub("", value.replace("\r\n", "\n"))
        value = re.sub(r"<(?=\s*/?\s*[A-Za-z])", "‹", value)
        value = re.sub(r"(?i);(?=base64,)", "; ", value)
        value = _EMAIL.sub("[email]", scrub_text(value))
        value = _IPV6.sub(_ipv6, _MAC.sub("[address]", value))
        value = _PHONE.sub("[phone]", _IPV4.sub("[address]", value))
        value = _HOME.sub(lambda m: m[1] + "[name]", value)
        value = _PRIVATE_HOST.sub("[address]", value)
        if self._own:
            value = self._own.sub("[address]", value)
        return self._bots(self._people(value))

    def field(self, name: str, value: str) -> str:
        """``text``, cut to what the service takes."""
        value = self.text(value).strip()
        return value.encode("utf-16-le")[:LIMITS[name] * 2].decode("utf-16-le", "ignore").rstrip()


def cleaner(conn, origin: str) -> Cleaner:
    people = conn.execute(text(
        "SELECT entity_id, display_name FROM entity_profiles WHERE entity_type::text ILIKE 'user' AND NOT is_service")).all()
    bots = conn.execute(text("SELECT slug, name FROM bot_profiles")).all()
    return Cleaner([n for row in people for n in row if n], [n for row in bots for n in row if n], origin)
