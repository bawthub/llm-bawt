"""Write-time bot-avatar resolution → a self-hosted ``data:`` URL.

The chat UI must never depend on an external CDN at runtime — only LLM
calls may touch the internet. Bot avatars are therefore resolved ONCE,
when the avatar is assigned, and the result is stored inline on the
``bot_profiles.avatar_render`` column as a self-contained ``data:`` URL:

- **emoji**  → the Twemoji SVG, fetched here once, as ``data:image/svg+xml``
- **image**  → normalized + downscaled small WebP, as ``data:image/webp``

Callers that cannot wait for egress (including bot creation) opt out of
remote lookups. A skipped or failed lookup returns ``None`` so the frontend
can use the native emoji glyph, with no CDN dependency.
"""

from __future__ import annotations

import base64
import logging
import urllib.parse
import urllib.request

import httpx

from ..utils.public_http import UNCOMPRESSED, public_transport, refuse_compressed

log = logging.getLogger(__name__)

#: Same Twemoji release the frontend used, so the look is unchanged.
TWEMOJI_CDN = "https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/svg"

#: Avatars are rendered tiny; cap hard so the inlined blob stays a few KB.
AVATAR_MAX = (96, 96)
AVATAR_WEBP_QUALITY = 82
#: Largest picture downloaded to make an avatar from.
AVATAR_SOURCE_MAX_BYTES = 25 * 1024 * 1024

_FETCH_TIMEOUT = 8  # socket timeout, not a whole-lookup deadline
_MAX_REDIRECTS = 5

#: The stock coordinator's ♖ has no Twemoji file (TASK-3686), so we draw our
#: own on Twemoji's 36-unit grid, in its light grays so it reads on dark UI.
_ROOK = "♖"
_ROOK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36">'
    '<path fill="#CCD6DD" d="M7 3a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v3h3V3a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v3h3V3'
    'a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v8a2 2 0 0 1-2 2H9a2 2 0 0 1-2-2z"/>'
    '<path fill="#E1E8ED" d="M11 15h14l2 13H9z"/>'
    '<path fill="#99AAB5" d="M9 13h18v1a2 2 0 0 1-2 2H11a2 2 0 0 1-2-2z"/>'
    '<path fill="#99AAB5" d="M8 29a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v1H8z"/>'
    '<path fill="#CCD6DD" d="M5 32a2 2 0 0 1 2-2h22a2 2 0 0 1 2 2v1a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1z"/>'
    '<path fill="#66757F" d="M16 27v-5a2 2 0 0 1 4 0v5z"/>'
    '</svg>'
)


def _is_emoji(s: str) -> bool:
    """True for an emoji string (mirrors the frontend's isEmoji heuristic)."""
    if s.startswith(("http", "/", "data:")) or "." in s:
        return False
    return any(ord(c) > 0xFF for c in s)


def _emoji_codepoints(emoji: str) -> str:
    """Hex codepoints joined by '-', dropping VS-16 (fe0f).

    Matches ``emojiToTwemojiUrl`` in the frontend so we resolve the exact
    same asset the UI used to fetch.
    """
    return "-".join(f"{ord(c):x}" for c in emoji if f"{ord(c):x}" != "fe0f")


def _resolve_emoji(emoji: str) -> str | None:
    cp = _emoji_codepoints(emoji)
    if not cp:
        return None
    url = f"{TWEMOJI_CDN}/{cp}.svg"
    try:
        with urllib.request.urlopen(url, timeout=_FETCH_TIMEOUT) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            svg = resp.read()
    except Exception as e:
        log.warning("avatar: twemoji fetch failed for %r (cp=%s): %s", emoji, cp, e)
        return None
    if not svg or b"<svg" not in svg[:512]:
        log.warning("avatar: twemoji response for %r was not an SVG", emoji)
        return None
    return _svg_data_url(svg)


def _svg_data_url(svg: bytes) -> str:
    return f"data:image/svg+xml;base64,{base64.b64encode(svg).decode('ascii')}"


def is_fetched(avatar: str) -> bool:
    """Whether resolving ``avatar`` requests an address the value itself names."""
    return avatar.strip().startswith("http")


def _image_client() -> httpx.Client:
    """Reaches public addresses only, so an avatar can't read a device at home (TASK-4167)."""
    return httpx.Client(transport=public_transport(), headers=UNCOMPRESSED,
                        timeout=_FETCH_TIMEOUT)


def _download(url: str) -> bytes | None:
    """The picture at ``url``, or None when it isn't there or is too big.

    Redirects are followed here because httpx reads and unpacks each redirect's
    body, with no limit, when it follows them itself.
    """
    with _image_client() as http:
        request = http.build_request("GET", url)
        for _hop in range(_MAX_REDIRECTS + 1):
            resp = http.send(request, stream=True)
            try:
                if resp.next_request is not None:
                    request = resp.next_request
                    continue
                if resp.status_code != 200:
                    return None
                refuse_compressed(resp)
                data = b""
                for chunk in resp.iter_raw():
                    data += chunk
                    if len(data) > AVATAR_SOURCE_MAX_BYTES:
                        log.warning("avatar: image at %r is over the size limit", url[:80])
                        return None
                return data
            finally:
                resp.close()
    log.warning("avatar: image at %r redirects too many times", url[:80])
    return None


def _read_image_bytes(value: str) -> bytes | None:
    """Fetch/decode raw image bytes from an http(s) URL or a data: URL."""
    try:
        if value.startswith("data:"):
            header, _, payload = value.partition(",")
            if ";base64" in header:
                return base64.b64decode(payload)
            return urllib.parse.unquote_to_bytes(payload)
        if is_fetched(value):
            return _download(value)
    except Exception as e:
        log.warning("avatar: image fetch failed for %r: %s", value[:80], e)
    return None


def _resolve_image(value: str) -> str | None:
    raw = _read_image_bytes(value)
    if not raw:
        return None
    try:
        # Reuse the chat-upload normalization pipeline: strip metadata,
        # collapse exotic color modes, then downscale to a tiny avatar.
        from .store import _encode_variant, _normalize_to_original

        _, normalized, _, _ = _normalize_to_original(raw)
        webp = _encode_variant(normalized, AVATAR_MAX, AVATAR_WEBP_QUALITY)
    except Exception as e:
        log.warning("avatar: image normalize failed: %s", e)
        return None
    b64 = base64.b64encode(webp).decode("ascii")
    return f"data:image/webp;base64,{b64}"


def resolve_avatar_render(avatar: str | None, *, allow_remote: bool = True) -> str | None:
    """Resolve a raw avatar value to a self-contained ``data:`` URL, or None.

    - ♖ → our bundled SVG data URL, without a lookup.
    - Other emoji → Twemoji SVG data URL if remote lookups are allowed.
    - data: image (or http(s) image if allowed) → normalized small WebP data URL.
    - Plain text (initials) or unresolvable input → ``None`` (frontend draws
      the native glyph / letter / gradient).
    """
    if not avatar:
        return None
    a = avatar.strip()
    if not a:
        return None
    if a.startswith("data:image/") or (allow_remote and is_fetched(a)):
        return _resolve_image(a)
    if a.rstrip("\ufe0e\ufe0f") == _ROOK:
        return _svg_data_url(_ROOK_SVG.encode())
    if allow_remote and _is_emoji(a):
        return _resolve_emoji(a)
    # Same-origin relative path ("/...") is already self-hosted; leave it to
    # the frontend. Plain short text has no render asset.
    return None
