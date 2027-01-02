"""The one portrait picture a bot has, used to make pictures of itself (TASK-4121).

Kept out of ``media_assets`` on purpose: it belongs to the bot's profile, so it
is never in the media library, never captioned and has no id to pass around.
Migration 0043 owns the table; 0066 added the one it replaced, for undo.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass

from sqlalchemy import text

from ..utils.read_once import read_once
from ..utils.timestamps import parse_timestamp
from .asset_kinds import model_image

MIME = "image/webp"


def version_tag(sha256: str) -> str:
    return sha256[:12]


@dataclass(frozen=True)
class BotPortrait:
    image: bytes
    sha256: str

    @property
    def version(self) -> str:
        """The short tag the bot list carries; it changes with the picture."""
        return version_tag(self.sha256)

    def data_url(self) -> str:
        return f"data:{MIME};base64,{base64.b64encode(self.image).decode('ascii')}"


class BotPortraitStore:
    def __init__(self, engine):
        self.engine = engine

    def save(self, bot_id: str, raw: bytes) -> BotPortrait:
        """Replace the bot's portrait, keeping the old one for :meth:`undo`.

        ValueError when ``raw`` isn't a readable picture. Saving the same picture
        again leaves the one before it in place.
        """
        image = model_image(raw)
        portrait = BotPortrait(image, hashlib.sha256(image).hexdigest())
        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO bot_portraits (bot_id, image, sha256) VALUES (:bot, :image, :sha)
                ON CONFLICT (bot_id) DO UPDATE
                SET previous_image = CASE WHEN bot_portraits.sha256 = EXCLUDED.sha256
                        THEN bot_portraits.previous_image ELSE bot_portraits.image END,
                    previous_sha256 = CASE WHEN bot_portraits.sha256 = EXCLUDED.sha256
                        THEN bot_portraits.previous_sha256 ELSE bot_portraits.sha256 END,
                    image = EXCLUDED.image, sha256 = EXCLUDED.sha256, updated_at = CURRENT_TIMESTAMP
            """), {"bot": bot_id, "image": image, "sha": portrait.sha256})
        return portrait

    def undo(self, bot_id: str) -> str | None:
        """Swap back to the portrait the current one replaced and return its version; None when there is none."""
        with self.engine.begin() as conn:
            sha256 = conn.execute(text("""
                UPDATE bot_portraits
                SET image = previous_image, sha256 = previous_sha256,
                    previous_image = image, previous_sha256 = sha256, updated_at = CURRENT_TIMESTAMP
                WHERE bot_id = :bot AND previous_image IS NOT NULL
                RETURNING sha256
            """), {"bot": bot_id}).scalar()
        return version_tag(sha256) if sha256 else None

    def get(self, bot_id: str) -> BotPortrait | None:
        with self.engine.connect() as conn:
            row = conn.execute(text("SELECT image, sha256 FROM bot_portraits WHERE bot_id = :bot"),
                               {"bot": bot_id}).first()
        return BotPortrait(bytes(row.image), row.sha256) if row else None

    def exists(self, bot_id: str) -> bool:
        def read() -> bool:
            with self.engine.connect() as conn:
                return conn.execute(text("SELECT 1 FROM bot_portraits WHERE bot_id = :bot"),
                                    {"bot": bot_id}).first() is not None

        return read_once(("portrait", id(self.engine), bot_id), read)

    def versions(self) -> dict[str, str]:
        """Every bot that has a portrait, with a short tag that changes with the picture."""
        with self.engine.connect() as conn:
            return {row.bot_id: version_tag(row.sha256)
                    for row in conn.execute(text("SELECT bot_id, sha256 FROM bot_portraits"))}

    def saved_at(self, bot_id: str) -> float | None:
        """When the current portrait was saved (Unix seconds); None without one."""
        with self.engine.connect() as conn:
            value = conn.execute(text("SELECT updated_at FROM bot_portraits WHERE bot_id = :bot"),
                                 {"bot": bot_id}).scalar()
        return parse_timestamp(value)

    def delete(self, bot_id: str) -> bool:
        with self.engine.begin() as conn:
            return conn.execute(text("DELETE FROM bot_portraits WHERE bot_id = :bot"),
                                {"bot": bot_id}).rowcount > 0


def portrait_store(config=None) -> BotPortraitStore:
    from ..utils.config import Config
    from ..utils.db import get_shared_engine

    return BotPortraitStore(get_shared_engine(config or Config()))
