"""The picture and video models in the library, and which one each kind uses (TASK-4127).

One table, ``media_models`` (migration 0050), read by Studio, ``generate_image``
and selfies alike. What a provider's API accepts (shapes, sizes, lengths) stays
in ``clients/registry.py``: no provider's model list says it.

A row stays after its model is removed from the library (``added_at`` is
cleared), so what was learned about it is kept and an OpenAI model that already
passed its paid test picture can be added again without another.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx
from sqlalchemy import Connection, text

from llm_bawt.settings_locations import MODELS_SETTINGS

from ..utils.config import Config
from ..utils.db import get_shared_engine
from . import availability
from .clients import ListedModel, blocked_by_safety, media_provider_registry

logger = logging.getLogger(__name__)

KINDS = ("image", "video")
#: "picture model", "video model".
WORD = {"image": "picture", "video": "video"}
#: How each company is named to people; a provider without one uses its label.
COMPANY = {"grok": "xAI"}
NOT_IN_LIBRARY = "That model is not in your library."

#: How old a provider's answer may be before the library asks it again.
LIST_MAX_AGE = timedelta(hours=6)
#: Pause after asking, so a provider that is down isn't asked on every page load.
RETRY_SECONDS = 600.0
LIST_TIMEOUT = 15.0
#: Generations a speed is measured from.
SPEED_SAMPLES = 20

_last_asked: dict[str, float] = {}


class MediaModelError(ValueError):
    """A plain-words reason this model can't be used or changed."""


class MediaModelGone(MediaModelError):
    """The provider no longer offers the model."""


class MediaModelInUse(MediaModelError):
    """The change would leave a kind without its default."""


def company(provider: str) -> str:
    return COMPANY.get(provider) or media_provider_registry.capabilities(provider).label


@dataclass(frozen=True)
class MediaModel:
    id: int
    kind: str
    provider: str
    model_id: str
    display_name: str
    added: bool = True
    is_default: bool = False
    #: Takes a picture to start from; None when the provider doesn't say.
    image_input: bool | None = None
    price_usd: float | None = None
    shutdown_date: date | None = None
    gone_at: datetime | None = None
    checked_at: datetime | None = None
    tested_at: datetime | None = None
    seconds: float | None = None

    @property
    def ended(self) -> bool:
        """Past the shutdown date its provider gave."""
        return self.shutdown_date is not None and self.shutdown_date <= datetime.now(timezone.utc).date()

    @property
    def gone(self) -> bool:
        """Ended, or missing from the provider's list.

        A list can come back incomplete, so a missing model is warned about and
        still tried; only its provider refusing it, or its end date, stops a request.
        """
        return self.gone_at is not None or self.ended

    def gone_message(self) -> str:
        return (f"{company(self.provider)} no longer offers {self.display_name}. "
                f"Pick another {WORD[self.kind]} model in {MODELS_SETTINGS}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "kind": self.kind, "provider": self.provider, "model_id": self.model_id,
            "display_name": self.display_name, "image_input": self.image_input, "price_usd": self.price_usd,
            "seconds": self.seconds, "gone": self.gone,
            "shutdown_date": self.shutdown_date.isoformat() if self.shutdown_date else None,
        }


class MediaModelStore:
    """The ``media_models`` table."""

    def __init__(self, config: Config | None = None):
        self.engine = get_shared_engine(config or Config())

    def _engine(self):
        if self.engine is None:
            raise MediaModelError("The picture and video models can't be read: the database is not set up.")
        return self.engine

    def rows(self, *, provider: str | None = None, added_only: bool = True,
             conn: Connection | None = None) -> list[MediaModel]:
        """The library, oldest first; ``added_only=False`` includes models that were only tested or removed.

        Speed is the middle one of the latest generations here, else the test picture's.
        """
        sql = text(f"""
            SELECT m.*, COALESCE(s.seconds, m.test_seconds) AS seconds
            FROM media_models m
            LEFT JOIN LATERAL (
                SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY took) AS seconds FROM (
                    SELECT extract(epoch FROM g.completed_at - g.created_at) AS took
                    FROM media_generations g
                    WHERE g.model = m.model_id AND g.media_type = m.kind AND g.status = 'completed'
                      -- Entries from before the start was kept have no length.
                      AND g.completed_at > g.created_at + interval '1 second'
                    ORDER BY g.created_at DESC LIMIT {SPEED_SAMPLES}
                ) latest
            ) s ON true
            WHERE (:provider IS NULL OR m.provider = :provider) AND (NOT :added_only OR m.added_at IS NOT NULL)
            ORDER BY m.id
        """)
        with nullcontext(conn) if conn is not None else self._engine().connect() as reading:
            found = reading.execute(sql, {"provider": provider, "added_only": added_only}).mappings().all()
        return [MediaModel(
            id=row["id"], kind=row["kind"], provider=row["provider"], model_id=row["model_id"],
            display_name=row["display_name"], added=row["added_at"] is not None, is_default=row["is_default"],
            image_input=row["image_input"],
            price_usd=float(row["price_usd"]) if row["price_usd"] is not None else None,
            shutdown_date=row["shutdown_date"], gone_at=row["gone_at"], checked_at=row["checked_at"],
            tested_at=row["tested_at"], seconds=float(row["seconds"]) if row["seconds"] is not None else None,
        ) for row in found]

    def get(self, row_id: int, conn: Connection | None = None) -> MediaModel:
        row = next((m for m in self.rows(conn=conn) if m.id == row_id), None)
        if row is None:
            raise LookupError(NOT_IN_LIBRARY)
        return row

    def token_rates(self, provider: str, model_id: str) -> dict | None:
        """USD per million tokens, for a provider that reports tokens instead of a cost.

        A dated snapshot without its own rates (``gpt-image-2-2026-04-21``) costs what its model costs.
        """
        with self._engine().connect() as conn:
            return conn.execute(text(
                "SELECT token_rates FROM media_models WHERE provider = :provider AND model_id IN (:model_id, :base)"
                " AND token_rates IS NOT NULL ORDER BY model_id = :model_id DESC LIMIT 1"),
                {"provider": provider, "model_id": model_id,
                 "base": re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model_id)}).scalar()

    # ------------------------------------------------------------------
    # Which model a request uses
    # ------------------------------------------------------------------

    def default(self, kind: str, rows: list[MediaModel] | None = None) -> MediaModel | None:
        """The model picked as default, else the first whose provider can run.

        A default the provider dropped stays the default: nothing switches by itself.
        """
        mine = [m for m in (self.rows() if rows is None else rows) if m.kind == kind]
        picked = next((m for m in mine if m.is_default), None)
        return picked or next((m for m in mine if availability.provider_configured(m.provider)), None)

    def pick(self, kind: str, *, provider: str | None = None, model: str | None = None) -> MediaModel:
        """The library model for a request that may name a provider, a model, both or neither."""
        word = WORD.get(kind)
        if word is None:
            raise MediaModelError(f"Unknown media type {kind!r}; choose image or video")
        named = media_provider_registry.capabilities(provider) if provider else None
        if named and kind not in named.media_types:
            raise MediaModelError(f"Provider {named.provider!r} does not support {kind!r}")
        rows = self.rows()
        mine = [m for m in rows if m.kind == kind and (named is None or m.provider == named.provider)]
        if model:
            chosen = next((m for m in mine if m.model_id == model), None)
            if chosen is None:
                have = ", ".join(m.model_id for m in mine if not m.gone) or "none"
                raise MediaModelError(f"{model} is not one of your {word} models. Add it in {MODELS_SETTINGS}, "
                                      f"or use one of: {have}.")
        else:
            chosen = self.default(kind, rows)
            if named and (chosen is None or chosen.provider != named.provider):
                chosen = next((m for m in mine if not m.gone), mine[0] if mine else None)
            if chosen is None and mine:
                raise MediaModelError(availability.no_provider_reason(kind))
            if chosen is None:
                whose = f"{company(named.provider)} " if named else ""
                raise MediaModelError(f"Your library has no {whose}{word} models. Add one in {MODELS_SETTINGS}.")
        if chosen.ended:
            raise MediaModelGone(chosen.gone_message())
        return chosen

    # ------------------------------------------------------------------
    # Changes
    # ------------------------------------------------------------------

    @contextmanager
    def _changing(self) -> Iterator[Connection]:
        """One transaction for a whole change. Changes take turns, so two at once
        can't both set a default; reading goes on meanwhile."""
        with self._engine().begin() as conn:
            conn.execute(text("LOCK TABLE media_models IN SHARE ROW EXCLUSIVE MODE"))
            yield conn

    def save_test(self, provider: str, kind: str, listed: ListedModel, seconds: float) -> None:
        """Remember that a model made a picture from a photo, before it is added."""
        with self._engine().begin() as conn:
            self._upsert(conn, provider, kind, listed, tested_at=datetime.now(timezone.utc),
                         test_seconds=seconds, image_input=True)

    def add(self, provider: str, kind: str, listed: ListedModel, *, make_default: bool = False) -> MediaModel:
        with self._changing() as conn:
            row_id = self._upsert(conn, provider, kind, listed, added_at=datetime.now(timezone.utc))
            if make_default:
                self._make_default(conn, row_id)
        return self.get(row_id)

    def _upsert(self, conn: Connection, provider: str, kind: str, listed: ListedModel, **facts: Any) -> int:
        row = {
            "provider": provider, "kind": kind, "model_id": listed.model_id,
            "display_name": listed.display_name or display_name(listed.model_id),
            "price_usd": listed.price_usd, "shutdown_date": listed.shutdown_date,
            "gone_at": None, "checked_at": datetime.now(timezone.utc),
            **({"image_input": listed.image_input} if listed.image_input is not None else {}), **facts,
        }
        # A name the user gave the model survives removing and adding it.
        kept = ("provider", "kind", "model_id", "display_name")
        changes = ", ".join(f"{k} = EXCLUDED.{k}" for k in row if k not in kept)
        return conn.execute(text(
            f"INSERT INTO media_models ({', '.join(row)}) VALUES ({', '.join(f':{k}' for k in row)})"
            f" ON CONFLICT (kind, provider, model_id) DO UPDATE SET {changes} RETURNING id"), row).scalar_one()

    def change(self, row_id: int, *, name: str | None = None, make_default: bool = False) -> None:
        """Rename a library model, make it its kind's default, or both; a refusal changes nothing."""
        with self._changing() as conn:
            if name is not None:
                self._changed(conn.execute(text(
                    "UPDATE media_models SET display_name = :name WHERE id = :id AND added_at IS NOT NULL"),
                    {"id": row_id, "name": name}))
            if make_default:
                self._make_default(conn, row_id)

    def _make_default(self, conn: Connection, row_id: int) -> None:
        chosen = self.get(row_id, conn)
        if chosen.ended:
            raise MediaModelGone(chosen.gone_message())
        conn.execute(text("UPDATE media_models SET is_default = false WHERE kind = :kind AND is_default"),
                     {"kind": chosen.kind})
        self._changed(conn.execute(text(
            "UPDATE media_models SET is_default = true WHERE id = :id AND added_at IS NOT NULL"), {"id": row_id}))

    @staticmethod
    def _changed(result) -> None:
        if not result.rowcount:
            raise LookupError(NOT_IN_LIBRARY)

    def remove(self, row_id: int) -> MediaModel:
        """Take a model out of the library. What it already made stays."""
        row = self.get(row_id)
        if row.provider == "local-video":
            raise MediaModelInUse(f"{row.display_name} is installed on this computer. Remove it in Studio → Video.")
        current = self.default(row.kind)
        if current and current.id == row_id:
            raise MediaModelInUse(f"{row.display_name} is the default {WORD[row.kind]} model. "
                                  "Pick another default before removing it.")
        with self._engine().begin() as conn:
            changed = conn.execute(text(
                "UPDATE media_models SET added_at = NULL WHERE id = :id AND NOT is_default"), {"id": row_id})
        if not changed.rowcount:
            raise MediaModelInUse(f"{row.display_name} just became the default. Pick another before removing it.")
        return row

    # ------------------------------------------------------------------
    # What the provider says now
    # ------------------------------------------------------------------

    def note_list(self, provider: str, kind: str, listed: list[ListedModel]) -> None:
        """Bring the rows of one provider in line with the list it just returned."""
        if not listed:
            return  # An empty answer says nothing about any one model.
        by_name = {name: model for model in listed for name in (*model.aliases, model.model_id)}
        now = datetime.now(timezone.utc)
        rows = self.rows(provider=provider, added_only=False)
        with self._engine().begin() as conn:
            for row in rows:
                if row.kind != kind:
                    continue
                found = by_name.get(row.model_id)
                if found is None:
                    conn.execute(text("UPDATE media_models SET checked_at = :now,"
                                      " gone_at = COALESCE(gone_at, :now) WHERE id = :id"),
                                 {"id": row.id, "now": now})
                    continue
                conn.execute(text("""
                    UPDATE media_models SET checked_at = :now, gone_at = NULL, price_usd = :price,
                        shutdown_date = :ends, image_input = COALESCE(:image_input, image_input)
                    WHERE id = :id
                """), {"id": row.id, "now": now, "price": found.price_usd, "ends": found.shutdown_date,
                       "image_input": found.image_input})


def spaced_gpt(name: str) -> str:
    """The app's one spelling, "GPT 6.3 Astra", for a list that writes "GPT-6.3 Astra" (TASK-4306)."""
    return re.sub(r"\bGPT-(?=\w)", "GPT ", name)


def display_name(model_id: str) -> str:
    """``grok-imagine-image-2.0`` as "Grok Imagine Image 2.0"; the user can rename it."""
    return " ".join("GPT" if word == "gpt" else word[:1].upper() + word[1:]
                    for word in model_id.replace("_", "-").split("-") if word) or model_id


async def fetch_list(provider: str, kind: str) -> list[ListedModel]:
    """What this key can use now, newest answer noted on the library's own rows."""
    client = media_provider_registry.create_client(provider, kind)
    try:
        listed = await asyncio.wait_for(client.list_models(kind), LIST_TIMEOUT)
    finally:
        await client.close()
    await asyncio.to_thread(MediaModelStore().note_list, provider, kind, listed)
    return listed


async def refresh_stale(rows: list[MediaModel]) -> bool:
    """Ask each keyed provider again when its answer is old. True when anything was read.

    A provider that can't be reached leaves its rows as they were.
    """
    limit = datetime.now(timezone.utc) - LIST_MAX_AGE
    due = []
    for provider in sorted({m.provider for m in rows if m.checked_at is None or m.checked_at < limit}):
        asked = _last_asked.get(provider)
        if asked is not None and time.monotonic() - asked < RETRY_SECONDS:
            continue
        if provider in availability.PROVIDER_KEYS and await asyncio.to_thread(
                availability.provider_configured, provider):
            _last_asked[provider] = time.monotonic()
            due += [(provider, kind) for kind in KINDS if any(m.provider == provider and m.kind == kind for m in rows)]
    answers = await asyncio.gather(*(fetch_list(*one) for one in due), return_exceptions=True)
    for (provider, kind), answer in zip(due, answers):
        if isinstance(answer, BaseException):
            logger.warning("%s %s model list not refreshed: %s", provider, kind, type(answer).__name__)
    return any(not isinstance(answer, BaseException) for answer in answers)


async def raise_if_dropped(chosen: MediaModel, error: Exception) -> None:
    """After a refused generation: say so when the reason is that the model is gone."""
    if (not isinstance(error, httpx.HTTPStatusError) or error.response.status_code not in (400, 403, 404, 410)
            or blocked_by_safety(error)):
        return
    try:
        await fetch_list(chosen.provider, chosen.kind)
        now = await asyncio.to_thread(MediaModelStore().get, chosen.id)
    except Exception as failure:  # noqa: BLE001 - the provider's own refusal is reported instead
        logger.warning("Could not check whether %s was dropped: %s", chosen.model_id, type(failure).__name__)
        return
    if now.gone:
        raise MediaModelGone(now.gone_message()) from error
