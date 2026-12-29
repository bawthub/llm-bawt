"""The web search settings and their sources (TASK-4679), for the Search settings page.

``GET`` lists every source in the registry, so a new one needs nothing here. A save or a
source test reaches every open window as ``search_settings_changed``, with the settings.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ...model_catalog import ModelResolutionError
from ...runtime_settings import RuntimeSettingsStore, resolve_job_model
from ...search.base import SearchProvider
from ...search.factory import PROVIDERS, get_search_unavailable_reason, provider_credentials, usable
from ...search.multi import search_all_detailed
from ...search.settings import MODEL_KEY, SETTING_KEY, forget_outcome, outcomes, search_settings, sources_changed
from ..background_clients import resolve_background_model
from ..dependencies import get_service
from .service_auth import NO_STORE, read_body, require_service_token

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/search", tags=["Search"])
_WRITE = [Depends(require_service_token)]
TEST_QUERY = "weather"


class SettingsWrite(BaseModel):
    """Only what changes."""
    model_config = ConfigDict(extra="forbid", strict=True)
    default_depth: Literal["deep", "quick"] | None = None
    x_mode: Literal["off", "asked", "news"] | None = None
    #: Empty follows the utility model.
    sort_model: str | None = Field(default=None, max_length=200)
    sources: dict[str, bool] | None = None


def _view(config: Any) -> dict[str, Any]:
    settings, tried = search_settings(config), outcomes(config)
    chosen = resolve_job_model(config, MODEL_KEY) or ""

    def source(provider: SearchProvider) -> dict[str, Any]:
        about, last = PROVIDERS[provider], tried.get(provider.value)
        return {
            "id": provider.value, "label": about.label, "description": about.description,
            "setup_url": about.setup_url, "needs_key": about.credentials is not None, "paid": about.paid,
            "connected": about.credentials is None or bool(provider_credentials(config, provider)),
            "enabled": settings.on(provider.value),
            "working": None if last is None else not last.get("error"),
            "last_error": last.get("error") if last else None,
            "last_checked_at": last.get("at") if last else None,
        }

    return {
        "default_depth": settings.default_depth, "x_mode": settings.x_mode, "sort_model": chosen,
        "sort_model_in_use": chosen or resolve_job_model(config, "maintenance_model"),
        "providers": [source(provider) for provider in PROVIDERS],
    }


async def _publish(view: dict[str, Any]) -> None:
    subscriber = getattr(get_service(), "_redis_subscriber", None)
    if subscriber is None:
        return
    try:
        await subscriber.publish_global_config_event({"_type": "search_settings_changed", "settings": view})
    except Exception:  # noqa: BLE001 - the change is saved; windows read it again on reconnect
        logger.warning("search_settings_changed publish failed", exc_info=True)


@router.get("/settings")
def read_settings() -> dict[str, Any]:
    return _view(get_service().config)


def _save(config: Any, change: SettingsWrite) -> dict[str, Any]:
    known = {provider.value for provider in PROVIDERS}
    sources = change.sources or {}
    if unknown := sorted(set(sources) - known):
        raise HTTPException(422, f"Unknown search source: {unknown[0][:40]}", headers=NO_STORE)
    if SearchProvider.X.value in sources:
        raise HTTPException(422, "X is set with x_mode, not a switch.", headers=NO_STORE)
    model = (change.sort_model or "").strip()
    try:
        known_model = not model or resolve_background_model(config, model)
    except ModelResolutionError:
        raise HTTPException(422, "That model can't sort search results. Pick another.", headers=NO_STORE) from None
    if not known_model:
        raise HTTPException(422, "That model isn't in the model list.", headers=NO_STORE)
    stored = search_settings(config).stored()
    off = set(stored["off"]) - {name for name, on in sources.items() if on}
    stored |= {"off": sorted(off | {name for name, on in sources.items() if not on}),
               **{name: value for name in ("default_depth", "x_mode") if (value := getattr(change, name))}}
    writes = [("global", "*", SETTING_KEY, stored)]
    if change.sort_model is not None:
        writes.append(("global", "*", MODEL_KEY, model))
    RuntimeSettingsStore(config).set_values(writes)
    sources_changed(config)
    return _view(config)


@router.put("/settings", dependencies=_WRITE)
async def write_settings(request: Request) -> dict[str, Any]:
    change = await read_body(request, SettingsWrite)
    view = await asyncio.to_thread(_save, get_service().config, change)
    await _publish(view)
    return view


@router.post("/providers/{provider_id}/test", dependencies=_WRITE)
async def test_provider(provider_id: str) -> dict[str, Any]:
    """One real search on this source, which a paid one bills. Its outcome is the source's new status."""
    try:
        provider = SearchProvider(provider_id)
    except ValueError:
        raise HTTPException(404, "Unknown search source", headers=NO_STORE) from None
    config = get_service().config
    if not await asyncio.to_thread(usable, config, provider):
        raise HTTPException(409, await asyncio.to_thread(get_search_unavailable_reason, config, provider),
                            headers=NO_STORE)
    forget_outcome(provider.value)
    await search_all_detailed(config, TEST_QUERY, providers=[provider], max_results=1)
    view = await asyncio.to_thread(_view, config)
    await _publish(view)
    return next(source for source in view["providers"] if source["id"] == provider.value)
