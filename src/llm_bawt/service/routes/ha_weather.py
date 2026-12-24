"""Home Assistant weather proxy route."""

import asyncio
import time
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls
from fastapi import APIRouter, Query

from ...integrations.ha_credentials import resolve_ha_credentials
from ..connection_secrets import ConnectionUnavailable
from ..dependencies import get_service

router = APIRouter()

# entity_id -> (fetched_at monotonic, result); expiry is per entity.
_cache: dict[str, tuple[float, Any]] = {}
_CACHE_TTL = 900  # 15 minutes


def _ha_credentials(config: Any) -> tuple[str | None, str | None]:
    """Read the authoritative Home Assistant connection, without env fallback."""
    credentials = resolve_ha_credentials(config)
    if credentials is not None:
        return credentials.base_url, credentials.token
    return None, None


@router.get("/v1/ha/weather", tags=["Home Assistant"])
async def get_ha_weather(entity_id: str = Query(default="weather.home")):
    """Fetch current weather state from Home Assistant."""
    now = time.monotonic()
    cache_key = entity_id
    cached = _cache.get(cache_key)
    if cached is not None and (now - cached[0]) < _CACHE_TTL:
        return cached[1]

    service = get_service()
    try:
        base_url, token = await asyncio.to_thread(_ha_credentials, service.config)
    except ConnectionUnavailable as error:
        return {"error": f"Home Assistant connection unavailable: {error.code}"}

    if not base_url or not token:
        return {"error": "Home Assistant not configured"}

    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=10) as client:
            resp = await client.get(
                f"{base_url}/api/states/{entity_id}",
                headers={"Authorization": f"Bearer {token}"},
            )
            if resp.status_code != 200:
                return {"error": f"HA returned {resp.status_code} for {entity_id}"}
            data = resp.json()
    except Exception as exc:
        return {"error": str(exc)}

    attrs = data.get("attributes", {})
    result = {
        "state": data.get("state", "unknown"),
        "temperature": attrs.get("temperature"),
        "temperature_unit": attrs.get("temperature_unit", "°F"),
        "apparent_temperature": attrs.get("apparent_temperature"),
        "humidity": attrs.get("humidity"),
        "wind_speed": attrs.get("wind_speed"),
        "wind_speed_unit": attrs.get("wind_speed_unit"),
        "friendly_name": attrs.get("friendly_name", entity_id),
    }

    _cache[cache_key] = (now, result)
    return result
