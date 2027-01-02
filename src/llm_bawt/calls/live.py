"""The voice server's list of calls in progress. Blocking."""
from __future__ import annotations


def live_calls(asked_by: str, *, timeout: float) -> list[dict]:
    """Every open call: ``bot_id``, ``user_id``, ``connected_at`` and ``game``. Raises if it can't be read."""
    import httpx
    from agent_bridge.shared_tls import shared_tls

    from llm_bawt.bawthub_auth import service_auth
    from llm_bawt.service_urls import web_url

    response = httpx.get(web_url() + "/api/v1/internal/voice/sessions", headers={"X-Agent-Cron": asked_by},
                         verify=shared_tls(), timeout=timeout, auth=service_auth())
    response.raise_for_status()
    return response.json()["sessions"]
