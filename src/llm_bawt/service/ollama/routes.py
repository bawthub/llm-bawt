"""One Ollama server, two routes (TASK-3734).

Ollama serves chat bots on its OpenAI surface (``ollama``) and agent bots on
its Anthropic surface (``ollama-anthropic``). A model on the server works on
both, so the catalog keeps the two routes in step: adding, editing or removing
one does the same to the other, they share one server address, and a hand-made
agent access for the same server is folded into ``ollama-anthropic``.

It also keeps each model's context window at what the server really serves.
Ollama reports that only for a model with ``num_ctx`` or one that is loaded; a
window it can't report yet is a cautious estimate, marked with
``serving_config.context_estimated`` and replaced once the model has loaded.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from sqlalchemy import text

from ...providers.ollama import (
    ACCESS_PATH_KEY,
    AGENT_ACCESS_PATH_KEY,
    OllamaUrlError,
    normalize_server_url,
    write_path_url,
)

logger = logging.getLogger(__name__)

PAIR = (ACCESS_PATH_KEY, AGENT_ACCESS_PATH_KEY)

#: Window assumed until the server reports one: Ollama's own default on a
#: 24-48 GB GPU. Its default below 24 GB (4,096) can't hold an agent's prompt.
ESTIMATED_CONTEXT = 32_768


def _root(url: str | None) -> str | None:
    try:
        return normalize_server_url(url or "")
    except OllamaUrlError:
        return None


def add_twin(conn: Any, model_id: int | None = None) -> int:
    """Give Ollama models (or just ``model_id``) the route they lack; rows added."""
    return conn.execute(text("""
        INSERT INTO model_endpoints
            (model_id, access_path_id, upstream_model_id, serving_config,
             context_window_override, tool_support_override, pricing, created_at, updated_at)
        SELECT e.model_id, twin.id, e.upstream_model_id, e.serving_config,
               e.context_window_override, e.tool_support_override, e.pricing, NOW(), NOW()
          FROM model_endpoints e
          JOIN access_paths a ON a.id = e.access_path_id AND a.key IN (:chat, :agent)
          JOIN access_paths twin ON twin.key IN (:chat, :agent) AND twin.key <> a.key
         WHERE e.upstream_model_id IS NOT NULL
           AND (CAST(:model_id AS bigint) IS NULL OR e.model_id = :model_id)
        ON CONFLICT (model_id, access_path_id) DO NOTHING
    """), {"chat": ACCESS_PATH_KEY, "agent": AGENT_ACCESS_PATH_KEY, "model_id": model_id}).rowcount


def twin_of(conn: Any, endpoint_id: int) -> tuple[int, str] | None:
    """``(endpoint id, access key)`` of the same Ollama model's other route."""
    row = conn.execute(text("""
        SELECT t.id, ta.key FROM model_endpoints e
          JOIN access_paths a ON a.id = e.access_path_id AND a.key IN (:chat, :agent)
          JOIN model_endpoints t ON t.model_id = e.model_id AND t.id <> e.id
          JOIN access_paths ta ON ta.id = t.access_path_id AND ta.key IN (:chat, :agent)
         WHERE e.id = :id
    """), {"chat": ACCESS_PATH_KEY, "agent": AGENT_ACCESS_PATH_KEY, "id": endpoint_id}).first()
    return (int(row[0]), str(row[1])) if row else None


def lock_pair(conn: Any, model_id: int) -> None:
    """Lock both routes in one order: the editor saves them at the same time."""
    conn.execute(text("""
        SELECT e.id FROM model_endpoints e JOIN access_paths a ON a.id = e.access_path_id
         WHERE e.model_id = :model_id AND a.key IN (:chat, :agent) ORDER BY e.id FOR UPDATE OF e
    """), {"chat": ACCESS_PATH_KEY, "agent": AGENT_ACCESS_PATH_KEY, "model_id": model_id}).all()


_SHARED_COLUMNS = {
    "upstream_model_id": ":value", "context_window_override": ":value", "tool_support_override": ":value",
    "serving_config": "CAST(:value AS jsonb)", "pricing": "CAST(:value AS jsonb)",
}


def copy_edit_to_twin(conn: Any, before: Any, after: Any) -> None:
    """Apply what an edit changed on one Ollama route to the model's other one."""
    twin = twin_of(conn, after["id"])
    if twin is None:
        return
    for column, bind in _SHARED_COLUMNS.items():
        value = after[column]
        if value == before[column]:
            continue
        if isinstance(value, dict):
            value = json.dumps(value)
        conn.execute(text(f"UPDATE model_endpoints SET {column} = {bind}, updated_at = NOW() WHERE id = :id"),
                     {"id": twin[0], "value": value})


def share_server(conn: Any, base_url: str | None) -> None:
    """Point both routes at the server one of them was just given."""
    root = _root(base_url)
    if root or not base_url:
        write_path_url(conn, f"{root}/v1" if root else None)


def note_chosen_window(access_key: str, serving: dict[str, Any], window: int | None, previous: int | None) -> dict[str, Any]:
    """A window someone just set is a choice, not an estimate to raise later."""
    if access_key in PAIR and window is not None and window != previous:
        return {**serving, "context_estimated": False}
    return serving


def _fold_duplicate_accesses(conn: Any) -> list[str]:
    """Move every other local agent access on Ollama's server into ``ollama-anthropic``."""
    rows = conn.execute(text("""
        SELECT id, key, base_url, system_prompt_overrides FROM access_paths
         WHERE vendor = 'local' AND protocol = 'anthropic-messages' AND base_url IS NOT NULL
           AND key <> 'llama-server'
    """)).mappings().all()
    keep = next((row for row in rows if row["key"] == AGENT_ACCESS_PATH_KEY), None)
    root = _root(keep["base_url"]) if keep else None
    if keep is None or root is None:
        return []
    folded = []
    for old in rows:
        if old["id"] == keep["id"] or _root(old["base_url"]) != root:
            continue
        if old["system_prompt_overrides"] and old["system_prompt_overrides"] != keep["system_prompt_overrides"]:
            logger.warning("Access %s has its own prompt overrides; not merging it into Ollama", old["key"])
            continue
        ids = {"old": old["id"], "keep": keep["id"]}
        clash = conn.execute(text("""
            SELECT m.key FROM model_endpoints e JOIN models m ON m.id = e.model_id
              JOIN model_endpoints k ON k.model_id = e.model_id AND k.access_path_id = :keep
             WHERE e.access_path_id = :old
               AND COALESCE(e.upstream_model_id, m.key) <> COALESCE(k.upstream_model_id, m.key)
        """), ids).scalars().all()
        if clash:
            logger.warning("Access %s runs a different Ollama model than Ollama's own route for %s; not merging it",
                           old["key"], ", ".join(clash))
            continue
        # Settings name a route as "model@access".
        conn.execute(text("""
            UPDATE runtime_settings s
               SET value_json = to_json(m.key || '@' || CAST(:keep_key AS text))::text, updated_at = NOW()
              FROM model_endpoints e JOIN models m ON m.id = e.model_id
             WHERE e.access_path_id = :old
               AND s.value_json = to_json(m.key || '@' || CAST(:old_key AS text))::text
        """), {**ids, "old_key": old["key"], "keep_key": AGENT_ACCESS_PATH_KEY})
        # A model already on both: its bots move to the kept route.
        for column in ("endpoint_id", "secondary_endpoint_id"):
            conn.execute(text(f"""
                UPDATE bot_profiles b SET {column} = k.id
                  FROM model_endpoints e
                  JOIN model_endpoints k ON k.model_id = e.model_id AND k.access_path_id = :keep
                 WHERE e.access_path_id = :old AND b.{column} = e.id
            """), ids)
        conn.execute(text("""
            DELETE FROM model_endpoints e USING model_endpoints k
             WHERE e.access_path_id = :old AND k.access_path_id = :keep AND k.model_id = e.model_id
        """), ids)
        # The rest keep their endpoint id, so bots on them don't change at all.
        conn.execute(text("UPDATE model_endpoints SET access_path_id = :keep, updated_at = NOW()"
                          " WHERE access_path_id = :old"), ids)
        conn.execute(text("DELETE FROM access_paths WHERE id = :old"), ids)
        folded.append(str(old["key"]))
    return folded


def sync_routes(engine: Any) -> dict[str, Any]:
    """Startup pass: fold duplicate accesses, repair and complete route pairs."""
    with engine.begin() as conn:
        folded = _fold_duplicate_accesses(conn)
        # Editing a model used to blank the Ollama name on its chat route.
        named = conn.execute(text("""
            UPDATE model_endpoints e SET upstream_model_id = t.upstream_model_id, updated_at = NOW()
              FROM model_endpoints t, access_paths a, access_paths ta
             WHERE a.id = e.access_path_id AND a.key IN (:chat, :agent) AND e.upstream_model_id IS NULL
               AND ta.id = t.access_path_id AND ta.key IN (:chat, :agent)
               AND t.model_id = e.model_id AND t.id <> e.id AND t.upstream_model_id IS NOT NULL
        """), {"chat": ACCESS_PATH_KEY, "agent": AGENT_ACCESS_PATH_KEY}).rowcount
        added = add_twin(conn)
    return {"folded": folded, "named": named, "added": added}


def _tagged(name: str) -> str:
    return (name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest").lower()


def loaded_windows(root: str, headers: dict[str, str]) -> dict[str, int]:
    """Real window of each model loaded right now, from ``/api/ps``."""
    try:
        response = httpx.get(f"{root}/api/ps", headers=headers, timeout=5.0)
        response.raise_for_status()
        models = response.json().get("models") or []
        return {
            _tagged(str(item["name"])): item["context_length"]
            for item in models
            if item.get("name") and isinstance(item.get("context_length"), int) and item["context_length"] > 0
        }
    except (httpx.HTTPError, ValueError, AttributeError, TypeError):
        return {}


def served_window(
    root: str, headers: dict[str, str], name: str, loaded: dict[str, int], maximum: int | None = None,
) -> tuple[int, bool, int | None] | None:
    """``(window, estimated, model maximum)``, or None when the server didn't answer.

    A loaded model's own report wins, then its ``num_ctx``. Without either the
    window is the server's default, which Ollama doesn't expose, so it is
    :data:`ESTIMATED_CONTEXT` (or the model's maximum when that is smaller).
    """
    try:
        response = httpx.post(f"{root}/api/show", json={"model": name}, headers=headers, timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        info = payload.get("model_info") or {}
        parameters = str(payload.get("parameters") or "")
        items = list(info.items())
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    maximum = next(
        (v for k, v in items if k.endswith(".context_length") and isinstance(v, int) and v > 0), maximum,
    )
    live = loaded.get(_tagged(name))
    if live:
        return live, False, maximum
    for line in parameters.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "num_ctx" and parts[1].isdigit() and int(parts[1]) > 0:
            return min(int(parts[1]), maximum or int(parts[1])), False, maximum
    if maximum and maximum <= ESTIMATED_CONTEXT:
        return maximum, True, maximum
    return ESTIMATED_CONTEXT, True, maximum


def _store_window(
    conn: Any, model_id: int, name: str, window: int | None, estimated: bool, guess: int,
) -> None:
    """Mark the model's Ollama routes to ``name`` as checked, and set their window when given.

    A route's own smaller override is someone's choice and stays; only ``guess``,
    the estimate stored here earlier, is ever raised.
    """
    params = {"model": model_id, "name": name, "window": window, "guess": guess, "estimated": estimated,
              "chat": ACCESS_PATH_KEY, "agent": AGENT_ACCESS_PATH_KEY}
    shared = conn.execute(text("""
        SELECT EXISTS (SELECT 1 FROM model_endpoints e JOIN access_paths a ON a.id = e.access_path_id
                        WHERE e.model_id = :model
                          AND (a.key NOT IN (:chat, :agent) OR e.upstream_model_id IS DISTINCT FROM :name))
    """), params).scalar_one()
    override = "e.context_window_override"
    if window is not None:
        if not shared:
            conn.execute(text("UPDATE models SET default_context_window = :window, updated_at = NOW()"
                              " WHERE id = :model"), params)
        # A model with other routes keeps its own default; only these routes differ.
        override = f"""CASE WHEN e.context_window_override < :window
                             AND NOT (e.context_window_override = :guess
                                      AND COALESCE(e.serving_config ->> 'context_estimated', '') = 'true')
                            THEN e.context_window_override
                            ELSE {"CAST(:window AS integer)" if shared else "NULL"} END"""
    conn.execute(text(f"""
        UPDATE model_endpoints e
           SET serving_config = e.serving_config || jsonb_build_object('context_estimated', CAST(:estimated AS boolean)),
               context_window_override = {override}, updated_at = NOW()
          FROM access_paths a
         WHERE a.id = e.access_path_id AND a.key IN (:chat, :agent)
           AND e.model_id = :model AND e.upstream_model_id = :name
    """), params)


def settle_windows(config: Any) -> int:
    """Correct saved Ollama windows the server can now vouch for; models changed.

    Covers models never checked (saved before this existed) and estimates whose
    model is loaded. Only reads from the server, and only when a row needs it.
    """
    from ..dependencies import get_model_catalog_engine
    from ..maintenance_default import _reload_catalog
    from ...providers.ollama import access_server

    engine = get_model_catalog_engine(config)
    if engine is None:
        return 0
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT m.id, e.upstream_model_id AS name,
                   MAX(COALESCE(e.context_window_override, m.default_context_window)) AS current,
                   BOOL_AND(e.serving_config ? 'context_estimated') AS checked
              FROM model_endpoints e
              JOIN models m ON m.id = e.model_id
              JOIN access_paths a ON a.id = e.access_path_id
             WHERE a.key IN (:chat, :agent) AND e.upstream_model_id IS NOT NULL
               AND COALESCE(e.serving_config ->> 'context_estimated', 'true') = 'true'
             GROUP BY m.id, e.upstream_model_id ORDER BY m.id
        """), {"chat": ACCESS_PATH_KEY, "agent": AGENT_ACCESS_PATH_KEY}).mappings().all()
    if not rows:
        return 0
    root, headers = access_server(config, ACCESS_PATH_KEY)
    loaded = loaded_windows(root, headers)
    changed = 0
    for row in rows:
        if row["checked"] and _tagged(row["name"]) not in loaded:
            continue
        served = served_window(root, headers, row["name"], loaded)
        if served is None:
            continue
        window, estimated, maximum = served
        guess = min(ESTIMATED_CONTEXT, maximum or ESTIMATED_CONTEXT)
        # A smaller saved window is someone's choice and always safe, unless it
        # is our own earlier estimate. A new estimate replaces only a window
        # copied from the model's maximum.
        if row["current"] <= window and not (row["checked"] and row["current"] == guess):
            window, estimated = None, False
        elif not row["checked"] and estimated and row["current"] != maximum:
            window = None
        with engine.begin() as conn:
            _store_window(conn, row["id"], row["name"], window, estimated, guess)
        logger.info("Ollama model %s: context window %s (estimated=%s)", row["name"], window or "kept", estimated)
        changed += 1
    if changed:
        _reload_catalog(config)
    return changed
