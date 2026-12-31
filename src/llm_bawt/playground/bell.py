"""Bell entries for Playground artifacts; best-effort.

An artifact in Trash or deleted forever has no entry: opening it would only
show an error (TASK-4997). Restoring one brings back the artifact, not its entry.

BawtHub's internal route upserts on the artifact id, so a retry can't add a
second entry. A new version is posted with its ``revision``: BawtHub adds no
entry for it, and puts an approved item back on the home page's Look at list
(TASK-4144). Logs carry the artifact id and a status, never the title.
"""
from __future__ import annotations

import logging
import threading
from itertools import batched

import httpx
from agent_bridge.shared_tls import shared_tls

from ..bawthub_auth import service_auth
from ..integrations import notify_bell
from ..service_urls import internal_url
from .store import PlaygroundStore

logger = logging.getLogger(__name__)

BELL_PATH = "/internal/notifications/playground"
REMOVE_PATH = "/internal/notifications/playground/remove"
REMOVE_BATCH = 500  # BawtHub's cap per call
LINK = "/media/playground"  # BawtHub pins the bell link to this page regardless


def artifact_link(artifact_id: str) -> str:
    """App path that opens one artifact in the Playground (TASK-3034)."""
    return f"{LINK}?open={artifact_id}"


async def record_artifact_bell(http: httpx.AsyncClient, *, artifact_id: str, bot_id: str,
                               user_id: str, sender: str, title: str, revision: int) -> bool:
    body = {"artifactId": artifact_id, "botId": bot_id, "userId": user_id,
            "title": f"{sender} sent you an artifact", "message": title, "link": LINK,
            "revision": revision}
    try:
        response = await http.post(BELL_PATH, json=body)
    except httpx.HTTPError as error:
        logger.warning("playground bell %s not recorded: %s", artifact_id, type(error).__name__)
        return False
    if not response.is_success:
        logger.warning("playground bell %s not recorded: HTTP %s", artifact_id,
                       response.status_code)
        return False
    return True


def bell_http() -> httpx.AsyncClient:
    return notify_bell.bell_http()


class BellCleaner:
    """Removes the entries of artifacts that are in Trash or deleted forever.

    It works from what the store holds, not from one action, so the scheduled
    sweep repairs a failed call and clears entries older than this rule.
    """

    def __init__(self, store: PlaygroundStore):
        self._store = store
        self._removed: set[str] = set()
        self._lock = threading.Lock()

    def run(self) -> None:
        with self._lock:
            by_user: dict[str, list[str]] = {}
            for artifact_id, user_id in self._store.gone().items():
                if artifact_id not in self._removed:
                    by_user.setdefault(user_id, []).append(artifact_id)
            if not by_user:
                return
            try:
                with remove_http() as http:
                    for user_id, ids in by_user.items():
                        for chunk in batched(ids, REMOVE_BATCH):
                            http.post(REMOVE_PATH, json={"userId": user_id, "artifactIds": chunk}).raise_for_status()
                            self._removed.update(chunk)
            except httpx.HTTPError as error:  # the next sweep tries again
                logger.warning("playground bell entries not removed: %s", type(error).__name__)


def remove_http() -> httpx.Client:
    return httpx.Client(verify=shared_tls(), base_url=internal_url(), timeout=5.0, auth=service_auth())
