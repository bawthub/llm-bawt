"""BawtHub's release check tells open UIs its result moved (TASK-2532).

The BawtHub server checks the release feed on its own schedule and may store
a bell entry; it marks these topics over HTTP so connected clients refresh
Settings › Updates and the bell. The request carries nothing.
"""

from fastapi import APIRouter

from ..dependencies import get_service
from ..state_events import NOTIFICATIONS, RELEASE_UPDATES, mark

router = APIRouter()


@router.post("/v1/state/release-updates", status_code=204)
def release_updates_changed() -> None:
    try:
        mark(get_service(), RELEASE_UPDATES, NOTIFICATIONS)
    except RuntimeError:  # service not initialized (tests, CLI use)
        pass
