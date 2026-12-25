"""Where this installation's BawtHub and app answer, for server-side callers.

Every caller reads the address here, so one setting moves all of them. A value
in ``.env`` counts outside Docker too, as it does for ``Config``.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache

WEB_URL_ENV = "LLM_BAWT_TASK_API_URL"
INTERNAL_URL_ENV = "BAWTHUB_TASK_ASSOCIATION_INTERNAL_URL"
APP_URL_ENV = "LLM_BAWT_APP_BASE_URL"
# Names these addresses had before, read for one more release.
OLD_WEB_URL_ENVS = ("BAWTHUB_UPLOADS_INTERNAL_URL",)
OLD_INTERNAL_URL_ENVS = (
    "BAWTHUB_COMMIT_EVIDENCE_URL",
    "BAWTHUB_REPO_WORKSPACES_URL",
    "BAWTHUB_NOTIFICATIONS_INTERNAL_URL",
)
DEFAULT_WEB_URL = "http://frontend-prod:3000"
DEFAULT_INTERNAL_URL = "http://frontend-prod:3002"
DEFAULT_APP_URL = "http://localhost:8642"

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _dotenv() -> dict[str, str | None]:
    # Imported here: the agent bridges load this module to know the app's
    # address, and their install has neither package. Theirs is the environment.
    try:
        from dotenv import dotenv_values

        from .utils.config import DOTENV_PATH
    except ModuleNotFoundError:
        return {}
    return dotenv_values(DOTENV_PATH) if DOTENV_PATH.is_file() else {}


def _setting(name: str) -> str:
    return (os.environ.get(name) or _dotenv().get(name) or "").strip()


@lru_cache(maxsize=None)
def _warn_old_name(old: str, name: str) -> None:
    logger.warning("%s is an old setting name and stops working next release; set %s instead", old, name)


def _address(name: str, default: str, old_names: tuple[str, ...] = ()) -> str:
    value = _setting(name)
    if not value:
        for old in old_names:
            value = _setting(old)
            if value:
                _warn_old_name(old, name)
                break
    return (value or default).rstrip("/")


def web_url() -> str:
    """BawtHub's web server: task API and uploads."""
    return _address(WEB_URL_ENV, DEFAULT_WEB_URL, OLD_WEB_URL_ENVS)


def internal_url() -> str:
    """BawtHub's internal listener, for service-token routes under ``/internal``."""
    return _address(INTERNAL_URL_ENV, DEFAULT_INTERNAL_URL, OLD_INTERNAL_URL_ENVS)


def app_url() -> str:
    """This app's own API, for tools running beside it."""
    return _address(APP_URL_ENV, DEFAULT_APP_URL)
