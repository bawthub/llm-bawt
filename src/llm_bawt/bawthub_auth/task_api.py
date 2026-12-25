"""Where BawtHub's task API answers; every caller builds its URL from here."""

from __future__ import annotations

import os

from ..utils.config import DEFAULT_TASK_API_URL

API_PREFIX = "/api/tasks"


def task_api_url() -> str:
    """BawtHub's base URL, without a trailing slash."""
    return os.getenv("LLM_BAWT_TASK_API_URL", DEFAULT_TASK_API_URL).rstrip("/")
