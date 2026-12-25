"""How large an uploaded file may be."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

#: Default cap for non-image files (TASK-847). Override with
#: ``LLM_BAWT_MAX_FILE_UPLOAD_BYTES``. The body is buffered in memory, so
#: keep this in the "large log / small video" range, not "disk image".
DEFAULT_MAX_FILE_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB


def max_file_upload_bytes() -> int:
    """Cap for ``file``-kind uploads; env-tunable, read per request."""
    raw = os.environ.get("LLM_BAWT_MAX_FILE_UPLOAD_BYTES", "").strip()
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            logger.warning("LLM_BAWT_MAX_FILE_UPLOAD_BYTES=%r is not an int; using default", raw)
    return DEFAULT_MAX_FILE_UPLOAD_BYTES
