"""Stand-ins for the settings resolver: stored values over the real defaults."""

from llm_bawt.runtime_settings import configured_default
from llm_bawt.utils.config import Config


def settings_reader(values=None):
    """``resolve(key)`` for a bot whose only stored settings are ``values``."""
    stored = values or {}
    return lambda key: stored[key] if key in stored else configured_default(Config(_env_file=None), key)[0]
