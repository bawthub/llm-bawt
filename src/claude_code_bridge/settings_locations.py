"""Where users connect model provider keys, for bridge error messages.

The bridge can't import the llm_bawt application package, so this mirrors
llm_bawt.settings_locations.MODELS_SETTINGS; a test keeps the two equal.
"""

MODELS_SETTINGS = "Settings → Models (/settings/models)"

__all__ = ["MODELS_SETTINGS"]
