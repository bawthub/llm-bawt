"""Where users connect credentials in the BawtHub UI.

User- and bot-facing messages name these places, so keep them here: when a
settings page moves, change it once instead of grepping for stale copies.
"""

# Model provider accounts and API keys (OpenAI, xAI, Anthropic, OpenRouter, Kimi…).
MODELS_SETTINGS = "Settings → Models (/settings/models)"

# Non-model service accounts (web/news/social search, code hosting, deploy).
INTEGRATIONS_SETTINGS = "Settings → Integrations (/settings/integrations)"

# For code that handles both kinds and can't tell which one it has.
PROVIDER_SETTINGS = f"{MODELS_SETTINGS} or {INTEGRATIONS_SETTINGS}"

__all__ = ["MODELS_SETTINGS", "INTEGRATIONS_SETTINGS", "PROVIDER_SETTINGS"]
