"""What the bridge's two local model clients share."""

from __future__ import annotations

from llm_bawt.clients.base import LLMClient


class LocalClient(LLMClient):
    """A client for a model this bridge loads itself.

    Its limits come from the definition the loader fetched for it. The base
    class looks them up by alias in the bridge's own catalog copy, which is
    read once at startup and misses models added or edited since (TASK-4337).
    """

    @property
    def effective_max_tokens(self) -> int:
        own = self.model_definition.get("max_tokens")
        return int(own) if own is not None else super().effective_max_tokens

    @property
    def effective_context_window(self) -> int:
        own = self.model_definition.get("context_window")
        return int(own) if own is not None else super().effective_context_window
