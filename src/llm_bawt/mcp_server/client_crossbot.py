"""Cross-bot aggregate message search for the memory client (TASK-1222)."""

from __future__ import annotations

from typing import Any

from llm_bawt.bot_access import BotPolicyResolver
from llm_bawt.bot_access.context import bind_bot_access

from .client_runtime import _run_async


class MemoryClientCrossBotMixin:
    """Read-only message search across bot namespaces."""

    def _embedded_crossbot(self, method: str, **kwargs):
        storage = self._get_storage()

        async def invoke():
            access = await BotPolicyResolver(storage._require_engine()).resolve(self._service_principal.caller())
            with bind_bot_access(access):
                return await getattr(storage, method)(**kwargs)

        return _run_async(invoke())

    # -------------------------------------------------------------------------
    # Cross-bot Aggregate Search
    # -------------------------------------------------------------------------

    def search_all_messages(
        self,
        query: str,
        n_results: int = 10,
        role_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Full-text search across ALL bots' message histories.

        Returns results tagged with ``source`` (bot_id).
        """
        self._ensure_initialized()

        if self.server_url:
            return self._call_server("messages_search_all", {
                "query": query,
                "n_results": n_results,
                "role_filter": role_filter,
            })

        return self._embedded_crossbot(
            "search_all_messages", query=query, n_results=n_results, role_filter=role_filter,
        )
