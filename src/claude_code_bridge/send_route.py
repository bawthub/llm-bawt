"""Where one turn's requests go: its model, credential and egress."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

from .native_auth import NativeAuthRoute, resolve_native_route
from .secondary_fallback import egress_domain

logger = logging.getLogger("claude_code_bridge.bridge")


@dataclass(frozen=True)
class TurnRoute:
    """One attempt's route. Every retry of a turn reuses it (TASK-1295);
    only the quota flip (TASK-2836) replaces it."""

    model: str
    access_path: str | None
    # The proxy adapter this route uses; None = Anthropic-direct.
    proxy_provider: str | None
    native_route: NativeAuthRoute | None = None
    # Credential failures map to the Claude reconnect only when the turn
    # actually authenticates with the Claude subscription.
    claude_subscription: bool = False

    @property
    def use_proxy(self) -> bool:
        return self.proxy_provider is not None

    def idle_timeout(self, default: float) -> float:
        """How long the turn may stay silent. A model on the user's own computer can spend
        minutes reading its first prompt, so it gets as long as its proxy adapter waits."""
        if self.proxy_provider != "local":
            return default
        from .proxy.adapters.local import LocalAdapter

        return max(default, LocalAdapter.stream_idle_timeout)

    @classmethod
    def plan(cls, bridge: Any, model: str, access_path: str | None) -> TurnRoute:
        """The route before its credential is checked, so a failure in
        :meth:`resolve` is still reported against the right provider."""
        provider = (
            bridge._model_provider_prefix(model) if bridge.proxy.base_url is not None else None
        )
        return cls(model, access_path, provider, claude_subscription=provider is None)

    def resolve(self, access_path_provider: str | None) -> TurnRoute:
        """Pick the native credential; an unknown or inconsistent path raises."""
        native_route = resolve_native_route(
            self.access_path, proxy_provider=self.proxy_provider,
            access_path_provider=access_path_provider,
        )
        return replace(
            self, native_route=native_route,
            claude_subscription=native_route is not None and native_route.claude_subscription,
        )

    def secondary(self, bridge: Any, request_id: str, target: dict) -> TurnRoute | None:
        """The planned quota-fallback route, or ``None`` when the resumed
        transcript would cross providers."""
        route = TurnRoute.plan(bridge, target["model"], target.get("access_path"))
        if egress_domain(route.proxy_provider) != egress_domain(self.proxy_provider):
            logger.warning(
                "Quota fallback skipped for %s: secondary egress %s differs from %s",
                request_id, egress_domain(route.proxy_provider),
                egress_domain(self.proxy_provider),
            )
            return None
        return route


__all__ = ["TurnRoute"]
