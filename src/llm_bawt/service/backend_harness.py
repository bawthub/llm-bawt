"""Which harness an agent backend's bots run on an access path."""

from __future__ import annotations

from ..memory.model_catalog_migration import _derive_harness
from ..model_catalog import AccessPath, ProtocolCompatibility


def harness_for_agent_backend(agent_backend: str, access_path: AccessPath) -> str | None:
    """The harness an *agent_backend* bot would run on *access_path*, or None if it can't.

    The same derivation bot profiles use, so a path listed for a backend is a
    path a bot on that backend can be saved against.
    """
    harness = _derive_harness(agent_backend, access_path.vendor, access_path.protocol)
    return harness if ProtocolCompatibility.is_compatible(harness, access_path) else None
