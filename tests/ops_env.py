"""The opaque environment names a container carries, for the source-state tests."""

from llm_bawt.ops.source_state import _env_refusals, raise_refusals


def classify_env(env: dict, mounts: dict, opaque_names: set) -> list:
    found: list = []
    opaque, _prefix_ok = _env_refusals(env, mounts, opaque_names, found)
    raise_refusals(found)
    return opaque
