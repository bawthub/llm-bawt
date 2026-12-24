# Keep package import side-effect free: the agent-bridge image installs this
# project with --no-deps, so bridges that import a light subpackage (e.g.
# llm_bawt.api_auth.outbound) must not drag in the client stack (rich, ...).
# That is the whole rule for bridge code: import a submodule rather than copy
# it, if it needs only what the bridge image installs
# (tests/test_bridge_venv_imports.py checks).
# OpenAIClient stays available as `llm_bawt.OpenAIClient`, loaded on first use.

from typing import TYPE_CHECKING

from . import secret_files as _secret_files

# TASK-2842: Compose mounts secrets as files and sets only NAME_FILE. Expose
# them as NAME before any setting or reader looks at the environment
# (standard library only, so this stays light for the bridges).
_secret_files.load()

if TYPE_CHECKING:
    from .clients.openai_client import OpenAIClient as OpenAIClient

__all__ = ["OpenAIClient"]


def __getattr__(name: str):
    if name == "OpenAIClient":
        from .clients.openai_client import OpenAIClient

        return OpenAIClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
