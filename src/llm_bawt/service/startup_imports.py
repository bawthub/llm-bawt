"""Load every module of the app while it starts (TASK-3879, TASK-3995).

Much of the code imports what it needs inside functions. Where the app runs
from a live source folder, a module first loaded hours later can be newer than
the code around it and fail to import. Loading it on the first chat also froze
the serving loop for over a second.
"""

import logging
import pkgutil
from importlib import import_module

import llm_bawt

log = logging.getLogger(__name__)

#: openai defers these resources to their first use.
OPENAI_MODULES = ("openai.resources.chat.chat", "openai.resources.responses.responses")


def load_app_modules() -> None:
    """Import all of ``llm_bawt``. One that can't load here (an optional
    dependency this install lacks) is logged and fails only where it is used."""
    own = (module.name for module in pkgutil.walk_packages(llm_bawt.__path__, "llm_bawt.", onerror=_not_loaded))
    for name in (*own, *OPENAI_MODULES):
        if name.endswith("__main__"):
            continue
        try:
            import_module(name)
        except Exception:
            _not_loaded(name)


def _not_loaded(name: str) -> None:
    log.warning("Module %s did not load at startup", name, exc_info=True)
