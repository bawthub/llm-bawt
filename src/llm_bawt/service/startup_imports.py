"""Load what the first chat needs while the app starts (TASK-3879)."""

from importlib import import_module

#: Imported lazily on the first chat otherwise, which froze the serving loop
#: for over a second. openai also defers its chat and responses resources to
#: their first use.
FIRST_CHAT_MODULES = (
    "llm_bawt.service.core",
    "openai.resources.chat.chat",
    "openai.resources.responses.responses",
)


def load_first_chat_modules() -> None:
    for name in FIRST_CHAT_MODULES:
        import_module(name)
