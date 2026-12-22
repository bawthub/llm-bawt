"""A model provider's failure is never something the bot said (TASK-3772).

``LLMClient.query`` reports a provider failure as ``ERROR: ...`` text, which
background jobs classify by its prefix (maintenance fallback and health). A
chat must not save that text as a reply, so clients return it as
:class:`ProviderErrorText` and chat paths turn it into a failed turn.

Standard library only: clients, tools and the service all import it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypeVar

T = TypeVar("T")

_PROVIDER_MODULES = frozenset({"openai", "anthropic", "httpx", "httpcore"})


class ProviderErrorText(str):
    """An ``ERROR: ...`` result of ``query``: plain text to jobs, a failure to chats."""

    cause: BaseException | None

    def __new__(cls, text: str, cause: BaseException | None = None) -> "ProviderErrorText":
        self = super().__new__(cls, text)
        self.cause = cause
        return self


class FailedModelReply(RuntimeError):
    """A chat turn failed because the model gave no reply. The text is for the caller."""

    END_REASON = "upstream_error"


def reply_or_raise(reply: T) -> T:
    """``reply`` unchanged, unless it is a provider failure."""
    if isinstance(reply, ProviderErrorText):
        raise FailedModelReply(reply.removeprefix("ERROR: ")) from reply.cause
    return reply


@contextmanager
def provider_failures() -> Iterator[None]:
    """Report a provider SDK exception the same way as an ``ERROR:`` result."""
    try:
        yield
    except Exception as error:
        if type(error).__module__.split(".", 1)[0] not in _PROVIDER_MODULES:
            raise
        from ..clients.base import api_error_text

        raise FailedModelReply(f"Model provider error - {api_error_text(error)}") from error
