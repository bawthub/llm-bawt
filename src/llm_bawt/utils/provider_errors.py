"""A model provider's failure is an exception, never something the bot said.

Every client's ``query`` and ``query_bounded`` raise :class:`ProviderError`
(TASK-3772, TASK-3997), so no caller has to tell an error text from a reply.
Only the command line turns it into text.

Standard library only: clients, tools and the service all import it.
"""

from __future__ import annotations

from typing import Any, Iterator


class FailedModelReply(RuntimeError):
    """A chat turn failed because the model gave no reply. The text is for the caller."""


class ReplyReplaced(FailedModelReply):
    """A newer message to the same chat bot stopped this reply before it had any text.

    Its status is one clients don't retry by themselves: sending the message
    again would stop the newer reply in turn.
    """

    status_code = 499

    def __init__(self) -> None:
        super().__init__("A newer message to this bot stopped this reply before it began")


class ProviderError(FailedModelReply):
    """One model call failed. Raise it ``from`` the provider's own exception.

    ``status_code`` is the provider's HTTP status, None when it never answered;
    ``response`` is its HTTP response (``Retry-After``), when there is one.
    """

    def __init__(self, message: str, *, status_code: int | None = None, response: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


def causes(error: BaseException) -> Iterator[BaseException]:
    """``error`` and the exceptions it was raised from, outermost first."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__


def is_timeout(error: BaseException) -> bool:
    """The call ran out of time, judged by type and never by message text."""
    return any("timeout" in type(cause).__name__.lower() for cause in causes(error))
