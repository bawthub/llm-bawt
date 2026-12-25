"""A stand-in for BackgroundService in tests."""

from types import SimpleNamespace

from llm_bawt.service.background_service import BackgroundService

# What the real service sets in __init__, so a test only names the ones it uses.
_BUILT_IN_INIT = {"_turn_log_store", "_pending_question_store", "_tool_approval_policy_store", "_live_turn_phases",
                  "_default_bot_override"}


def dispatcher_stub(record=None):
    """A dispatcher with no database whose store answers every lookup with ``record``."""
    return SimpleNamespace(
        store=SimpleNamespace(engine=None, get=lambda _id: record),
        wake=lambda *_args: None, announce_admitted=lambda _record: None, service=ServiceStub(),
    )


def new_session_record():
    """A plain /new delivery."""
    return SimpleNamespace(metadata={}, session_policy=None)


class ServiceStub(SimpleNamespace):
    """Holds what a test gives it; the service's other attributes read as unset.

    A name the real service does not declare still raises, so a typo fails here
    the way it fails in the app.
    """

    def __getattr__(self, name):
        if name == "dispatcher":
            self.dispatcher = dispatcher_stub()
            return self.dispatcher
        if name in _BUILT_IN_INIT or (
            name.startswith("_") and BackgroundService.__dict__.get(name, ...) is None
        ):
            return None
        raise AttributeError(f"The service has no attribute {name!r}")
