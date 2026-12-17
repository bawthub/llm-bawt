"""TASK-3442: an agent's profile sections don't depend on augment_memory."""
from types import SimpleNamespace

from llm_bawt.service import core


class _Stub:
    _init_agent_profile_readers = core.ServiceLLMBawt._init_agent_profile_readers

    def __init__(self, *, agent_backend, requires_memory=True):
        self.bot = SimpleNamespace(agent_backend=agent_backend, harness=None,
                                   requires_memory=requires_memory)
        self.profile_manager = None
        self.profile_name_reader = None


def _patch(monkeypatch, manager):
    monkeypatch.setattr(core, "has_database_credentials", lambda config: True)
    from llm_bawt.service import dependencies
    monkeypatch.setattr(dependencies, "get_profile_manager", lambda config: manager)


def test_agent_local_mode_gets_profile_manager(monkeypatch):
    manager = object()
    _patch(monkeypatch, manager)
    stub = _Stub(agent_backend="claude-code")
    stub._init_agent_profile_readers(None)
    assert stub.profile_manager is manager
    assert stub.profile_name_reader is None


def test_agent_without_memory_gets_name_reader(monkeypatch):
    manager = object()
    _patch(monkeypatch, manager)
    stub = _Stub(agent_backend="codex", requires_memory=False)
    stub._init_agent_profile_readers(None)
    assert stub.profile_manager is None
    assert stub.profile_name_reader is manager


def test_chat_bot_local_mode_stays_bare(monkeypatch):
    _patch(monkeypatch, object())
    stub = _Stub(agent_backend=None)
    stub._init_agent_profile_readers(None)
    assert stub.profile_manager is None and stub.profile_name_reader is None
