"""TASK-4908: which model names what a report looks for."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt import model_catalog
from llm_bawt.model_catalog import IncompatibleModelError
from llm_bawt.service import background_clients
from llm_bawt.service.jobs import topic_reports as job


@pytest.fixture
def asked(monkeypatch):
    """``asked(own, shared)`` names with a bot whose model can or can't do background jobs."""
    monkeypatch.setattr(model_catalog, "bot_model_ref", lambda config, bot: "own-model")

    def run(own: bool, shared: bool):
        used = []

        def resolve(config, ref):
            if not own:
                raise IncompatibleModelError("a subscription")
            return {"model_key": ref}

        def client(*, model_override, job, bot_id):
            used.append(model_override)
            if model_override is None and not shared:
                return None, None
            return SimpleNamespace(query=lambda **_: "Example Labs"), "model"

        monkeypatch.setattr(background_clients, "resolve_background_model", resolve)
        service = SimpleNamespace(config=None, _get_background_client=client)
        return job._naming_model(service, SimpleNamespace(slug="sam-bot")), used
    return run


def test_a_bot_whose_model_can_do_jobs_names_with_it(asked):
    ask, used = asked(own=True, shared=True)
    assert ask("?") == "Example Labs" and used == ["own-model"]


def test_a_bot_on_a_subscription_names_with_the_background_model(asked):
    ask, used = asked(own=False, shared=True)
    assert ask("?") == "Example Labs" and used == [None]


def test_with_only_a_subscription_no_model_is_there_to_name(asked):
    ask, _ = asked(own=False, shared=False)
    with pytest.raises(RuntimeError):
        ask("?")
