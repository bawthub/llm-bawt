"""Setup only says "connected" for a local model that can run a bot (TASK-4419)."""
from __future__ import annotations

import pytest

from llm_bawt.service.ollama import bot_fit as sf
from llm_bawt.service.setup_models import GB

K = 1024
ROW = {"id": "granite:3b", "size_bytes": 2 * GB, "context_max": 128 * K}


@pytest.fixture
def ollama(monkeypatch):
    """A server where ``trials[size]`` overrides what a load at that size reports."""
    class Server:
        own = 0
        trials: dict = {}
        tried: list = []

    server = Server()
    server.trials, server.tried = {}, []

    def try_size(_root, _headers, _model, size, *, prompt):
        assert len(prompt) > 4000
        server.tried.append(size)
        return {"loaded": True, "bytes": 3 * GB, "spilled": False, "cpu": False, "speed": 50.0,
                "read_speed": 2000.0, **server.trials.get(size, {})}

    monkeypatch.setattr(sf, "window_of", lambda *_a: server.own)
    monkeypatch.setattr(sf, "try_size", try_size)
    monkeypatch.setattr(sf, "set_size", lambda _r, _h, model, size: (
        model if size == server.own else sf.sized_name(model, size)))
    return server


def fit(row=ROW, memory_gb=64, **choice):
    got = sf._fit_ollama("http://host", {}, row, memory_gb, **choice)
    return got["id"], got["context_length"]


def test_a_stock_model_gets_the_largest_window_that_fits(ollama):
    assert fit() == ("granite:3b-64k", 64 * K)
    ollama.trials[64 * K] = {"loaded": False, "read_speed": None}
    assert fit() == ("granite:3b-48k", 48 * K)
    ollama.trials[48 * K] = {"spilled": True}
    assert fit() == ("granite:3b-32k", 32 * K)


def test_a_model_never_gets_more_than_it_was_made_for(ollama):
    assert fit({**ROW, "context_max": 40 * K})[1] == 32 * K
    with pytest.raises(sf.Unfit) as error:
        fit({**ROW, "context_max": 8 * K})
    assert (error.value.status, "8K" in error.value.detail) == ("no_room", True)


def test_a_size_someone_already_chose_is_kept(ollama):
    ollama.own = 100_000
    assert fit() == ("granite:3b", 100_000)
    assert ollama.tried == [100_000]


def test_a_slow_computer_is_told_so_after_one_trial_and_may_be_used_anyway(ollama):
    ollama.trials = {size: {"read_speed": 75.0, "cpu": True} for size in sf.WINDOWS}
    with pytest.raises(sf.Unfit) as error:
        fit()
    assert (error.value.status, error.value.more) == ("too_slow", {"model_id": "granite:3b", "minutes": 6, "can_continue": True})
    assert ollama.tried == [32 * K]
    assert fit(accept_slow=True)[1] == 64 * K


def test_an_answer_that_would_miss_the_turn_limit_is_not_offered(ollama):
    ollama.trials[32 * K] = {"read_speed": 45.0, "cpu": True}
    for accept_slow in (False, True):
        with pytest.raises(sf.Unfit) as error:
            fit(accept_slow=accept_slow)
        assert error.value.more["can_continue"] is False


def test_a_model_on_the_processor_must_leave_memory_to_grow(ollama):
    ollama.trials = {size: {"cpu": True, "spilled": True, "bytes": 5_000_000_000, "read_speed": 75.0} for size in sf.WINDOWS}
    with pytest.raises(sf.Unfit) as error:
        fit(memory_gb=12)  # this one was killed for its memory
    assert error.value.status == "no_room"
    assert fit(memory_gb=None, accept_slow=True)[1] == 64 * K  # another computer's memory is unknown


def test_the_list_shows_the_sized_version_instead_of_its_original():
    names = ("a:3b", "a:3b-32k", "a:3b-64k", "b:latest")
    assert list(sf.without_sized_bases({n: {} for n in names})) == ["a:3b-32k", "a:3b-64k", "b:latest"]


def test_a_small_llama_server_says_how_to_restart_it():
    with pytest.raises(sf.Unfit) as error:
        sf._fit_llama_server("http://host", {"id": "m", "context_length": 8 * K})
    assert error.value.status == "no_room" and "-c 65536" in error.value.detail
