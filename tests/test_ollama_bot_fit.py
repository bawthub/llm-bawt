"""Setup only says "connected" for a local model that can run a bot (TASK-4419)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt.service.ollama import bot_fit as sf
from llm_bawt.service.setup_models import GB

K = 1024
ROW = {"id": "granite:8b", "size_bytes": 2 * GB, "context_max": 128 * K, "parameters": 8_800_000_000}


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
    got = sf._fit_ollama("http://host", {}, row, memory_gb and sf.processor_room(memory_gb), **choice)
    return got["id"], got["context_length"]


def test_a_stock_model_gets_the_largest_window_that_fits(ollama):
    assert fit() == ("granite:8b-64k", 64 * K)
    ollama.trials[64 * K] = {"loaded": False, "read_speed": None}
    assert fit() == ("granite:8b-48k", 48 * K)
    ollama.trials[48 * K] = {"spilled": True}
    assert fit() == ("granite:8b-32k", 32 * K)


def test_a_model_never_gets_more_than_it_was_made_for(ollama):
    assert fit({**ROW, "context_max": 40 * K})[1] == 32 * K
    with pytest.raises(sf.Unfit) as error:
        fit({**ROW, "context_max": 8 * K})
    assert (error.value.status, "8K" in error.value.detail) == ("no_room", True)


def test_a_size_someone_already_chose_is_kept(ollama):
    ollama.own = 100_000
    assert fit() == ("granite:8b", 100_000)
    assert ollama.tried == [100_000]


def test_a_slow_computer_is_told_so_after_one_trial_and_may_be_used_anyway(ollama):
    ollama.trials = {size: {"read_speed": 75.0, "cpu": True} for size in sf.WINDOWS}
    with pytest.raises(sf.Unfit) as error:
        fit()
    assert (error.value.status, error.value.more) == ("too_slow", {"model_id": "granite:8b", "minutes": 6, "small": False, "can_continue": True})
    assert ollama.tried == [32 * K]
    assert fit(accepted=True)[1] == 64 * K


def test_an_answer_that_would_miss_the_turn_limit_is_not_offered(ollama):
    ollama.trials[32 * K] = {"read_speed": 45.0, "cpu": True}
    for accepted in (False, True):
        with pytest.raises(sf.Unfit) as error:
            fit(accepted=accepted)
        assert error.value.more["can_continue"] is False


def test_a_model_on_the_processor_must_leave_memory_to_grow(ollama):
    ollama.trials = {size: {"cpu": True, "spilled": True, "bytes": 5_000_000_000, "read_speed": 75.0} for size in sf.WINDOWS}
    with pytest.raises(sf.Unfit) as error:
        fit(memory_gb=12)  # this one was killed for its memory
    assert error.value.status == "no_room"
    assert fit(memory_gb=None, accepted=True)[1] == 64 * K  # another computer's memory is unknown


@pytest.mark.parametrize(("memory_gb", "fits"), [(12, False), (14, False), (16, True)])
def test_the_conversations_ollama_keeps_must_fit_too(memory_gb, fits):
    """TASK-4876: they grow to 8 GB beside the model, whatever its own size."""
    assert (sf.processor_room(memory_gb) >= sf.USEFUL_BYTES) is fits
    assert sf.processor_room(8) == 0
    assert sf.processor_room(64) == 64 * GB / 2 / 1.3


@pytest.mark.parametrize(("facts", "root", "kernel", "known"), [
    ({"memory_gb": 64}, "http://host.docker.internal:11434", "6.8.0-generic", 64),
    ({}, "http://host.docker.internal:11434", "6.8.0-generic", 12),
    ({}, "http://host.docker.internal:11434", "6.6-microsoft-standard-WSL2", None),
    ({}, "http://host.docker.internal:11434", "6.10-linuxkit", None),
    ({}, "http://models.example:11434", "6.8.0-generic", None),  # another computer
])
def test_an_unrecorded_memory_is_read_from_this_computer(monkeypatch, facts, root, kernel, known):
    seen = []
    monkeypatch.setattr("llm_bawt.providers.ollama.access_server", lambda *_a: (root, {}))
    monkeypatch.setattr(sf.os, "uname", lambda: SimpleNamespace(release=kernel))
    monkeypatch.setattr(sf.os, "sysconf", lambda name: {"SC_PHYS_PAGES": 12 * GB // 4096, "SC_PAGE_SIZE": 4096}[name])
    monkeypatch.setattr(sf, "_fit_ollama", lambda _r, _h, _row, room, _a: seen.append(room))
    connection = SimpleNamespace(billing="local", provider_id="ollama", access_key="ollama")
    sf.fit(None, connection, ROW, facts)
    assert seen == [known and sf.processor_room(known)]


@pytest.mark.parametrize(("facts", "runs"), [
    ({"graphics_usable": True, "graphics_memory_gb": 8}, True),
    ({"graphics_usable": True}, True),  # its size couldn't be read
    ({"graphics_usable": True, "graphics_memory_gb": 4, "memory_gb": 128}, False),
    ({"graphics_usable": False, "graphics_memory_gb": 24}, False),
    ({"memory_gb": 128}, False),
    ({}, False),
])
def test_only_a_usable_card_with_room_runs_a_useful_model(facts, runs):
    assert sf.card_runs_a_model(facts) is runs


def test_the_list_shows_the_sized_version_instead_of_its_original():
    names = ("a:3b", "a:3b-32k", "a:3b-64k", "b:latest")
    assert list(sf.without_sized_bases({n: {} for n in names})) == ["a:3b-32k", "a:3b-64k", "b:latest"]


def test_a_small_llama_server_says_how_to_restart_it():
    with pytest.raises(sf.Unfit) as error:
        sf._fit_llama_server("http://host", {"id": "m", "context_length": 8 * K})
    assert error.value.status == "no_room" and "-c 65536" in error.value.detail


def test_a_very_small_model_is_a_warning_before_anything_is_made_for_it(ollama, monkeypatch):
    made = []
    monkeypatch.setattr(sf, "set_size", lambda _r, _h, model, size: made.append(size) or model)
    tiny = {**ROW, "parameters": sf.SMALL_PARAMETERS - 1}
    with pytest.raises(sf.Unfit) as error:
        fit(tiny)
    assert (error.value.status, error.value.more, made) == (
        "very_small", {"model_id": "granite:8b", "small": True, "can_continue": True}, [])
    fit(tiny, accepted=True)
    assert made == [64 * K]


def test_a_very_small_model_that_is_also_slow_gets_one_warning(ollama):
    ollama.trials[32 * K] = {"read_speed": 75.0, "cpu": True}
    with pytest.raises(sf.Unfit) as error:
        fit({**ROW, "parameters": sf.SMALL_PARAMETERS - 1})
    assert (error.value.status, error.value.more["small"], error.value.more["minutes"]) == ("too_slow", True, 6)


@pytest.mark.parametrize("speed", [2000.0, 75.0])
@pytest.mark.parametrize(("model", "known"), [
    ("granite4.1:3b", True), ("granite4.1:3b-32k", True), ("granite-4.1-3b-Q4_K_M.gguf", True),
    ("granite4.1:30b", False), ("granite4.1:8b", False), ("other:3b", False)])
def test_only_a_measured_model_is_said_to_get_current_facts_wrong(ollama, model, known, speed):
    ollama.trials[32 * K] = {"read_speed": speed, "cpu": True}
    with pytest.raises(sf.Unfit) as error:
        fit({**ROW, "id": model, "parameters": sf.SMALL_PARAMETERS - 1})
    assert ("scores, weather and news" in (error.value.detail or "")) is known


@pytest.mark.parametrize("size", [{"parameters": sf.SMALL_PARAMETERS}, {"parameters": None}])
def test_a_large_enough_or_unknown_size_is_not_called_small(ollama, size):
    assert fit({**ROW, **size})[1] == 64 * K


def test_the_line_sits_between_the_sizes_that_failed_and_passed_in_the_trial():
    assert [sf.is_small({"parameters": size}) for size in (1_200_000_000, 3_400_000_000, 4_000_000_000)] == [
        True, True, False]


def test_a_very_small_model_on_llama_server_is_a_warning_too(monkeypatch):
    monkeypatch.setattr(sf.httpx, "post", lambda *_a, **_k: SimpleNamespace(
        json=lambda: {"timings": {"prompt_per_second": 2000.0}}))
    row = {"id": "m", "context_length": 64 * K, "parameters": 1_200_000_000}
    with pytest.raises(sf.Unfit) as error:
        sf._fit_llama_server("http://host", row)
    assert error.value.status == "very_small"
    assert sf._fit_llama_server("http://host", row, True) == row
