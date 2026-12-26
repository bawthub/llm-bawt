"""TASK-4337: a local model uses its own reply limit and context window.

The real loader and clients run here; only the engines and the app are fakes.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt import gguf_handler
from llm_bawt.models.message import Message
from local_model_bridge import llama_cpp_client, vllm_client
from local_model_bridge.inference import LocalModelLoader

GLOBAL_LIMIT, GLOBAL_WINDOW = 16000, 128000


@pytest.fixture
def run(monkeypatch, tmp_path):
    """``run(engine, alias, serving_config)`` -> (engine's window, the reply limit it was given)."""
    seen = {}

    class Llama:
        def __init__(self, **params):
            seen["window"] = params["n_ctx"]

        def create_chat_completion(self, **params):
            seen["limit"] = params["max_tokens"]
            return iter(())

    class Vllm:
        def __init__(self, **params):
            seen["window"] = params["max_model_len"]
            self.llm_engine = SimpleNamespace(
                has_unfinished_requests=lambda: False,
                output_processor=SimpleNamespace(request_states={"r": SimpleNamespace()}))

        def chat(self, **_):
            pass

        def enqueue_chat(self, sampling_params, **_):
            seen["limit"] = sampling_params.max_tokens
            return ["r"]

    weights = tmp_path / "tiny.gguf"
    weights.write_bytes(b"not a real model")
    monkeypatch.setattr(gguf_handler, "get_or_download_gguf_model", lambda *_: weights)
    monkeypatch.setattr("llm_bawt.utils.vram.detect_vram", lambda: None)
    monkeypatch.setattr(llama_cpp_client, "Llama", Llama)
    monkeypatch.setattr(llama_cpp_client, "_llama_cpp_available", True)
    monkeypatch.setattr(vllm_client, "LLM", Vllm)
    monkeypatch.setattr(vllm_client, "_vllm_available", True)
    monkeypatch.setattr(vllm_client, "SamplingParams", lambda **params: SimpleNamespace(**params))
    monkeypatch.setattr(vllm_client, "RequestOutputKind", SimpleNamespace(DELTA="delta"))

    # What the bridge's own catalog copy answers for a model it has never seen.
    config = SimpleNamespace(
        PLAIN_OUTPUT=True, VERBOSE=False, TEMPERATURE=1, TOP_P=1,
        LLAMA_CPP_N_CTX=8192, LLAMA_CPP_N_GPU_LAYERS=0,
        get_model_max_tokens=lambda _alias: GLOBAL_LIMIT,
        get_model_context_window=lambda _alias: GLOBAL_WINDOW,
    )

    def go(engine, alias, **definition):
        loader = LocalModelLoader(config, "http://app")
        kind = {"type": "gguf", "repo_id": "r", "filename": "f"} if engine == "llama-cpp" else {
            "type": "vllm", "model_id": "org/tiny"}
        monkeypatch.setattr(loader._defs, "_fetch", lambda _alias: {**kind, **definition})
        list(loader.get_client(alias).stream_raw([Message(role="user", content="hi")]))
        return seen["window"], seen["limit"]
    return go


@pytest.mark.parametrize("alias", ["tiny", "tiny@local-path"])
@pytest.mark.parametrize("engine", ["llama-cpp", "vllm"])
def test_a_models_own_limit_and_window_reach_its_engine(run, engine, alias):
    assert run(engine, alias, max_tokens=60, context_window=4096) == (4096, 60)


@pytest.mark.parametrize("engine", ["llama-cpp", "vllm"])
def test_a_model_without_its_own_limit_keeps_the_global_one(run, engine):
    assert run(engine, "tiny", context_window=4096) == (4096, GLOBAL_LIMIT)


def test_a_vllm_engine_cap_still_beats_the_models_window(run):
    assert run("vllm", "tiny", context_window=262144, max_model_len=16384)[0] == 16384


def test_a_vllm_model_without_a_window_keeps_the_global_one(run):
    assert run("vllm", "tiny") == (GLOBAL_WINDOW, GLOBAL_LIMIT)
