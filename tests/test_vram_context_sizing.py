"""TASK-3998 (F267): the local context size follows the model's own header."""

from __future__ import annotations

import struct

import pytest

from llm_bawt.utils import vram

GIB = 1024 ** 3
LLAMA_8B = {"llama.block_count": 32, "llama.embedding_length": 4096,
            "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8}


def _text(value: str) -> bytes:
    return struct.pack("<Q", len(value.encode())) + value.encode()


def _gguf(path, settings: dict) -> str:
    """A GGUF header with a name and a small tokenizer around ``settings``."""
    entries = [_text("general.architecture") + struct.pack("<I", 8) + _text("llama"),
               _text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + _text("a") + _text("é"),
               _text("tokenizer.ggml.scores") + struct.pack("<IIQ2f", 9, 6, 2, 0.0, 1.0)]
    for key, value in settings.items():
        if isinstance(value, list):
            entries.append(_text(key) + struct.pack(f"<IIQ{len(value)}I", 9, 4, len(value), *value))
        else:
            entries.append(_text(key) + struct.pack("<II", 4, value))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries))
    return str(path)


@pytest.mark.parametrize(("change", "expected"), [
    ({}, 128 * 1024),
    ({"llama.attention.key_length": 256, "llama.attention.value_length": 256}, 256 * 1024),
    ({"llama.attention.head_count_kv": [8] * 16 + [0] * 16}, 64 * 1024),  # half the layers keep no cache
])
def test_kv_bytes_come_from_the_header(tmp_path, change, expected):
    assert vram.kv_bytes_per_token(_gguf(tmp_path / "m.gguf", {**LLAMA_8B, **change})) == expected


def test_context_fits_the_free_memory(tmp_path, monkeypatch):
    path = _gguf(tmp_path / "m.gguf", LLAMA_8B)
    monkeypatch.setattr(vram, "detect_vram", lambda: vram.VRAMInfo(16 * GIB, 8 * GIB))
    monkeypatch.setattr(vram, "get_model_file_size", lambda _path: int(4.5 * GIB))
    sized = vram.auto_size_context_window({"type": "gguf"}, global_n_ctx=8192, model_path=path)
    assert (sized.context_window, sized.source) == (16_384, "auto-vram")  # 2 GiB at 128 KiB each


@pytest.mark.parametrize("content", [b"", b"not a model", b"GGUF" + struct.pack("<IQQ", 3, 0, 9)])
def test_an_unreadable_header_uses_the_configured_size(tmp_path, monkeypatch, content):
    path = tmp_path / "m.gguf"
    path.write_bytes(content)
    monkeypatch.setattr(vram, "detect_vram", lambda: vram.VRAMInfo(16 * GIB, 8 * GIB))
    sized = vram.auto_size_context_window({"type": "gguf"}, global_n_ctx=8192, model_path=str(path))
    assert (sized.context_window, sized.source) == (8192, "global-config")


def test_status_sizes_a_downloaded_model_and_never_downloads(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from llm_bawt.core import status

    definition = {"type": "gguf", "repo_id": "org/model", "filename": "m.gguf"}
    config = SimpleNamespace(
        MODEL_CACHE_DIR=str(tmp_path), LLAMA_CPP_N_CTX=8192, LLAMA_CPP_N_GPU_LAYERS=-1,
        defined_models={"models": {"local": definition}}, resolve_model=lambda _alias: definition,
        get_model_max_tokens=lambda _alias: 1024)
    monkeypatch.setattr(vram, "detect_vram", lambda: vram.VRAMInfo(16 * GIB, 8 * GIB))
    assert status._collect_model_info(config, "local").context_source == "global-config"

    (tmp_path / "org" / "model").mkdir(parents=True)
    _gguf(tmp_path / "org" / "model" / "m.gguf", LLAMA_8B)
    assert status._collect_model_info(config, "local").context_source == "auto-vram"
