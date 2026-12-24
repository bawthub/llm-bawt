"""VRAM detection and context window auto-sizing.

Detects available GPU VRAM and calculates the maximum safe context window
for a given model based on available resources.
"""

import logging
import os
import struct
import subprocess
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class VRAMInfo:
    """GPU VRAM information."""
    total_bytes: int
    free_bytes: int
    gpu_name: str = "Unknown"
    detection_method: str = "none"

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1024 ** 3)

    @property
    def free_gb(self) -> float:
        return self.free_bytes / (1024 ** 3)

    def __str__(self) -> str:
        return f"{self.gpu_name}: {self.total_gb:.1f}GB total, {self.free_gb:.1f}GB free ({self.detection_method})"


@dataclass
class ContextSizingResult:
    """Result of auto-sizing the context window."""
    context_window: int
    source: str  # e.g., "auto-vram", "model-cap", "native-limit", "global-config", "default"
    vram_info: VRAMInfo | None = None
    model_file_size_gb: float = 0.0
    estimated_kv_budget_gb: float = 0.0

    def __str__(self) -> str:
        return f"context_window={self.context_window} (source: {self.source})"


def detect_vram() -> VRAMInfo | None:
    """Detect available GPU VRAM.

    Tries torch.cuda first (most accurate), falls back to nvidia-smi parsing.
    Returns None if no GPU is detected.
    """
    info = _detect_vram_torch()
    if info:
        return info

    info = _detect_vram_nvidia_smi()
    if info:
        return info

    logger.debug("No GPU VRAM detected via torch.cuda or nvidia-smi")
    return None


def _detect_vram_torch() -> VRAMInfo | None:
    """Detect VRAM using PyTorch CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            logger.debug("torch.cuda is not available")
            return None

        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        # mem_get_info reports device-wide free memory, including other
        # processes and non-PyTorch allocators.
        free, total = torch.cuda.mem_get_info(device)

        return VRAMInfo(
            total_bytes=total,
            free_bytes=free,
            gpu_name=props.name,
            detection_method="torch.cuda",
        )
    except ImportError:
        logger.debug("torch not available for VRAM detection")
        return None
    except Exception as e:
        logger.debug(f"torch.cuda VRAM detection failed: {e}")
        return None


def _detect_vram_nvidia_smi() -> VRAMInfo | None:
    """Detect VRAM by parsing nvidia-smi output."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            logger.debug(f"nvidia-smi failed with return code {result.returncode}")
            return None

        # Parse first GPU line: "NVIDIA GeForce RTX 5090, 32768, 30000"
        line = result.stdout.strip().split("\n")[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            logger.debug(f"Unexpected nvidia-smi output format: {line}")
            return None

        gpu_name = parts[0]
        total_mib = int(parts[1])
        free_mib = int(parts[2])

        return VRAMInfo(
            total_bytes=total_mib * 1024 * 1024,
            free_bytes=free_mib * 1024 * 1024,
            gpu_name=gpu_name,
            detection_method="nvidia-smi",
        )
    except FileNotFoundError:
        logger.debug("nvidia-smi not found")
        return None
    except Exception as e:
        logger.debug(f"nvidia-smi VRAM detection failed: {e}")
        return None


# ── KV Cache Size ────────────────────────────────────────────────────────────

# GGUF metadata value types: fixed-size ones by struct code, then the two others.
_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_GGUF_STRING, _GGUF_ARRAY = 8, 9
_KV_ELEMENT_BYTES = 2  # llama.cpp caches keys and values as 16-bit floats


def _read_gguf_metadata(path: str) -> dict:
    """The model settings in a GGUF header, without its text or tokenizer entries."""
    with open(path, "rb") as handle:
        def scalar(code: str):
            layout = struct.Struct(f"<{code}")
            return layout.unpack(handle.read(layout.size))[0]

        def value(kind: int, keep: bool):
            if kind == _GGUF_STRING:
                handle.seek(scalar("Q"), os.SEEK_CUR)
                return None
            if kind == _GGUF_ARRAY:
                item, count = scalar("I"), scalar("Q")
                if item in _GGUF_SCALARS and not keep:
                    handle.seek(count * struct.calcsize(f"<{_GGUF_SCALARS[item]}"), os.SEEK_CUR)
                    return None
                values = [value(item, keep) for _ in range(count)]
                return values if keep else None
            return scalar(_GGUF_SCALARS[kind])

        if handle.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        if scalar("I") < 2:
            raise ValueError("unsupported GGUF version")
        scalar("Q")  # tensor count
        found = {}
        for _ in range(scalar("Q")):
            key = handle.read(scalar("Q")).decode("utf-8")
            found[key] = value(scalar("I"), not key.startswith("tokenizer."))
        return {key: item for key, item in found.items() if item is not None}


def kv_bytes_per_token(model_path: str) -> int:
    """GPU memory one token of context takes, from the model's own header; 0 if unknown.

    Models that keep only a sliding window for some layers need less than this.
    """
    try:
        settings = {key.split(".", 1)[-1]: item for key, item in _read_gguf_metadata(model_path).items()}
        layers = settings["block_count"]
        heads = settings["attention.head_count"]
        kv_heads = settings.get("attention.head_count_kv", heads)
        kv_heads = sum(kv_heads) if isinstance(kv_heads, list) else kv_heads * layers
        default = settings["embedding_length"] // (max(heads) if isinstance(heads, list) else heads)
        head_size = (settings.get("attention.key_length", default)
                     + settings.get("attention.value_length", default))
        return kv_heads * head_size * _KV_ELEMENT_BYTES
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError, struct.error) as exc:
        logger.warning("Could not read the KV cache size from %s: %s", model_path, exc)
        return 0


def estimate_max_context_from_vram(
    vram_info: VRAMInfo,
    model_file_size_bytes: int,
    kv_bytes: int,
    safety_margin_gb: float = 1.5,
) -> int:
    """Estimate maximum safe context window based on available VRAM.

    Args:
        vram_info: Detected VRAM info
        model_file_size_bytes: Size of the model file in bytes (≈ weight VRAM for GGUF)
        kv_bytes: KV cache bytes per token of context
        safety_margin_gb: VRAM to reserve for OS/other processes

    Returns:
        Estimated maximum context window tokens
    """
    safety_bytes = int(safety_margin_gb * 1024 ** 3)
    weight_bytes = model_file_size_bytes

    # Use free VRAM (not total) to account for other GPU consumers.
    # Weights still need to be loaded, so subtract them from free VRAM.
    vram_for_kv = vram_info.free_bytes - weight_bytes - safety_bytes

    if vram_for_kv <= 0:
        logger.warning(
            f"Model weights ({weight_bytes / 1e9:.1f}GB) + safety margin "
            f"({safety_margin_gb:.1f}GB) exceed free VRAM ({vram_info.free_gb:.1f}GB). "
            f"Cannot auto-size context window from VRAM."
        )
        # Return 0 to signal that auto-sizing cannot determine a safe value.
        # The caller should fall back to global config or a hardcoded default.
        return 0

    max_tokens = vram_for_kv // kv_bytes

    # Round down to nearest 1024 for cleaner numbers
    max_tokens = (max_tokens // 1024) * 1024

    # Clamp to reasonable range
    max_tokens = max(2048, min(max_tokens, 131072))  # 2K min, 128K max

    logger.debug(
        f"VRAM auto-sizing: {vram_info.total_gb:.1f}GB total, {vram_info.free_gb:.1f}GB free, "
        f"{weight_bytes / 1e9:.1f}GB weights, {safety_margin_gb:.1f}GB safety, "
        f"{vram_for_kv / 1e9:.1f}GB for KV → {max_tokens} tokens "
        f"(at {kv_bytes} bytes/token)"
    )

    return max_tokens


def get_model_file_size(model_path: str) -> int:
    """Get the file size of a model in bytes.

    Args:
        model_path: Path to the model file

    Returns:
        File size in bytes, or 0 if file doesn't exist
    """
    try:
        return os.path.getsize(model_path)
    except OSError:
        logger.debug(f"Could not get file size for: {model_path}")
        return 0


def auto_size_context_window(
    model_definition: dict,
    global_n_ctx: int = 32768,
    global_max_tokens: int = 4096,
    model_path: str | None = None,
) -> ContextSizingResult:
    """Determine the optimal context window for a model.

    Resolution order:
    1. Auto-detect from VRAM (for GGUF models only)
    2. Cap at `context_window` from model definition if set (user override)
    3. Cap at `native_context_limit` if set (model architecture limit)
    4. Fall back to global `LLAMA_CPP_N_CTX` if VRAM detection fails
    5. Hardcoded default (32768) as last resort

    For OpenAI-type models: Use `context_window` from model definition directly.

    Args:
        model_definition: Model definition dict from models.yaml
        global_n_ctx: Global LLAMA_CPP_N_CTX config value
        global_max_tokens: Global MAX_OUTPUT_TOKENS config value (unused here, for reference)
        model_path: Path to the GGUF model file (for VRAM auto-sizing)

    Returns:
        ContextSizingResult with the determined context window and source
    """
    model_type = model_definition.get("type", "")
    yaml_context_window = model_definition.get("context_window")
    native_limit = model_definition.get("native_context_limit")

    # ── OpenAI / Ollama / HF: no VRAM auto-sizing ──
    if model_type != "gguf":
        if yaml_context_window:
            return ContextSizingResult(
                context_window=int(yaml_context_window),
                source="model-definition",
            )
        # Default context windows for API models
        return ContextSizingResult(
            context_window=128000 if model_type == "openai" else global_n_ctx,
            source="default-api" if model_type == "openai" else "global-config",
        )

    # ── GGUF: try VRAM auto-sizing ──
    vram_info = detect_vram()

    if vram_info and model_path:
        file_size = get_model_file_size(model_path)
        kv_bytes = kv_bytes_per_token(model_path) if file_size > 0 else 0
        if kv_bytes > 0:
            auto_ctx = estimate_max_context_from_vram(
                vram_info=vram_info,
                model_file_size_bytes=file_size,
                kv_bytes=kv_bytes,
            )

            # auto_ctx == 0 means VRAM budget is negative (model barely fits).
            # Fall through to global config instead of returning a bad value.
            if auto_ctx > 0:
                result = ContextSizingResult(
                    context_window=auto_ctx,
                    source="auto-vram",
                    vram_info=vram_info,
                    model_file_size_gb=file_size / (1024 ** 3),
                    estimated_kv_budget_gb=(
                        vram_info.free_bytes - file_size - int(1.5 * 1024 ** 3)
                    ) / (1024 ** 3),
                )

                # Apply caps
                if yaml_context_window and auto_ctx > int(yaml_context_window):
                    result.context_window = int(yaml_context_window)
                    result.source = "model-cap"
                if native_limit and result.context_window > int(native_limit):
                    result.context_window = int(native_limit)
                    result.source = "native-limit"

                return result
            else:
                logger.info(
                    f"VRAM auto-sizing returned 0 (insufficient free VRAM for "
                    f"confident sizing). Falling back to global config "
                    f"(n_ctx={global_n_ctx})."
                )

    # ── Fallback: no VRAM info or no model path ──
    if yaml_context_window:
        result = ContextSizingResult(
            context_window=int(yaml_context_window),
            source="model-definition",
        )
    else:
        result = ContextSizingResult(
            context_window=global_n_ctx,
            source="global-config",
        )
    if native_limit and result.context_window > int(native_limit):
        result.context_window = int(native_limit)
        result.source = "native-limit"
    return result
