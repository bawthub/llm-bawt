"""vLLM client for high-throughput inference with HuggingFace models."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from typing import Any

from llm_bawt.clients.usage_hook import last_finish_reason
from llm_bawt.models.message import Message
from llm_bawt.utils.config import Config

from .local_client import LocalClient

# Disable vLLM's multiprocess engine before import — it spawns engine cores in
# subprocesses via ZMQ/shared memory, which fails in Docker (especially WSL2).
# With this off, vLLM uses InprocClient and runs the engine in the same process.
# Must be set before `import vllm` since vllm.envs caches env vars at import time.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
# vLLM reports hardware and model details to stats.vllm.ai unless told not to
# (TASK-4771; docs/PRIVACY.md in the bawthub repo says it's off).
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

try:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    _vllm_available = True
except ImportError:
    LLM = None
    SamplingParams = None
    RequestOutputKind = None
    _vllm_available = False

logger = logging.getLogger(__name__)


class VLLMClient(LocalClient):
    """Client for running HuggingFace models using vLLM for high-throughput inference.
    
    vLLM is optimized for serving LLMs with features like:
    - PagedAttention for efficient KV cache management
    - Continuous batching for high throughput
    - Quantization support (AWQ, GPTQ, FP8)
    - Fast model loading with tensor parallelism
    
    Note: Model loading takes 30-150s due to CUDA graph compilation.
    """

    def __init__(
        self,
        model_id: str,
        config: Config,
        model_definition: dict | None = None
    ):
        """Initialize vLLM client with lazy model loading.
        
        Args:
            model_id: HuggingFace model ID or local path to model
            config: Global configuration object
            model_definition: Model-specific configuration from models.yaml
        """
        if not _vllm_available:
            raise ImportError(
                "vLLM not found. Install with: pip install vllm\n"
                "For CUDA 12.1+: pip install vllm\n"
                "See https://docs.vllm.ai/en/latest/getting_started/installation.html"
            )
        
        super().__init__(model_id, config, model_definition=model_definition)
        self.model_id = model_id
        self.llm_engine: LLM | None = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the vLLM model with optimized settings.
        
        This takes 30-150 seconds due to CUDA graph compilation.
        Suppresses vLLM's verbose initialization output unless VERBOSE is enabled.
        """
        # Guard against double-loading
        if self.llm_engine is not None:
            logger.warning(f"Model {self.model_id} already loaded, skipping reload")
            return
        
        if self.config.VERBOSE:
            self.console.print(
                f"[bold bright_cyan]Loading vLLM model:[/bold bright_cyan] {self.model_id}"
            )
            self.console.print(
                "[dim]⚠ Model loading takes 30-150s (CUDA graph compilation)[/dim]"
            )

        # Extract vLLM-specific config from model definition
        quantization = self.model_definition.get("quantization")  # awq|gptq|fp8|null
        dtype = self.model_definition.get("dtype", "auto")  # float16|bfloat16|auto
        max_model_len = self.model_definition.get("max_model_len")
        gpu_memory_utilization = self.model_definition.get("gpu_memory_utilization", 0.85)
        enforce_eager = self.model_definition.get("enforce_eager", True)
        enable_prefix_caching = self.model_definition.get("enable_prefix_caching", True)
        # Cap concurrent sequences. vLLM defaults to 256, which on large-vocab
        # models (e.g. Gemma 4 has a 256K vocab) blows up the sampler-warmup
        # logits buffer and OOMs on a 16GB card. We serve one user at a time, so
        # a small value is plenty. None => let vLLM pick its default.
        max_num_seqs = self.model_definition.get("max_num_seqs")

        # Build vLLM engine parameters
        engine_params = {
            "model": self.model_id,
            "dtype": dtype,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enforce_eager": enforce_eager,
            "enable_prefix_caching": enable_prefix_caching,
            # Runs the model repository's own Python here, so only a model whose
            # serving config opts in gets it.
            "trust_remote_code": self.model_definition.get("trust_remote_code") is True,
        }
        if max_num_seqs:
            engine_params["max_num_seqs"] = int(max_num_seqs)
        
        # Add optional parameters if specified
        # Note: Don't pass quantization parameter - let vLLM auto-detect from model config.
        # Only override if explicitly needed (e.g., forcing a different quantization method).
        # Passing quantization when it's already in the model's config.json causes validation errors.
        if quantization and self.config.VERBOSE:
            logger.info(f"Model specifies quantization: {quantization} (vLLM will auto-detect from config)")
        # The model's own window, unless its serving config caps the engine lower
        # because the whole window doesn't fit on the GPU.
        engine_params["max_model_len"] = max_model_len or self.effective_context_window

        if self.config.VERBOSE:
            log_params = {k: v for k, v in engine_params.items() if k != "model"}
            logger.debug(f"vLLM engine parameters: {log_params}")
            if quantization:
                self.console.print(f"[dim]Model quantization: {quantization} (auto-detected)[/dim]")
            self.console.print(f"[dim]Dtype: {dtype}[/dim]")
            self.console.print(f"[dim]GPU Memory: {gpu_memory_utilization*100:.0f}%[/dim]")
            if max_model_len:
                self.console.print(f"[dim]Max Model Length: {max_model_len}[/dim]")

        start_time = time.time()
        
        try:
            # Always show vLLM initialization output - it includes useful progress info
            # and prevents confusion during the 30-150s CUDA graph compilation.
            # vLLM's output is informative and shows the model is actually loading.
            if LLM is None:
                raise ImportError("LLM class not available from vllm")
            
            if not self.config.VERBOSE:
                # Non-verbose: at least show we're starting
                self.console.print(
                    "[yellow]⏳ Compiling CUDA graphs (30-150s)...[/yellow]"
                )
            
            self.llm_engine = LLM(**engine_params)

            # Pre-warm with a 1-token inference to compile CUDA kernels.
            # First inference is extremely slow (~60-90s) due to kernel JIT;
            # paying this cost at load time keeps real requests fast.
            self.console.print(
                "[yellow]⏳ Warming up inference engine...[/yellow]"
            )
            warmup_params = SamplingParams(max_tokens=1, temperature=0)
            self.llm_engine.chat(
                messages=[{"role": "user", "content": "hi"}],
                sampling_params=warmup_params,
                use_tqdm=False,
            )

            load_time = time.time() - start_time

            if self.config.VERBOSE:
                self.console.print(
                    f"[green]✓ vLLM model loaded in {load_time:.1f}s[/green]"
                )
                # Show actual max model length if available
                if hasattr(self.llm_engine.llm_engine, 'model_config'):
                    actual_max_len = getattr(
                        self.llm_engine.llm_engine.model_config,
                        'max_model_len',
                        None
                    )
                    if actual_max_len:
                        self.console.print(f"[dim]Context window: {actual_max_len} tokens[/dim]")
            else:
                self.console.print(
                    f"[green]✓ Model ready[/green] [dim]({load_time:.1f}s)[/dim]"
                )

        except Exception as e:
            self.console.print(
                f"[bold red]Error loading vLLM model {self.model_id}:[/bold red] {e}"
            )
            self.console.print(
                "[yellow]Troubleshooting tips:[/yellow]\n"
                "  1. Ensure CUDA is available and compatible\n"
                "  2. Check GPU has sufficient VRAM for model\n"
                "  3. Try reducing gpu_memory_utilization\n"
                "  4. For quantized models, verify quantization format matches model"
            )
            if "trust_remote_code" in str(e) and not engine_params["trust_remote_code"]:
                self.console.print(
                    "[yellow]This model needs Python code from its own repository. If you trust that "
                    "repository, set trust_remote_code: true in the model's serving config.[/yellow]"
                )
            logger.exception("vLLM model loading failed")
            raise

    def _create_sampling_params(self, stop: list[str] | str | None = None) -> "SamplingParams":
        """vLLM SamplingParams from config."""
        if SamplingParams is None:
            raise ImportError("SamplingParams not available from vllm")

        params = {
            "max_tokens": self.effective_max_tokens,
            "temperature": self.config.TEMPERATURE,
            "top_p": self.config.TOP_P,
        }
        if stop:
            params["stop"] = [stop] if isinstance(stop, str) else stop
        return SamplingParams(**params)

    def stream_raw(
        self,
        messages: list[Message],
        stop: list[str] | str | None = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Yield the reply as the engine produces it.

        Closing the iterator aborts the request, so a stop or a time limit
        frees the GPU at the next token instead of after the full answer.
        """
        if not self.llm_engine:
            raise RuntimeError("vLLM model not properly initialized.")

        [request_id] = self.llm_engine.enqueue_chat(
            messages=[msg.to_api_format() for msg in messages],
            sampling_params=self._create_sampling_params(stop=stop),
            use_tqdm=False,
        )
        engine = self.llm_engine.llm_engine
        done = False
        try:
            # enqueue_chat always asks for the finished text alone (vLLM 0.32);
            # ask for each new piece instead.
            engine.output_processor.request_states[request_id].output_kind = RequestOutputKind.DELTA
            while engine.has_unfinished_requests():
                for output in engine.step():
                    piece = output.outputs[0]
                    if piece.finish_reason:
                        last_finish_reason.set(piece.finish_reason)
                    if piece.text:
                        yield piece.text
            done = True
        finally:
            if not done:
                engine.abort_request([request_id], internal=True)

    def unload(self) -> None:
        """Unload the vLLM model and free GPU memory."""
        if self.llm_engine is None:
            return
        
        logger.info(f"Unloading vLLM model: {self.model_id}")
        
        try:
            # Delete engine instance
            del self.llm_engine
            self.llm_engine = None
            
            # Force garbage collection
            import gc
            gc.collect()
            
            # Clear CUDA cache
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    if self.config.VERBOSE:
                        self.console.print("[green]✓ CUDA cache cleared[/green]")
            except ImportError:
                logger.warning("PyTorch not available, cannot clear CUDA cache")
            
            if self.config.VERBOSE:
                self.console.print("[green]✓ vLLM model unloaded and memory freed[/green]")
        
        except Exception as e:
            logger.warning(f"Error during vLLM model unload: {e}")
            # Don't re-raise - unload is best-effort cleanup
