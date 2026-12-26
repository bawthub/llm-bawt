import logging
import os
from typing import List, Dict, Any, Iterator

from llm_bawt.clients.base import LLMClient
from llm_bawt.clients.usage_hook import last_finish_reason
from llm_bawt.utils.config import Config # Keep for type hinting
from llm_bawt.models.message import Message

try:
    from llama_cpp import Llama
    _llama_cpp_available = True
except ImportError:
    Llama = None
    _llama_cpp_available = False

logger = logging.getLogger(__name__)

class LlamaCppClient(LLMClient):
    """Client for running GGUF models using llama-cpp-python."""

    def __init__(self, model_path: str, config: Config, chat_format: str | None = None, model_definition: dict | None = None):
        if not _llama_cpp_available:
            raise ImportError(
                "`llama-cpp-python` not found. Install it following instructions: "
                "https://github.com/abetlen/llama-cpp-python#installation"
            )
        super().__init__(model_path, config, model_definition=model_definition)
        self.model_path = model_path
        self.chat_format = chat_format  # Allow explicit chat format override
        self.llm_model = None  # The loaded Llama instance
        self._context_sizing_result = None  # Set during _load_model
        self._load_model()

    def _load_model(self):
        """Loads the GGUF model.

        Native llama.cpp stderr is NOT suppressed — it flows to the container's
        stderr (Docker logs) so that a CUDA abort() or segfault leaves
        diagnosable output instead of a silent restart.
        """
        import sys
        from llm_bawt.utils.vram import auto_size_context_window, detect_vram

        # Per-model overrides from model definition, falling back to global config
        n_gpu_layers = self.model_definition.get("n_gpu_layers", self.config.LLAMA_CPP_N_GPU_LAYERS)
        n_batch = getattr(self.config, 'LLAMA_CPP_N_BATCH', 2048)
        flash_attn = getattr(self.config, 'LLAMA_CPP_FLASH_ATTN', True)

        # Pre-flight VRAM check — always logged so crashes have context
        vram = detect_vram()
        file_size = os.path.getsize(self.model_path) if os.path.exists(self.model_path) else 0
        if vram:
            logger.info(
                "VRAM pre-flight: %s — %.1f GiB free, model weights ~%.1f GiB",
                vram.gpu_name, vram.free_gb, file_size / (1024 ** 3),
            )
            if file_size > 0 and vram.free_bytes < file_size:
                logger.error(
                    "VRAM insufficient: %.1f GiB free < %.1f GiB model weights. "
                    "Aborting load to prevent CUDA crash.",
                    vram.free_gb, file_size / (1024 ** 3),
                )
                raise RuntimeError(
                    f"Insufficient VRAM ({vram.free_gb:.1f} GiB free) to load "
                    f"model weights ({file_size / (1024 ** 3):.1f} GiB)"
                )
        else:
            logger.warning("VRAM detection failed — loading blind (crash risk)")

        # Auto-size context window based on VRAM
        sizing = auto_size_context_window(
            model_definition=self.model_definition,
            global_n_ctx=self.config.LLAMA_CPP_N_CTX,
            global_max_tokens=self.effective_max_tokens,
            model_path=self.model_path,
        )
        self._context_sizing_result = sizing
        n_ctx = sizing.context_window

        # Always log load parameters so container logs have crash context
        logger.info(
            "Loading GGUF: %s — n_ctx=%d (source=%s), n_gpu_layers=%s, "
            "n_batch=%d, flash_attn=%s, chat_format=%s",
            self.model_path, n_ctx, sizing.source,
            "all" if n_gpu_layers == -1 else n_gpu_layers,
            n_batch, flash_attn, self.chat_format or "auto",
        )
        if sizing.vram_info:
            logger.info(
                "VRAM sizing: %s — weights %.1f GiB, KV budget %.1f GiB",
                sizing.vram_info, sizing.model_file_size_gb,
                sizing.estimated_kv_budget_gb,
            )

        model_load_params = {
            "model_path": self.model_path,
            "n_gpu_layers": n_gpu_layers,
            "n_ctx": n_ctx,
            "n_batch": n_batch,
            "flash_attn": flash_attn,
            "chat_format": self.chat_format,  # None = auto-detect
            "verbose": False,
        }

        try:
            # Flush before load so pre-flight info survives a CUDA abort()
            sys.stdout.flush()
            sys.stderr.flush()

            if Llama is None:
                raise ImportError("Llama class is not available from llama_cpp.")
            self.llm_model = Llama(**model_load_params)

            ctx_size = getattr(self.llm_model, 'n_ctx', 'N/A')
            gpu_layers = model_load_params['n_gpu_layers']
            logger.info(
                "Model loaded: Context=%s, Batch=%d, FlashAttn=%s, GPU Layers=%s",
                ctx_size, n_batch, flash_attn,
                "All" if gpu_layers == -1 else gpu_layers,
            )
        except (ValueError, RuntimeError) as e:
            # Context window too large for available VRAM — retry with smaller values
            if "Failed to create llama_context" in str(e):
                fallback_sizes = []
                global_n_ctx = self.config.LLAMA_CPP_N_CTX
                if n_ctx != global_n_ctx and global_n_ctx > 0:
                    fallback_sizes.append(global_n_ctx)
                if n_ctx > 8192:
                    fallback_sizes.append(8192)
                if n_ctx > 4096:
                    fallback_sizes.append(4096)
                fallback_sizes = sorted(set(s for s in fallback_sizes if s < n_ctx), reverse=True)

                for fallback_ctx in fallback_sizes:
                    logger.warning(
                        "Context window %d failed. Retrying with %d...",
                        n_ctx, fallback_ctx,
                    )
                    model_load_params["n_ctx"] = fallback_ctx
                    try:
                        sys.stdout.flush()
                        sys.stderr.flush()
                        self.llm_model = Llama(**model_load_params)
                        logger.info("Model loaded with fallback context: %d", fallback_ctx)
                        if self._context_sizing_result:
                            self._context_sizing_result.context_window = fallback_ctx
                            self._context_sizing_result.source = "fallback-retry"
                        return  # Success
                    except (ValueError, RuntimeError):
                        continue

                logger.error("All context window sizes failed for %s: %s", self.model_path, e)
                raise
            else:
                logger.error("GGUF model load failed for %s: %s", self.model_path, e)
                raise
        except Exception as e:
            logger.error("GGUF model load failed for %s: %s", self.model_path, e)
            raise

    def stream_raw(self, messages: List[Message], stop: list[str] | str | None = None, **kwargs: Any) -> Iterator[str]:
        """
        Stream raw text chunks from llama.cpp without console formatting.

        Used by the API service for SSE streaming.
        """
        if not self.llm_model:
            raise RuntimeError("Llama.cpp model not properly initialized.")

        api_messages = [msg.to_api_format() for msg in messages]
        generation_params = {
            "messages": api_messages,
            "max_tokens": self.effective_max_tokens,
            "temperature": self.config.TEMPERATURE,
            "top_p": self.config.TOP_P,
            "stream": True,
        }
        if stop:
            generation_params["stop"] = stop

        logger.debug(f"stream_raw: calling create_chat_completion with {len(stop) if stop else 0} stop sequences")
        raw_stream = self.llm_model.create_chat_completion(**generation_params)
        logger.debug("stream_raw: got raw_stream, iterating chunks")
        yield from self._iterate_llama_cpp_chunks(raw_stream)

    def _iterate_llama_cpp_chunks(self, stream: Iterator[Dict[str, Any]]) -> Iterator[str]:
        """Extracts content delta from llama.cpp stream chunks."""
        try:
            for chunk in stream:
                choice = chunk.get('choices', [{}])[0]
                if choice.get('finish_reason'):
                    last_finish_reason.set(choice['finish_reason'])
                content = choice.get('delta', {}).get('content')
                if content:
                    yield content
        except Exception as e:
            self.console.print(f"\n[bold red]Error processing llama.cpp stream:[/bold red] {e}")
            logger.exception("Error processing llama.cpp stream")
            # Propagate so callers report a failed turn, not a completed one
            # whose text ends in an error string. Partial deltas already went out.
            raise

    def unload(self) -> None:
        """Unload the GGUF model and free GPU/CPU memory."""
        if self.llm_model is None:
            return
        
        logger.info(f"Unloading GGUF model: {self.model_path}")
        
        try:
            # Delete the model instance
            del self.llm_model
            self.llm_model = None
            
            # Force garbage collection
            import gc
            gc.collect()
            
            # Try to clear CUDA cache if available
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except ImportError:
                pass
            
            if self.config.VERBOSE:
                self.console.print("[green]Model unloaded and memory freed[/green]")
                
        except Exception as e:
            logger.warning(f"Error during model unload: {e}") 
