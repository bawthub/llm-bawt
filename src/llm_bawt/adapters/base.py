from abc import ABC


class ModelAdapter(ABC):
    """Handles model-specific formatting and output quirks.
    
    Adapters are responsible for:
    - Additional stop sequences (beyond tool format handlers)
    - Output cleaning (removing model-specific artifacts)
    """
    
    name: str = "default"
    
    def get_stop_sequences(self) -> list[str]:
        """Model-specific stop sequences (combined with tool handler's)."""
        return []
    
    def clean_output(self, response: str) -> str:
        """Remove model-specific artifacts from output.
        
        Called AFTER streaming completes, BEFORE format handler sanitization.
        Default: passthrough (no cleaning).
        """
        return response
