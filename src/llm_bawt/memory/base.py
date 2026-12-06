"""Abstract base class for memory backends."""

from ..utils.bot_identity import require_bot_id
from abc import ABC, abstractmethod
from typing import Any


class MemoryBackend(ABC):
    """Abstract base class for memory backends.
    
    Memory backends provide persistent storage of conversation history.
    All backends must implement add and stats.

    History is isolated per bot - each bot has its own partition.
    
    Attributes:
        config: The application Config object containing settings.
        bot_id: The bot identifier for memory isolation.
    """
    
    def __init__(self, config: Any, bot_id: str = ""):
        """Initialize the memory backend.
        
        Args:
            config: The application Config object. Backends can define their
                   own config fields with the LLM_BAWT_ prefix.
            bot_id: The bot identifier for memory isolation. Each bot maintains
                   its own separate memory space.
        """
        self.config = config
        self.bot_id = require_bot_id(bot_id, type(self).__name__)
    
    @abstractmethod
    def add(self, message_id: str, role: str, content: str, timestamp: float) -> None:
        """Add a message to memory storage.
        
        Args:
            message_id: A unique identifier for the message (UUID string).
            role: The role of the message sender ('user' or 'assistant').
            content: The text content of the message.
            timestamp: Unix timestamp when the message was created.
        """
        pass
    
    @abstractmethod
    def stats(self) -> dict:
        """Get statistics about the memory storage.
        
        Returns:
            A dictionary with message statistics under ``messages``.
        """
        pass
