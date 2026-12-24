"""
llm-bawt Background Service

An async service for:
- Context compaction/summarization
- Embedding generation
- OpenAI-compatible API server

Run the service:
    python -m llm_bawt.service
    # or
    llm-service --port 8642
    llm-service --verbose  # Show request/response details
    llm-service --debug    # Low-level DEBUG logging
"""

from .tasks import TaskType, Task, TaskResult
from .logging import ServiceLogger, get_service_logger, setup_service_logging

__all__ = [
    "TaskType",
    "Task",
    "TaskResult",
    "ServiceLogger",
    "get_service_logger",
    "setup_service_logging",
]
