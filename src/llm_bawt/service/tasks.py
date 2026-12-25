"""
Task definitions for the background service.
"""

from ..utils.bot_identity import require_bot_id
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
import uuid


class TaskType(Enum):
    """Types of tasks the background service can handle."""
    PROFILE_MAINTENANCE = "profile_maintenance"
    HISTORY_SUMMARIZATION = "history_summarization"
    MEDIA_ASSETS_GC = "media_assets_gc"
    TOOL_RESULT_GC = "tool_result_gc"
    HARNESS_VERSION_CHECK = "harness_version_check"
    PLAYGROUND_EXPIRY = "playground_expiry"
    THREAD_AUTO_ARCHIVE = "thread_auto_archive"
    GUIDANCE_RUN = "guidance_run"
    HISTORY_COMPACTION = "history_compaction"
    DREAMS = "dreams"
    TOPIC_REPORTS = "topic_reports"
    MEMORY_UPDATE = "memory_update"


class TaskStatus(Enum):
    """Status of a background task."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    """A task to be processed by the background service."""
    
    task_type: TaskType
    payload: dict[str, Any]
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    bot_id: str = ""
    user_id: str = ""  # Required - caller must set this
    priority: int = 0  # Higher = more urgent
    
    def __post_init__(self):
        if not self.user_id:
            raise ValueError("user_id is required for Task")
        self.bot_id = require_bot_id(self.bot_id, "Task")
    
    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "payload": self.payload,
            "created_at": self.created_at.isoformat(),
            "bot_id": self.bot_id,
            "user_id": self.user_id,
            "priority": self.priority,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        user_id = data.get("user_id")
        if not user_id:
            raise ValueError("user_id is required in Task data")
        return cls(
            task_id=data["task_id"],
            task_type=TaskType(data["task_type"]),
            payload=data["payload"],
            created_at=datetime.fromisoformat(data["created_at"]),
            bot_id=data.get("bot_id", ""),
            user_id=user_id,
            priority=data.get("priority", 0),
        )


@dataclass
class TaskResult:
    """Result of a processed task."""
    
    task_id: str
    status: TaskStatus
    result: Any = None
    error: str | None = None
    processing_time_ms: float = 0.0
    completed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    
    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "processing_time_ms": self.processing_time_ms,
            "completed_at": self.completed_at.isoformat(),
        }


# Tasks that no scheduled job describes (see job_parameters.JOB_SPECS for those).

def create_topic_reports_task(user_id: str = "system") -> Task:
    """Make every topic report that is due (TASK-4073)."""
    return Task(task_type=TaskType.TOPIC_REPORTS, bot_id="system", user_id=user_id, payload={})


def create_dreams_task(bot_id: str, user_id: str = "system") -> Task:
    """Give one bot the dreams it is owed (TASK-4061)."""
    return Task(task_type=TaskType.DREAMS, bot_id=bot_id, user_id=user_id, priority=-1, payload={})


def create_memory_update_task(bot_id: str, user_id: str = "system", **payload: Any) -> Task:
    """Have one bot go over what it hasn't yet; ``payload`` as in ``jobs.memory_update.run``."""
    return Task(task_type=TaskType.MEMORY_UPDATE, bot_id=bot_id, user_id=user_id, priority=-1, payload=payload)


def create_history_compaction_task(
    bot_id: str, user_id: str, *, session_id: str | None, threshold: int, target: int,
    priority: int = 5,
) -> Task:
    """Compact the user's current thread with this chat bot now (TASK-3189).

    ``session_id`` is the turn's explicit thread; None means the active one.
    ``threshold``/``target`` are the turn's window in tokens.
    """
    return Task(
        task_type=TaskType.HISTORY_COMPACTION,
        bot_id=bot_id,
        user_id=user_id,
        priority=priority,
        payload={"session_id": session_id, "threshold": int(threshold), "target": int(target)},
    )
