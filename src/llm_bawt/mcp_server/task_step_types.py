"""Canonical task-step payload types shared by BawtHub MCP tools."""

from __future__ import annotations

from typing import Literal, NotRequired, Required

from pydantic import ConfigDict, with_config
from typing_extensions import TypedDict

StepType = Literal[
    "PLAN",
    "READ_FILE",
    "EDIT_FILE",
    "CREATE_FILE",
    "DELETE_FILE",
    "RUN_COMMAND",
    "SEARCH",
    "ASK_USER",
    "REVIEW",
]

STEP_TYPES: tuple[StepType, ...] = (
    "PLAN",
    "READ_FILE",
    "EDIT_FILE",
    "CREATE_FILE",
    "DELETE_FILE",
    "RUN_COMMAND",
    "SEARCH",
    "ASK_USER",
    "REVIEW",
)
_STEP_TYPE_SET = frozenset(STEP_TYPES)

# Mirrors Prisma TaskStatus; task tools accept str so HTTP can normalize case.
TASK_STATUSES = (
    "QUEUED", "PLANNING", "REFINED", "IN_PROGRESS", "REVIEW", "NEEDS_USER",
    "COMPLETED", "FAILED", "BUG", "CANCELLED", "DELETED", "BLOCKED", "WAITING",
)

# TASK-2115: mirrors Prisma TaskWaitingOn.
WaitingOn = Literal["RESTART", "RELEASE", "DECISION", "EXTERNAL"]

# TASK-2115: what WAITING means, next to BLOCKED in the tool descriptions.
WAITING_DEFINITION = (
    "WAITING is built work parked on one external event (a restart, a release, "
    "a decision or something external); it stays in In Progress on the board and "
    "does not count toward a bot's one active task. QUEUED is work not started. "
    "Entering WAITING requires waiting_on (RESTART, RELEASE, DECISION or EXTERNAL) "
    "and waiting_reason: the event that releases it. Leaving WAITING clears both."
)

# TASK-1368: the user's definition of BLOCKED, the only gate before COMPLETED.
# Shared by the tasks_create/tasks_update docstrings.
BLOCKED_DEFINITION = (
    "BLOCKED is the only gate before COMPLETED and makes the task the user's action "
    "item, so it should be rare. Block only for: (1) a design/product decision "
    "only the user can make; (2) a real-world dependency bots can't satisfy "
    "(restart, deploy/ship, credentials, hardware, an external party); (3) a "
    "change that would go against the user's stated intent, beyond what reasoning "
    "can settle. Never for mandate technicalities, small process deviations, "
    "reviewer nits, bot-vs-bot disagreements (the arbiter mediates) or work waiting "
    "its turn; misusing BLOCKED is a process failure. Entering BLOCKED requires "
    "blocked_reason: what the user must do or decide. Leaving BLOCKED clears it."
)

# TASK-1368: the compact form for tool descriptions, which have a token cap.
BLOCKED_GUIDE = (
    "BLOCKED needs blocked_reason (what the user must do/decide): only their decisions, "
    "ship/restart/credentials/external deps, or intent. Never nits or bot disputes."
)

# Mirrors BawtHub's Prisma StepStatus enum (TASK-1313). Anything else used to
# reach BawtHub and come back as an opaque HTTP 500.
StepStatus = Literal["PENDING", "RUNNING", "COMPLETED", "FAILED", "SKIPPED"]

STEP_STATUSES: tuple[StepStatus, ...] = (
    "PENDING",
    "RUNNING",
    "COMPLETED",
    "FAILED",
    "SKIPPED",
)
_STEP_STATUS_SET = frozenset(STEP_STATUSES)
STEP_STATUS_GUIDE = "|".join(STEP_STATUSES) + "; not IN_PROGRESS"


# TASK-1663: argument validation used to drop unknown keys (e.g. description)
# and the write still succeeded. They are refused before BawtHub is called, and
# the published schema says so. (The docstring is published in tool schemas.)
@with_config(ConfigDict(extra="forbid"))
class TaskStepInput(TypedDict, total=False):
    """JSON shape accepted by task creation and step-list mutation tools."""

    title: Required[str]
    type: NotRequired[StepType]
    status: NotRequired[StepStatus]
    output: NotRequired[str]
    file_path: NotRequired[str]
    filePath: NotRequired[str]


_STEP_INPUT_FIELDS: tuple[str, ...] = tuple(TaskStepInput.__annotations__)


class CheckLinkInput(TypedDict):
    """A page to open to check the change. path starts with "/", no host; 1-4 steps, max 240 chars each."""

    # TASK-1422 "Where to look". BawtHub's src/lib/taskCheckLinks.ts enforces the limits.
    label: str
    path: str
    steps: list[str]


# TASK-5145: mirrors RELEASE_COMPONENTS in BawtHub's frontend/server/lib/releases.ts,
# which validates them. A test in each repo pins the names.
ReleaseComponent = Literal[
    "app", "agent-bridge", "ops-worker", "embed", "frontend",
    "voice-backend", "pocket-tts", "cpu-stt", "moshi-server", "docconv", "installer",
]


class SpecArtifactInput(TypedDict):
    """Playground design spec. Attaching approves it as you; approved_by=user: they said yes."""

    id: Required[str]
    revision: NotRequired[int]
    caption: NotRequired[str]
    approved_by: NotRequired[Literal["user"]]


SPEC_ARTIFACTS_DOC = (
    "Playground artifacts that are the design spec: [{id \"pg_...\", revision?, caption?}]. "
    "Shown on the card as links; the coder pulls each with bh-playground pull <id>. "
    "Naming a revision approves it in your name; approved_by \"user\" only when the user said yes to it."
)


CHECK_LINKS_DOC = (
    'Required for NEEDS_USER: [{label, path "/app/path", steps: 1-4 checks}]; replaces.'
)


def step_type_error(value: object, field: str) -> str | None:
    """Error naming the valid step types, or None when absent or valid."""
    if value is None or (isinstance(value, str) and value in _STEP_TYPE_SET):
        return None
    return f"{field} must be one of: " + ", ".join(STEP_TYPES)


def step_status_error(value: object, field: str) -> str | None:
    """Error naming the valid step statuses, or None when absent or valid."""
    if value is None or (isinstance(value, str) and value in _STEP_STATUS_SET):
        return None
    return f"{field} must be one of: " + ", ".join(STEP_STATUSES)


def validate_step_inputs(steps: list[TaskStepInput]) -> str | None:
    """Return a precise validation error without sending bad data downstream."""
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            return f"steps[{index}] must be an object"
        unknown = sorted(str(key) for key in step if key not in _STEP_INPUT_FIELDS)
        if unknown:
            return (
                f"steps[{index}] has unknown field(s): {', '.join(unknown)}; "
                f"allowed: {', '.join(_STEP_INPUT_FIELDS)}. Nothing was written."
            )
        title = step.get("title")
        if not isinstance(title, str) or not title.strip():
            return f"steps[{index}].title must be a non-empty string"
        error = step_type_error(
            step.get("type"), f"steps[{index}].type"
        ) or step_status_error(step.get("status"), f"steps[{index}].status")
        if error:
            return error
    return None


def normalize_step_inputs(steps: list[TaskStepInput]) -> list[dict]:
    """Map the accepted ``file_path`` alias to the ``filePath`` BawtHub stores.

    BawtHub persists only ``filePath``; a forwarded ``file_path`` was silently
    dropped. ``file_path`` wins when both are given, as in steps_update.
    """
    out: list[dict] = []
    for step in steps:
        entry = {key: value for key, value in step.items() if key not in ("file_path", "filePath")}
        file_path = step.get("file_path", step.get("filePath"))
        if file_path is not None:
            entry["filePath"] = file_path
        out.append(entry)
    return out


def validate_step_updates(updates: list[dict]) -> str | None:
    """Validate steps_update batch entries the same way as step inputs."""
    for index, update in enumerate(updates):
        if not isinstance(update, dict):
            return f"updates[{index}] must be an object"
        if not (update.get("step_id") or update.get("stepId")):
            return f"updates[{index}] needs a step_id"
        error = step_type_error(
            update.get("type"), f"updates[{index}].type"
        ) or step_status_error(update.get("status"), f"updates[{index}].status")
        if error:
            return error
    return None
