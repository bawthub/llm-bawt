"""Every scheduled job type in one table: its parameters, the task it runs and its first row."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from ..default_user import default_user_id
from ..setting_definitions import HISTORY_SCOPES
from .tasks import TaskType

# What a profile maintenance job names until the owner account exists.
PROFILE_OWNER_PLACEHOLDER = "user"

# Scheduled-reset continuity: the bot's own ``history_scope`` or one explicit
# canonical scope for this job's resets only. Titles ride the JSON schema
# (``x-enum-titles``, parallel to ``enum``) so the generic editor can label them.
_SCOPE_TITLES = {
    "inline+summaries": "Messages + summaries",
    "inline": "Messages only",
    "summaries": "Summaries only",
    "none": "Nothing (clean start)",
}
if tuple(_SCOPE_TITLES) != HISTORY_SCOPES:
    raise RuntimeError("continuity titles must cover every history scope, in order")
RESET_CONTINUITY_TITLES = {"configured": "Use bot setting", **_SCOPE_TITLES}
ResetContinuity = Literal[tuple(RESET_CONTINUITY_TITLES)]  # type: ignore[valid-type]


class JobParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("model", "constraints_path", "agent_bot_id", mode="before", check_fields=False)
    @classmethod
    def blank_inherits(cls, value):
        return "" if value is None else value


class ProfileMaintenanceParameters(JobParameters):
    entity_id: str = Field(default="user", min_length=1, title="Profile owner")
    entity_type: Literal["user", "bot"] = Field(default="user", title="Profile type")
    dry_run: StrictBool = Field(default=False, title="Dry run")
    model: str = Field(default="", title="Model",
                       description="Blank inherits the shared profile/maintenance model.")


class HistorySummarizationParameters(JobParameters):
    user_id: str = Field(default="system", min_length=1, title="User")
    model: str = Field(default="", title="Model",
                       description="Blank inherits the shared summarization/maintenance model.")
    use_heuristic_fallback: StrictBool = Field(default=True, title="Heuristic fallback",
                                               description="Stores a simple built-in summary when no model is set "
                                                           "or the model can't summarize the text. "
                                                           "During an outage messages wait instead.")
    max_tokens_per_chunk: int = Field(default=4000, strict=True, title="Chunk token limit",
                                      description="Zero or negative disables splitting.")
    session_gap_seconds: int = Field(default=3600, strict=True, ge=0, title="Session gap (seconds)")
    min_messages_per_session: int = Field(default=2, strict=True, ge=1, title="Minimum messages")
    protected_recent_turns: int = Field(default=3, strict=True, ge=0, title="Protected recent turns")
    trigger_tokens: int = Field(default=12000, strict=True, ge=0, title="Summarization trigger",
                                description="Zero uses the model context budget.")


class IdleContextResetParameters(JobParameters):
    resident_tokens_gt: int = Field(
        default=100_000, strict=True, ge=1, le=2_000_000,
        title="Context threshold", description="Reset only above this resident context size (tokens).",
    )
    idle_minutes_gt: int = Field(
        default=15, strict=True, ge=1, le=10_080,
        title="Idle threshold", description="Reset only after more than this many idle minutes.",
    )
    protected_bot_ids: tuple[str, ...] = Field(
        default=(), title="Additional protected bots",
        description="Additional bot IDs to exclude. Bots tagged private or inactive are always excluded.",
    )
    continuity: ResetContinuity = Field(
        default="configured", title="Continuity",
        description=("What the new session carries over. 'Use bot setting' follows each bot's "
                     "history scope; the other choices apply to this job's resets only and never "
                     "change the bot's setting."),
        json_schema_extra={"x-enum-titles": list(RESET_CONTINUITY_TITLES.values())},
    )
    reset_when_prompt_stale: bool = Field(
        default=False, strict=True, title="Reset stale prompts",
        description=("Also reset an idle session whose pinned system prompt is older than the "
                     "current one, at any context size."),
    )
    prompt_stale_settle_minutes: int = Field(
        default=10, strict=True, ge=0, le=1_440, title="Stale settle time",
        description=("Wait this many minutes after the prompt last changed, so a burst of edits "
                     "costs one reset."),
    )

    @property
    def history_scope_override(self) -> str | None:
        """The scope a scheduled reset must use instead of the bot's, if any."""
        return None if self.continuity == "configured" else self.continuity

    @field_validator("protected_bot_ids", mode="before")
    @classmethod
    def validate_protected(cls, value):
        if not isinstance(value, (list, tuple)) or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            raise ValueError("protected_bot_ids must be a list of nonempty bot IDs")
        return tuple(dict.fromkeys(item.strip().lower() for item in value))


class SystemJobParameters(JobParameters):
    user_id: str = Field(
        default="system", min_length=1, title="Task routing identity",
        description="Task routing identity only; it does not restrict this system-wide job's data scope.",
    )


class MediaGcParameters(SystemJobParameters):
    grace_days: int = Field(default=7, strict=True, ge=0, title="Grace period (days)")
    dry_run: StrictBool = Field(default=False, title="Dry run")


class ToolResultGcParameters(SystemJobParameters):
    retention_days: int = Field(default=14, strict=True, ge=0, title="Retention (days)")
    dry_run: StrictBool = Field(default=False, title="Dry run")


class ThreadAutoArchiveParameters(SystemJobParameters):
    days: int = Field(default=30, strict=True, ge=0, title="Idle days before archive",
                      description="0 disables the sweep.")


class GuidanceRunParameters(JobParameters):
    user_id: str = Field(default="", title="Person",
                         description="Whose guidance is drafted from their own history with this bot. "
                                     "Blank never runs.")
    max_evidence: int = Field(default=200, strict=True, ge=1, le=500, title="Evidence per run")


class HarnessVersionParameters(SystemJobParameters):
    constraints_path: str = Field(default="", title="Constraints file",
                                  description="Blank uses the installed harness pins.")
    packages: tuple[str, ...] = Field(default=(), title="Packages",
                                      description="An empty list uses the installed harness package list.")
    agent_bot_id: str = Field(default="", title="Task assignee")
    priority: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(default="MEDIUM", title="Task priority")

    @field_validator("packages", mode="before")
    @classmethod
    def validate_packages(cls, value):
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)) or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            raise ValueError("packages must be a list of nonempty names")
        return value


@dataclass(frozen=True)
class JobSeed:
    """The row a new install starts with; a saved row is never changed by it."""

    interval_minutes: int
    enabled: bool = True  # False waits for an operator to turn it on; True follows SCHEDULER_ENABLED
    wildcard: bool = False  # one row for every bot instead of one for the system
    absorbs_per_bot_rows: bool = False  # older installs had one row per bot
    interval_setting: str = ""  # shared setting that overrides interval_minutes
    daily_at_utc: tuple[int, int] | None = None  # (hour, minute) of the first run
    parameters: Callable[[Any], dict] = lambda _config: {"user_id": "system"}


@dataclass(frozen=True)
class JobSpec:
    parameters: type[JobParameters]
    task_type: TaskType | None = None  # None runs inside the scheduler itself
    priority: int = -1
    explicit_pair: bool = False  # runs only for one named bot and person
    seed: JobSeed | None = None


# Keyed by JobType value, seeded in this order. The daily sweeps start at
# different times so they don't overlap.
JOB_SPECS: dict[str, JobSpec] = {
    # Off until an operator turns it on, never as a side effect of a restart.
    "idle_context_reset": JobSpec(IdleContextResetParameters, seed=JobSeed(
        5, enabled=False, wildcard=True,
        parameters=lambda _config: IdleContextResetParameters().model_dump(mode="json"),
    )),
    "profile_maintenance": JobSpec(
        ProfileMaintenanceParameters, TaskType.PROFILE_MAINTENANCE, priority=5, seed=JobSeed(
            60, wildcard=True, interval_setting="profile_maintenance_interval_minutes",
            parameters=lambda config: {
                "entity_id": default_user_id(config) or PROFILE_OWNER_PLACEHOLDER, "entity_type": "user",
            },
        )),
    "history_summarization": JobSpec(
        HistorySummarizationParameters, TaskType.HISTORY_SUMMARIZATION, seed=JobSeed(
            30, wildcard=True, absorbs_per_bot_rows=True,
            interval_setting="history_summarization_interval_minutes",
            parameters=lambda _config: {
                "user_id": "system", "use_heuristic_fallback": True, "max_tokens_per_chunk": 4000,
            },
        )),
    "media_gc": JobSpec(MediaGcParameters, TaskType.MEDIA_ASSETS_GC, seed=JobSeed(
        1440, daily_at_utc=(4, 0),
        parameters=lambda _config: {"user_id": "system", "grace_days": 7, "dry_run": False},
    )),
    "tool_result_gc": JobSpec(ToolResultGcParameters, TaskType.TOOL_RESULT_GC, seed=JobSeed(
        1440, daily_at_utc=(4, 30),
        parameters=lambda _config: {"user_id": "system", "retention_days": 14, "dry_run": False},
    )),
    # Archives across every bot's threads, so turning it on is a deliberate choice.
    "thread_auto_archive": JobSpec(
        ThreadAutoArchiveParameters, TaskType.THREAD_AUTO_ARCHIVE, seed=JobSeed(
            1440, enabled=False, daily_at_utc=(5, 0),
            parameters=lambda config: {"user_id": "system", "days": int(config.THREADS_AUTO_ARCHIVE_DAYS)},
        )),
    "playground_expiry": JobSpec(SystemJobParameters, TaskType.PLAYGROUND_EXPIRY, seed=JobSeed(5)),
    # The operator sets agent_bot_id, who owns the one open upgrade task.
    "harness_version_check": JobSpec(
        HarnessVersionParameters, TaskType.HARNESS_VERSION_CHECK, seed=JobSeed(
            1440, daily_at_utc=(13, 0),
            parameters=lambda _config: {"user_id": "system", "agent_bot_id": None},
        )),
    "guidance_run": JobSpec(GuidanceRunParameters, TaskType.GUIDANCE_RUN, explicit_pair=True),
}


class JobParameterRegistry:
    """Saved values override current shared defaults; reads never rewrite jobs."""

    @classmethod
    def _defaults(cls, job_type: str, config) -> dict:
        defaults = {}
        if config is not None and job_type == "history_summarization":
            shared = config.resolve_summarization_job()
            defaults.update({key: shared[key] for key in (
                "session_gap_seconds", "min_messages_per_session",
                "protected_recent_turns", "trigger_tokens",
            )})
        return defaults

    @classmethod
    def resolve(cls, job_type: str, config_json: str | None, *, config=None) -> JobParameters:
        model = JOB_SPECS[job_type].parameters
        values = json.loads(config_json) if config_json else {}
        if not isinstance(values, dict):
            raise ValueError("Job parameters must be a JSON object")
        return model.model_validate({**cls._defaults(job_type, config), **values})

    @classmethod
    def describe(cls, job_type: str, config_json: str | None, *, config=None) -> dict:
        if job_type not in JOB_SPECS:
            return {"parameter_schema": None, "parameters": None, "configuration_error": None}
        model = JOB_SPECS[job_type].parameters
        result = {"parameter_schema": model.model_json_schema(), "parameters": None,
                  "configuration_error": None, "stored_parameters": None}
        try:
            result["parameters"] = cls.resolve(job_type, config_json, config=config).model_dump(mode="json")
        except ValueError as exc:
            result["configuration_error"] = str(exc)
            try:
                stored = json.loads(config_json) if config_json else {}
            except ValueError:
                stored = None
            if isinstance(stored, dict):
                # Unvalidated values are a separate repair baseline, never effective policy.
                result["stored_parameters"] = {
                    key: value for key, value in stored.items() if key in model.model_fields
                }
        return result

    @classmethod
    def run_snapshot(cls, job_type: str, config_json: str | None, interval_minutes: int, *,
                     config=None) -> str | None:
        """Persist policy before execution; invalid configuration is evidence too."""
        if job_type not in JOB_SPECS:
            return None
        snapshot = {"interval_minutes": interval_minutes, "parameters": None}
        try:
            snapshot["parameters"] = cls.resolve(job_type, config_json, config=config).model_dump(mode="json")
        except ValueError as exc:
            snapshot["configuration_error"] = str(exc)
        return json.dumps(snapshot)

    @classmethod
    def merge(cls, job_type: str, config_json: str | None, patch: dict, *, config=None) -> str:
        if job_type not in JOB_SPECS:
            raise ValueError("This job still uses legacy settings; per-job parameters are not registered")
        values = json.loads(config_json) if config_json else {}
        if not isinstance(values, dict):
            raise ValueError("Stored job parameters must be a JSON object")
        merged = {**values, **patch}
        resolved = cls.resolve(job_type, json.dumps(merged), config=config)
        # Do not pin inherited controls as a side effect of an unrelated edit.
        # Idle reset retains its original fully materialized repair contract.
        return resolved.model_dump_json(
            include=None if job_type == "idle_context_reset" else set(merged),
        )


class JobConfigurationPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool | None = None
    interval_minutes: int | None = Field(default=None, strict=True, ge=1, le=525_600)
    parameters: dict[str, Any] | None = None

    @field_validator("enabled", "interval_minutes", "parameters", mode="before")
    @classmethod
    def reject_null(cls, value):
        if value is None:
            raise ValueError("Omit unchanged fields; explicit null is not supported")
        return value
