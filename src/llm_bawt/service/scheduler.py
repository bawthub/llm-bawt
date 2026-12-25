"""Background job scheduler with database persistence."""

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional
from uuid import uuid4

from sqlmodel import Field, SQLModel, Session, select
from sqlalchemy import Column, DateTime, Index, Text, text
from sqlalchemy import delete as sa_delete, update as sa_update
from ..bot_identities import SYSTEM_BOT_ID, WILDCARD_BOT_ID
from ..bot_tags import BehaviorTag, BotTags
from ..default_user import default_user_id
from ..runtime_settings import RuntimeSettingsResolver
from ..utils.bot_partition import sanitize_table_name
from .job_parameters import JOB_SPECS, PROFILE_OWNER_PLACEHOLDER, JobParameterRegistry, JobSeed
from .tasks import Task

logger = logging.getLogger(__name__)

# Longest observed maintenance run is ~10 min; anything RUNNING past this died.
ORPHANED_RUN_TIMEOUT = timedelta(hours=1)


class JobStatus(str, Enum):
    """Status of a job run."""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class JobType(str, Enum):
    """Types of scheduled jobs."""
    PROFILE_MAINTENANCE = "profile_maintenance"
    HISTORY_SUMMARIZATION = "history_summarization"
    MEDIA_GC = "media_gc"
    TOOL_RESULT_GC = "tool_result_gc"
    HARNESS_VERSION_CHECK = "harness_version_check"
    PLAYGROUND_EXPIRY = "playground_expiry"
    SEND_PROMPT = "send_prompt"
    IDLE_CONTEXT_RESET = "idle_context_reset"
    THREAD_AUTO_ARCHIVE = "thread_auto_archive"
    GUIDANCE_RUN = "guidance_run"


MAX_CONCURRENT_JOBS = 2

# Wildcard jobs that skip bots tagged inactive (TASK-1440, TASK-2333).
_INACTIVE_EXCLUDED_JOBS = frozenset({
    JobType.HISTORY_SUMMARIZATION,
})


class ScheduledJob(SQLModel, table=True):
    """Definition of a recurring job."""
    __tablename__ = "scheduled_jobs"
    
    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    job_type: JobType = Field(index=True)
    bot_id: str = Field(index=True, description="Bot this job runs for, or '*' for all")
    enabled: bool = Field(default=True)
    interval_minutes: int = Field(default=60)
    last_run_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    next_run_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), sa_column=Column(DateTime(timezone=True)))
    config_json: Optional[str] = Field(default=None, sa_column=Column(Text), description="Job-specific config as JSON")


class JobRun(SQLModel, table=True):
    """History of job executions."""
    __tablename__ = "job_runs"
    __table_args__ = (
        Index("ix_job_runs_unfinished", "started_at", postgresql_where=text("finished_at IS NULL"),
              sqlite_where=text("finished_at IS NULL")),
    )
    
    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    job_id: str = Field(index=True, foreign_key="scheduled_jobs.id")
    bot_id: str = Field(index=True)
    status: JobStatus = Field(default=JobStatus.PENDING)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), sa_column=Column(DateTime(timezone=True)))
    finished_at: Optional[datetime] = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    duration_ms: Optional[int] = Field(default=None)
    result_json: Optional[str] = Field(default=None, sa_column=Column(Text), description="Success result as JSON")
    error_message: Optional[str] = Field(default=None, sa_column=Column(Text))


class JobScheduler:
    """
    Async scheduler that watches for due jobs and enqueues them.
    
    Usage:
        scheduler = JobScheduler(engine, task_processor)
        await scheduler.start()  # Runs until stopped
        await scheduler.stop()
    """
    
    def __init__(self, engine, task_processor, check_interval: int = 30, *, prompt_sweep=None):
        """
        Args:
            engine: SQLAlchemy engine for job tables
            task_processor: TaskProcessor instance to enqueue tasks
            check_interval: Seconds between checking for due jobs
        """
        self.engine = engine
        self.task_processor = task_processor
        self.check_interval = check_interval
        self._running = False
        self._task: Optional[asyncio.Task] = None
        # Wired only once the durable delivery consumer is ready (TASK-168).
        # Do not consume billable occurrences into an unconsumed outbox on upgrade.
        self._prompt_sweep = prompt_sweep
        self._prompt_task: Optional[asyncio.Task] = None
        self._night_tasks: list[asyncio.Task] = []
        # Each due job runs as its own task, so a slow one holds up only itself.
        self._running_jobs: dict[str, asyncio.Task] = {}
        self._job_slots = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
        self.wake_hub = None  # TASK-2108: set by the app before start()
        # TASK-2109: called after a maintenance run starts or finishes, so open
        # automation pages refresh (the app marks the `maintenance_jobs` topic).
        self.on_runs_changed = None
        from ..utils.background_loops import LoopHealth
        self.maintenance_health = LoopHealth("Maintenance scheduler")
        self.prompt_health = LoopHealth("Prompt scheduler")
    
    async def start(self) -> None:
        """Start the scheduler loop."""
        if self._running:
            return
        
        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        if self._prompt_sweep is not None:
            self._prompt_task = asyncio.create_task(self._run_prompt_loop(), name="prompt-scheduler")
        from .jobs import dreams, memory_update
        from ..utils.background_loops import start_loop
        from .tasks import create_dreams_task, create_memory_update_task

        self._night_tasks = [
            start_loop("dreams", self._run_night_loop(
                dreams.bots_owed_a_dream, create_dreams_task, dreams.CHECK_SECONDS)),
            start_loop("memory-update", self._run_night_loop(
                memory_update.bots_due, create_memory_update_task, memory_update.CHECK_SECONDS)),
            start_loop("topic-reports", self._run_topic_reports_loop()),
        ]
        logger.debug(f"Scheduler started (check interval: {self.check_interval}s)")
    
    async def stop(self) -> None:
        """Stop the scheduler loop gracefully."""
        self._running = False
        tasks = [task for task in (self._task, self._prompt_task, *self._night_tasks, *self._running_jobs.values())
                 if task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        logger.debug("Scheduler stopped")

    async def _run_prompt_loop(self) -> None:
        """Independent cadence: maintenance/model processing cannot delay prompts.

        The 5s timer stays: ``reserve_due`` fires scheduled prompts, so time is
        the trigger. TASK-2108: a committed delivery transition or gate change
        also wakes it, so an occurrence's terminal state reconciles at once.
        """
        from ..utils.commit_wake import wait_for_wake

        wake = self.wake_hub.subscribe() if self.wake_hub is not None else None
        while self._running:
            try:
                await self._prompt_sweep()
                self.prompt_health.succeeded()
            except Exception as exc:
                self.prompt_health.failed(exc)
            await wait_for_wake(wake, 5)
    
    async def _task_failure(self, task) -> str | None:
        """Run one task; why it failed, or None. The runner answers a failure, never raises it."""
        from .tasks import TaskStatus

        result = await self.task_processor.process_task(task)
        failed = result is not None and result.status is TaskStatus.FAILED
        return (result.error or "Task failed") if failed else None

    async def _run_night_loop(self, owed, make_task, every: int) -> None:
        """Work bots do on their own time; ``jobs.dreams`` says why it has no job row."""
        from ..utils.background_loops import this_loop

        health = this_loop()
        while self._running:
            try:
                failures = [await self._task_failure(make_task(bot_id))
                            for bot_id in await asyncio.to_thread(owed, self.task_processor)]
                if failure := next(filter(None, failures), None):
                    raise RuntimeError(failure)
                health.succeeded()
            except Exception as exc:
                health.failed(exc)
            await asyncio.sleep(every)

    async def _run_topic_reports_loop(self) -> None:
        """Each report has its own time of day, and no job row for the reason dreams have none."""
        from .jobs.topic_reports import CHECK_SECONDS, any_due
        from ..utils.background_loops import this_loop
        from .tasks import create_topic_reports_task

        health = this_loop()
        while self._running:
            try:
                if (await asyncio.to_thread(any_due, self.task_processor)
                        and (failure := await self._task_failure(create_topic_reports_task()))):
                    raise RuntimeError(failure)
                health.succeeded()
            except Exception as exc:
                health.failed(exc)
            await asyncio.sleep(CHECK_SECONDS)

    async def _run_loop(self) -> None:
        """Main scheduler loop."""
        while self._running:
            try:
                await self._check_and_run_due_jobs()
                self.maintenance_health.succeeded()
            except Exception as e:
                self.maintenance_health.failed(e)
            
            await asyncio.sleep(self.check_interval)
    
    def _reap_orphaned_runs(self) -> int:
        """Mark maintenance runs stranded in RUNNING by a dead process as FAILED.

        A process that dies mid-run never finalizes its JobRun. Runs older than
        ORPHANED_RUN_TIMEOUT are terminal-marked as interrupted, never re-fired.
        SEND_PROMPT runs are owned by prompt delivery state and are left alone.
        Age-based rather than startup-based so a sibling worker's live run is safe.
        """
        now = datetime.now(timezone.utc)
        maintenance_jobs = select(ScheduledJob.id).where(
            ScheduledJob.job_type != JobType.SEND_PROMPT)
        with Session(self.engine) as session:
            stale = session.exec(select(JobRun).where(
                JobRun.status == JobStatus.RUNNING,
                JobRun.finished_at.is_(None),
                JobRun.started_at < now - ORPHANED_RUN_TIMEOUT,
                JobRun.job_id.in_(maintenance_jobs),
            ).with_for_update(skip_locked=True)).all()
            for run in stale:
                # Real duration is unknown (the process died); elapsed wall time
                # would also overflow the INTEGER column after ~24.9 days.
                run.status = JobStatus.FAILED
                run.finished_at = now
                run.error_message = "interrupted: process exited before the run finished"
                session.add(run)
            session.commit()
        if stale:
            logger.warning("Reaped %d orphaned scheduler run(s) as interrupted", len(stale))
            self._runs_changed()
        return len(stale)

    async def _check_and_run_due_jobs(self) -> None:
        """Start every due job that is not already running."""
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, self._reap_orphaned_runs)
        except Exception:
            logger.exception("Orphaned scheduler run reap failed; continuing with due jobs")

        # Read before the query: a job that finishes meanwhile still looks due in it.
        running = set(self._running_jobs)

        def get_due_jobs():
            with Session(self.engine) as session:
                now = datetime.now(timezone.utc)
                statement = select(ScheduledJob).where(
                    ScheduledJob.enabled.is_(True),
                    ScheduledJob.job_type != JobType.SEND_PROMPT,
                    (ScheduledJob.next_run_at.is_(None)) | (ScheduledJob.next_run_at <= now)
                )
                return session.exec(statement).all()
        
        due_jobs = await loop.run_in_executor(None, get_due_jobs)
        
        for job in due_jobs:
            if job.id not in running:
                self._running_jobs[job.id] = asyncio.create_task(
                    self._run_job(job), name=f"maintenance-job:{job.job_type}")

    async def _run_job(self, job: ScheduledJob) -> None:
        try:
            async with self._job_slots:
                await self._execute_job(job)
        except Exception as exc:
            self.maintenance_health.failed(exc)
            logger.exception("Maintenance job %s failed to run", job.id)
        finally:
            self._running_jobs.pop(job.id, None)

    async def _execute_job(self, job: ScheduledJob) -> None:
        """Execute a single job.

        When ``job.bot_id`` is ``"*"``, the job is expanded into one run per
        bot so that newly-created bots are automatically included without
        needing a restart or per-bot job rows.
        """
        # Expand wildcard jobs into per-bot runs
        if job.bot_id == WILDCARD_BOT_ID and job.job_type == JobType.HISTORY_SUMMARIZATION:
            from llm_bawt.bots import BotManager

            def list_bot_slugs() -> list[str]:
                # BotManager reloads bots from the DB after a registry
                # invalidation, so it must not run on the event loop (TASK-1358).
                return [bot.slug for bot in BotManager(self.task_processor.config).list_bots()]

            all_bots = await asyncio.to_thread(list_bot_slugs)
            if job.job_type in _INACTIVE_EXCLUDED_JOBS and all_bots:
                # History maintenance skips bots tagged inactive.
                # Private bots keep theirs. An unreadable snapshot answers
                # "inactive" for every bot, so nothing runs.
                tags = await asyncio.to_thread(BotTags(self.engine).snapshot)
                skipped = [b for b in all_bots if tags.has(b, BehaviorTag.INACTIVE)]
                if skipped:
                    logger.debug("Wildcard job %s skipping inactive bots: %s", job.job_type, skipped)
                all_bots = [b for b in all_bots if b not in skipped]
            if not all_bots:
                logger.debug("No bots found for wildcard job %s", job.job_type)
                return

            logger.debug(
                "Expanding wildcard job %s to %d bots: %s",
                job.job_type, len(all_bots), all_bots,
            )
            for bot_id in all_bots:
                # Create a lightweight copy with the specific bot_id
                per_bot_job = ScheduledJob(
                    id=job.id,
                    job_type=job.job_type,
                    bot_id=bot_id,
                    enabled=job.enabled,
                    interval_minutes=job.interval_minutes,
                    last_run_at=job.last_run_at,
                    next_run_at=job.next_run_at,
                    config_json=job.config_json,
                )
                await self._execute_single_job(per_bot_job)

            # Update the real job's timestamps
            await self._update_job_timestamps(job)
            return

        await self._execute_single_job(job)

    async def _update_job_timestamps(self, job: ScheduledJob) -> None:
        """Update last_run_at and next_run_at for a job after execution."""
        loop = asyncio.get_event_loop()
        now = datetime.now(timezone.utc)

        def _update():
            with Session(self.engine) as session:
                db_job = session.get(ScheduledJob, job.id)
                if db_job:
                    db_job.last_run_at = now
                    db_job.next_run_at = now + timedelta(minutes=db_job.interval_minutes)
                    session.add(db_job)
                    session.commit()

        await loop.run_in_executor(None, _update)

    async def _execute_single_job(self, job: ScheduledJob) -> None:
        """Execute a single job for a specific bot."""
        logger.debug(f"Running scheduled job: {job.job_type} for bot {job.bot_id}")

        loop = asyncio.get_event_loop()

        # Create job run record
        def create_run():
            with Session(self.engine) as session:
                if job.job_type == JobType.IDLE_CONTEXT_RESET:
                    # Claim the occurrence and its ONE run atomically. A stale
                    # due-list or another worker must not duplicate the sweep.
                    db_job = session.exec(select(ScheduledJob).where(
                        ScheduledJob.id == job.id,
                    ).with_for_update()).first()
                    now = datetime.now(timezone.utc)
                    if (not db_job or not db_job.enabled
                            or (db_job.next_run_at and db_job.next_run_at > now)):
                        return None
                    job.bot_id, job.config_json = db_job.bot_id, db_job.config_json
                    job.interval_minutes = db_job.interval_minutes
                    db_job.last_run_at = now
                    db_job.next_run_at = now + timedelta(minutes=db_job.interval_minutes)
                    session.add(db_job)
                run = JobRun(
                    job_id=job.id,
                    bot_id=job.bot_id,
                    status=JobStatus.RUNNING,
                    result_json=JobParameterRegistry.run_snapshot(
                        job.job_type, job.config_json, job.interval_minutes,
                        config=getattr(self.task_processor, "config", None),
                    ),
                )
                session.add(run)
                session.commit()
                session.refresh(run)
                return run.id, run.result_json

        claimed = await loop.run_in_executor(None, create_run)
        if claimed is None:
            return
        self._runs_changed()
        run_id, result_json = claimed
        start_time = datetime.now(timezone.utc)
        status = JobStatus.RUNNING
        error_message: str | None = None
        interrupted = False

        try:
            snapshot = json.loads(result_json) if result_json else {}
            if snapshot.get("configuration_error"):
                raise ValueError(snapshot["configuration_error"])
            # Both the activity probe and worker use the claimed policy, even
            # if inherited settings change between those two operations.
            policy_job = job.model_copy(update={
                "config_json": json.dumps(snapshot["parameters"]),
            }) if snapshot.get("parameters") is not None else job
            should_run, skip_reason = await loop.run_in_executor(
                None,
                lambda: self._has_new_activity_for_job(policy_job),
            )
            if not should_run:
                status = JobStatus.SKIPPED
                result_json = json.dumps(
                    {
                        "skipped": True,
                        "reason": skip_reason or "No new activity since last run",
                    }
                )
                logger.debug(
                    "Skipping scheduled job %s for bot %s: %s",
                    job.job_type,
                    job.bot_id,
                    skip_reason or "no new activity",
                )
            elif job.job_type == JobType.IDLE_CONTEXT_RESET:
                from .jobs.idle_context_reset import IdleContextResetJob

                snapshot = json.loads(result_json)
                if snapshot.get("configuration_error"):
                    raise ValueError(snapshot["configuration_error"])
                parameters = JOB_SPECS[job.job_type].parameters.model_validate(snapshot["parameters"])
                maintenance = IdleContextResetJob(
                    self.engine, self.task_processor, parameters=parameters,
                )
                result = await maintenance.run(job_id=job.id, run_id=run_id, target_bot=job.bot_id)
                result["interval_minutes"] = job.interval_minutes
                result_json = json.dumps(result)
                status = (JobStatus.FAILED if result["failed"] or result["ambiguous"]
                          else JobStatus.SUCCESS if result["reset"] else JobStatus.SKIPPED)
                if status == JobStatus.FAILED:
                    error_message = "One or more reset operations failed or remain unconfirmed"
            else:
                # Create and execute task based on job type
                task = await loop.run_in_executor(
                    None, lambda: self._create_task_for_job(policy_job),
                )
                if task:
                    task_result = await self.task_processor.process_task(task)
                    # TaskResult has .result (dict) and .status
                    from llm_bawt.service.tasks import TaskStatus as TStatus
                    if task_result.status == TStatus.COMPLETED:
                        result_data = task_result.result or {}
                        status = (JobStatus.FAILED if result_data.get("error") is not None
                                  else JobStatus.SKIPPED if result_data.get("skipped")
                                  else JobStatus.SUCCESS)
                        result_json = json.dumps(result_data)
                        error_message = result_data.get("error")
                    else:
                        status = JobStatus.FAILED
                        result_json = None
                        error_message = task_result.error
                else:
                    status = JobStatus.SKIPPED
                    result_json = None
                    error_message = f"Unknown job type: {job.job_type}"
        except asyncio.CancelledError:
            interrupted = True
            status = JobStatus.FAILED
            error_message = "interrupted: the app shut down before the run finished"
        except Exception as e:
            status = JobStatus.FAILED
            if job.job_type != JobType.IDLE_CONTEXT_RESET:
                result_json = None
            error_message = str(e)
            logger.exception(f"Job {job.id} failed")

        # Update job run record
        finish_time = datetime.now(timezone.utc)
        duration_ms = int((finish_time - start_time).total_seconds() * 1000)
        
        def update_run():
            with Session(self.engine) as session:
                run = session.get(JobRun, run_id)
                if run:
                    run.status = status
                    run.finished_at = finish_time
                    run.duration_ms = duration_ms
                    run.result_json = result_json
                    run.error_message = error_message
                    session.add(run)
                
                # Update job's next_run_at; an interrupted job stays due.
                db_job = session.get(ScheduledJob, job.id)
                if db_job and not interrupted and job.job_type != JobType.IDLE_CONTEXT_RESET:
                    db_job.last_run_at = start_time
                    db_job.next_run_at = start_time + timedelta(minutes=db_job.interval_minutes)
                    session.add(db_job)
                
                session.commit()
        
        await loop.run_in_executor(None, update_run)
        self._runs_changed()
        if interrupted:
            raise asyncio.CancelledError
        if job.job_type == JobType.HARNESS_VERSION_CHECK and status == JobStatus.SUCCESS:
            # TASK-2470: only after the run committed, so a reader sees it.
            from ..harness_versions import publish_latest
            await loop.run_in_executor(None, publish_latest, self.engine,
                                       getattr(self, "config", None))
        logger.debug(f"Job {job.job_type} completed with status {status}")

    def _runs_changed(self) -> None:
        if self.on_runs_changed is None:
            return
        try:
            self.on_runs_changed()
        except Exception:  # noqa: BLE001 - a missed refresh never fails the job
            logger.debug("maintenance run change notice failed", exc_info=True)

    @staticmethod
    def _parse_config_json(config_json: str | None) -> dict:
        """Parse job config JSON safely."""
        if not config_json:
            return {}
        try:
            return json.loads(config_json)
        except Exception:
            return {}

    def _max_timestamp_message_activity(self, bot_id: str) -> float | None:
        """Return latest non-summary message timestamp for a bot.

        Queries the partitioned ``messages`` parent (TASK-571); the
        ``bot_id`` equality prunes the plan to that bot's partition.
        """
        if not bot_id:
            return None
        sql = text(
            """
            SELECT MAX(timestamp) AS latest_ts
            FROM messages
            WHERE bot_id = :bot_id
              AND role != 'summary'
              AND COALESCE(recalled_history, FALSE) = FALSE
            """
        )
        with self.engine.connect() as conn:
            row = conn.execute(sql, {"bot_id": sanitize_table_name(bot_id)}).fetchone()
            if not row:
                return None
            latest_ts = row[0]
            if latest_ts is None:
                return None
            return float(latest_ts)

    def _profile_facts_waiting(self, entity_id: str, entity_type: str) -> tuple[bool, str | None]:
        """Whether the profile has new facts to curate, the job's only work."""
        from ..profiles import STATUS_CANDIDATE, EntityType
        from .dependencies import get_profile_manager

        waiting = get_profile_manager(self.task_processor.config).attributes_with_status(
            EntityType(entity_type), entity_id, (STATUS_CANDIDATE,))
        if waiting:
            return True, f"{len(waiting)} new profile fact(s) to review"
        return False, "No new profile facts to review"

    def _has_pending_history_summaries(
        self,
        bot_id: str,
        job_config: dict | None = None,
    ) -> tuple[bool, int]:
        """Return whether there are currently eligible unsummarized sessions.

        This guards against backlog starvation where no *new* activity happened
        since the previous check, but old sessions are still eligible and
        unsummarized. A failed check raises, and the caller runs the job.
        """
        from .history_summarizer import build_history_summarizer

        job_config = job_config or {}
        summarizer = build_history_summarizer(
            self.task_processor, bot_id, model=job_config.get("model"),
            overrides=job_config, writes=False,
        ).summarizer
        count = len(summarizer.preview_summarizable_sessions())
        return count > 0, count

    def _heuristic_summaries_waiting(self, bot_id: str, job_config: dict) -> bool:
        """Whether a model could still replace a stored heuristic summary."""
        if self.engine is None:
            return False
        from ..memory.summarization import has_replaceable_summaries
        from ..runtime_settings import resolve_job_model

        config = self.task_processor.config
        if not (job_config.get("model") or config.resolve_summarization_job().get("model")
                or resolve_job_model(config, "maintenance_model")):
            return False  # no model to replace them with
        with self.engine.connect() as conn:
            return has_replaceable_summaries(conn, bot_id)

    def _has_new_activity_for_job(self, job: ScheduledJob) -> tuple[bool, str | None]:
        """Return whether this job has relevant new activity since last run."""
        config = (JobParameterRegistry.resolve(
            job.job_type, job.config_json, config=getattr(self.task_processor, "config", None),
        ).model_dump(mode="json") if job.job_type in JOB_SPECS
                  else self._parse_config_json(job.config_json))
        last_run_at = job.last_run_at

        try:
            if job.job_type == JobType.HISTORY_SUMMARIZATION:
                # Primary gate: if there are eligible unsummarized sessions,
                # run even without fresh message activity since last_run_at.
                has_pending, pending_count = self._has_pending_history_summaries(
                    job.bot_id,
                    config,
                )
                if has_pending:
                    return True, f"{pending_count} pending unsummarized session(s)"

                # Secondary gate: new raw activity may create soon-to-be-eligible
                # sessions even when none are currently eligible.
                latest_ts = self._max_timestamp_message_activity(job.bot_id)
                if latest_ts is None:
                    return False, "No conversation messages found"
                if last_run_at is None:
                    return False, "No eligible sessions yet"
                if latest_ts > last_run_at.timestamp():
                    return True, "New conversation activity detected"
                if self._heuristic_summaries_waiting(job.bot_id, config):
                    return True, "Stored heuristic summaries can be replaced"
                return False, "No new conversation activity since last run"

            if job.job_type == JobType.PROFILE_MAINTENANCE:
                entity_type = config.get("entity_type", "user")
                entity_id = profile_entity(config.get("entity_id"), entity_type)
                if not entity_id:
                    return False, "This install has no owner account yet"
                return self._profile_facts_waiting(entity_id, entity_type)
        except Exception as e:
            logger.warning(
                "Activity-gate check failed for job %s (%s); falling back to run: %s",
                job.id,
                job.job_type,
                e,
            )

        return True, None  # the sweeps are cheap, so they always run
    
    def _create_task_for_job(self, job: ScheduledJob) -> Task | None:
        """Use the same effective controls as the API and the run snapshot."""
        spec = JOB_SPECS.get(job.job_type)
        if spec is None or spec.task_type is None:
            return None
        config = JobParameterRegistry.resolve(
            job.job_type, job.config_json, config=getattr(self.task_processor, "config", None),
        ).model_dump(mode="json")
        if spec.explicit_pair and (
            job.bot_id in ("", WILDCARD_BOT_ID) or not config["user_id"].strip()
        ):
            return None
        if job.job_type == JobType.PROFILE_MAINTENANCE:
            config["entity_id"] = (
                profile_entity(config["entity_id"], config["entity_type"]) or config["entity_id"])
        return Task(
            task_type=spec.task_type,
            bot_id=job.bot_id or SYSTEM_BOT_ID,
            # A profile job has no user of its own; it runs as the profile it covers.
            user_id=config["user_id"] if "user_id" in config else config["entity_id"],
            priority=spec.priority,
            payload=config,
        )


def _ensure_job(session: Session, job_type: JobType, make_job, *, absorb: bool = False) -> ScheduledJob:
    """Return the job of ``job_type``, creating it when there is none.

    Older installs had one job per bot. With ``absorb``, only a wildcard counts
    as existing: a new one takes over the per-bot jobs' run history (each run
    keeps its own ``bot_id``) and their rows are removed, in one transaction.
    """
    if session.get_bind().dialect.name == "postgresql":
        # Two app workers starting together must not both create the job.
        session.execute(text("SELECT pg_advisory_xact_lock(hashtext('scheduled-job-bootstrap'))"))
    jobs = session.exec(select(ScheduledJob).where(ScheduledJob.job_type == job_type)).all()
    existing = next((job for job in jobs if not absorb or job.bot_id == WILDCARD_BOT_ID), None)
    if existing is not None:
        session.commit()  # release the advisory lock
        return existing
    created = make_job()
    session.add(created)
    session.flush()
    legacy_ids = [job.id for job in jobs]
    try:
        if legacy_ids:
            moved = session.execute(
                sa_update(JobRun).where(JobRun.job_id.in_(legacy_ids)).values(job_id=created.id)
            ).rowcount
            session.execute(sa_delete(ScheduledJob).where(ScheduledJob.id.in_(legacy_ids)))
        session.commit()
    except Exception:
        session.rollback()
        raise
    if legacy_ids:
        logger.info(
            "Migrated %d per-bot %s jobs to wildcard, keeping %d runs",
            len(legacy_ids), job_type.value, moved,
        )
    else:
        logger.debug("Created %s job", job_type.value)
    return created


def profile_entity(entity_id: str | None, entity_type: str) -> str:
    """Whose profile a maintenance job covers; ``""`` when there is no owner yet.

    A job seeded before the owner account existed names a placeholder.
    """
    if entity_type == "user" and (entity_id or PROFILE_OWNER_PLACEHOLDER) == PROFILE_OWNER_PLACEHOLDER:
        return default_user_id()
    return entity_id or ""


def _name_profile_owner(session: Session, job: ScheduledJob, config) -> None:
    """Replace a stored placeholder with the owner, so the job shows a real person."""
    try:
        stored = json.loads(job.config_json) if job.config_json else {}
    except ValueError:
        return  # reported by the job API; never overwritten here
    if not isinstance(stored, dict) or stored.get("entity_type", "user") != "user":
        return
    owner = default_user_id(config)
    if not owner or stored.get("entity_id") != PROFILE_OWNER_PLACEHOLDER \
            or owner == PROFILE_OWNER_PLACEHOLDER:
        return
    job.config_json = json.dumps({**stored, "entity_id": owner})
    session.add(job)
    session.commit()
    logger.info("Profile maintenance now covers the install owner")


def _seed_job(job_type: JobType, seed: JobSeed, config, settings: RuntimeSettingsResolver) -> ScheduledJob:
    interval = seed.interval_minutes
    if seed.interval_setting:
        interval = int(settings.resolve(
            seed.interval_setting, getattr(config, seed.interval_setting.upper(), interval)))
    next_run = None
    if seed.daily_at_utc is not None:
        now = datetime.now(timezone.utc)
        hour, minute = seed.daily_at_utc
        next_run = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(days=1)
    return ScheduledJob(
        job_type=job_type,
        bot_id=WILDCARD_BOT_ID if seed.wildcard else SYSTEM_BOT_ID,
        enabled=seed.enabled and config.SCHEDULER_ENABLED,
        interval_minutes=interval,
        next_run_at=next_run,
        config_json=json.dumps(seed.parameters(config)),
    )


def init_default_jobs(engine, config) -> None:
    """Create each job of ``JOB_SPECS`` that this install doesn't have yet."""
    settings = RuntimeSettingsResolver(config=config)
    with Session(engine) as session:
        for name, spec in JOB_SPECS.items():
            if spec.seed is None:
                continue
            job_type, seed = JobType(name), spec.seed
            job = _ensure_job(
                session, job_type, lambda: _seed_job(job_type, seed, config, settings),
                absorb=seed.absorbs_per_bot_rows,
            )
            if job_type == JobType.PROFILE_MAINTENANCE:
                _name_profile_owner(session, job, config)
