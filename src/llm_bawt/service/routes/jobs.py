"""Scheduler job and run history routes."""

import json

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import ColumnElement, func
from sqlmodel import Session, select

from ...bot_identities import RESERVED_JOB_BOT_IDS
from ...bot_tags import BotTags
from ...utils.config import has_database_credentials
from ..dependencies import get_profile_manager, get_service
from ..job_parameters import JOB_SPECS, JobConfigurationPatch, JobParameterRegistry
from ..schemas import JobRunInfo, JobRunsResponse, ScheduledJobInfo, ScheduledJobsResponse
from ..state_events import MAINTENANCE_JOBS, mark
from ..scheduler import JobRun, JobStatus, JobType, ScheduledJob
from .service_auth import LimitedTo

router = APIRouter()


def _parameter_config(job_type):
    """Only these defaults inherit shared runtime configuration."""
    return get_service().config if job_type == JobType.HISTORY_SUMMARIZATION else None


def _mark_jobs_changed() -> None:
    """Tell open Automation pages (TASK-2109); never fails the write."""
    try:
        mark(get_service(), MAINTENANCE_JOBS)
    except RuntimeError:  # service not initialized (tests, CLI use)
        pass


def _get_scheduler_engine():
    service = get_service()
    if not has_database_credentials(service.config):
        raise HTTPException(status_code=503, detail="Job scheduler requires database connection")

    return get_profile_manager(service.config).engine


def _only_visible(column, engine) -> ColumnElement[bool]:
    """Rows a non-admin may see: shared work, and bots that aren't private.

    Unreadable bot tags leave only the shared work.
    """
    tags = BotTags(engine).snapshot()
    return column.in_((tags.known_bots - tags.private_bots) | RESERVED_JOB_BOT_IDS)


def _without_identities(described: dict) -> dict:
    """A job's settings for a non-admin: none that name a person or a bot.

    ``stored_parameters`` and ``configuration_error`` hold unchecked values.
    """
    def named(key: str) -> bool:
        return key.endswith(("_id", "_ids"))

    schema, parameters = described["parameter_schema"], described["parameters"]
    if schema:
        schema = {**schema, "properties": {
            key: value for key, value in schema.get("properties", {}).items() if not named(key)}}
    if parameters:
        parameters = {key: value for key, value in parameters.items() if not named(key)}
    return {
        "parameter_schema": schema, "parameters": parameters, "stored_parameters": None,
        "configuration_error": described["configuration_error"] and "Ask an admin to check this job's settings.",
    }


def _latest_runs_by_job(session: Session, job_ids: list) -> dict:
    """Return each job's most recent run, read as one ranked query for the page."""
    if not job_ids:
        return {}
    rank = (
        func.row_number()
        .over(partition_by=JobRun.job_id, order_by=JobRun.started_at.desc())
        .label("run_rank")
    )
    ranked = select(JobRun.id.label("run_id"), rank).where(JobRun.job_id.in_(job_ids)).subquery()
    runs = session.exec(
        select(JobRun).join(ranked, JobRun.id == ranked.c.run_id).where(ranked.c.run_rank == 1)
    ).all()
    return {run.job_id: run for run in runs}


@router.post("/v1/jobs/{job_type}/trigger", tags=["Jobs"])
def trigger_job(job_type: str):
    """Trigger a scheduled job to run immediately.

    Sets the job's next_run_at to the past so the scheduler picks it up
    on its next check interval.
    """
    from datetime import datetime, timedelta, timezone

    engine = _get_scheduler_engine()

    valid_types = {jt.value for jt in JobType if jt != JobType.SEND_PROMPT}
    normalized_job_type = job_type.strip().lower()
    if normalized_job_type not in valid_types:
        raise HTTPException(status_code=400, detail=f"Invalid job_type '{job_type}'")

    job_type_enum = JobType(normalized_job_type)

    with Session(engine) as session:
        job = session.exec(
            select(ScheduledJob).where(ScheduledJob.job_type == job_type_enum)
        ).first()

        if not job:
            raise HTTPException(
                status_code=404,
                detail=f"No scheduled job found for type: {job_type}"
            )

        # Set next_run_at to past to trigger immediate run
        job.next_run_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        session.add(job)
        session.commit()

    _mark_jobs_changed()
    return {"success": True, "job_type": normalized_job_type}


@router.patch("/v1/jobs/{job_id}", tags=["Jobs"])
def update_job_configuration(job_id: str, patch: JobConfigurationPatch):
    """Edit one maintenance job atomically, without touching legacy resolvers."""
    from datetime import datetime, timedelta, timezone

    from pydantic import ValidationError

    with Session(_get_scheduler_engine()) as session:
        job = session.exec(select(ScheduledJob).where(
            ScheduledJob.id == job_id, ScheduledJob.job_type != JobType.SEND_PROMPT,
        ).with_for_update()).first()
        if job is None:
            raise HTTPException(status_code=404, detail="Scheduled maintenance job not found")
        try:
            if "parameters" in patch.model_fields_set:
                job.config_json = JobParameterRegistry.merge(
                    job.job_type, job.config_json, patch.parameters, config=_parameter_config(job.job_type),
                )
            # Invalid parameters may be paused, but never enabled through this API.
            if patch.enabled is True and job.job_type in JOB_SPECS:
                JobParameterRegistry.resolve(job.job_type, job.config_json, config=_parameter_config(job.job_type))
        except ValidationError as exc:
            errors = exc.errors(include_context=False, include_input=False, include_url=False)
            for error in errors:
                error["loc"] = ["body", "parameters", *error["loc"]]
            raise HTTPException(status_code=422, detail=errors) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        reschedule = (
            patch.interval_minutes is not None and patch.interval_minutes != job.interval_minutes
        ) or (patch.enabled is True and not job.enabled)
        if patch.interval_minutes is not None:
            job.interval_minutes = patch.interval_minutes
        if patch.enabled is not None:
            job.enabled = patch.enabled
        if reschedule:
            job.next_run_at = datetime.now(timezone.utc) + timedelta(minutes=job.interval_minutes)
        session.add(job)
        session.commit()
    _mark_jobs_changed()
    return {"success": True, "job_id": job_id}


@router.get("/v1/jobs", response_model=ScheduledJobsResponse, tags=["Jobs"])
def list_scheduled_jobs(
    job_type: str | None = Query(None, description="Filter by job type"),
    bot_id: str | None = Query(None, description="Filter by bot ID"),
    enabled: bool | None = Query(None, description="Filter by enabled/disabled"),
    limit: int = Query(100, ge=1, le=500, description="Max rows to return"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    limited: LimitedTo = None,
):
    """List scheduler jobs with latest run status.

    A non-admin gets no private bot's jobs, no errors and no one's identity.
    """
    engine = _get_scheduler_engine()

    valid_job_types = {jt.value for jt in JobType if jt != JobType.SEND_PROMPT}
    normalized_job_type = job_type.strip().lower() if job_type else None
    if normalized_job_type and normalized_job_type not in valid_job_types:
        raise HTTPException(status_code=400, detail=f"Invalid job_type '{job_type}'")

    normalized_bot_id = bot_id.strip().lower() if bot_id else None

    # Prompt schedules require the owner-scoped API, not maintenance routes.
    conditions: list = [ScheduledJob.job_type != JobType.SEND_PROMPT]
    if normalized_job_type:
        conditions.append(ScheduledJob.job_type == normalized_job_type)
    if normalized_bot_id:
        conditions.append(ScheduledJob.bot_id == normalized_bot_id)
    if enabled is not None:
        conditions.append(ScheduledJob.enabled.is_(enabled))
    if limited is not None:
        conditions.append(_only_visible(ScheduledJob.bot_id, engine))

    statement = select(ScheduledJob)
    count_statement = select(func.count()).select_from(ScheduledJob)
    if conditions:
        statement = statement.where(*conditions)
        count_statement = count_statement.where(*conditions)
    statement = statement.order_by(ScheduledJob.job_type, ScheduledJob.bot_id)

    with Session(engine) as session:
        total_count = int(session.exec(count_statement).one() or 0)
        jobs = session.exec(statement.offset(offset).limit(limit)).all()

        latest_runs = _latest_runs_by_job(session, [job.id for job in jobs])

        items: list[ScheduledJobInfo] = []
        for job in jobs:
            latest_run = latest_runs.get(job.id)
            described = JobParameterRegistry.describe(
                job.job_type, job.config_json, config=_parameter_config(job.job_type))

            items.append(
                ScheduledJobInfo(
                    id=job.id,
                    job_type=job.job_type.value if hasattr(job.job_type, "value") else str(job.job_type),
                    bot_id=job.bot_id,
                    enabled=job.enabled,
                    **(described if limited is None else _without_identities(described)),
                    interval_minutes=job.interval_minutes,
                    last_run_at=job.last_run_at,
                    next_run_at=job.next_run_at,
                    created_at=job.created_at,
                    last_status=(
                        latest_run.status.value if latest_run and hasattr(latest_run.status, "value")
                        else (str(latest_run.status) if latest_run else None)
                    ),
                    last_duration_ms=latest_run.duration_ms if latest_run else None,
                    last_error=latest_run.error_message if latest_run and limited is None else None,
                )
            )

    return ScheduledJobsResponse(
        jobs=items,
        total_count=total_count,
        filters={
            "job_type": normalized_job_type,
            "bot_id": normalized_bot_id,
            "enabled": enabled,
            "limit": limit,
            "offset": offset,
        },
    )


@router.get("/v1/jobs/runs", response_model=JobRunsResponse, tags=["Jobs"])
def list_job_runs(
    job_id: str | None = Query(None, description="Filter by scheduled job ID"),
    job_type: str | None = Query(None, description="Filter by job type"),
    bot_id: str | None = Query(None, description="Filter by bot ID"),
    status: str | None = Query(None, description="Filter by run status"),
    include_result: bool = Query(False, description="Include parsed result payload"),
    limit: int = Query(100, ge=1, le=1000, description="Max rows to return"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    limited: LimitedTo = None,
):
    """List scheduler run history.

    A non-admin gets when each run happened and how it ended. Its result and
    error can quote anyone's data.
    """
    engine = _get_scheduler_engine()

    valid_job_types = {jt.value for jt in JobType if jt != JobType.SEND_PROMPT}
    valid_statuses = {js.value for js in JobStatus}

    normalized_job_type = job_type.strip().lower() if job_type else None
    if normalized_job_type and normalized_job_type not in valid_job_types:
        raise HTTPException(status_code=400, detail=f"Invalid job_type '{job_type}'")

    normalized_status = status.strip().lower() if status else None
    if normalized_status and normalized_status not in valid_statuses:
        raise HTTPException(status_code=400, detail=f"Invalid status '{status}'")

    normalized_bot_id = bot_id.strip().lower() if bot_id else None
    normalized_job_id = job_id.strip() if job_id else None

    with Session(engine) as session:
        # Build job-type lookup map (and optional job type filter set).
        job_lookup: dict[str, str] = {}
        for row in session.exec(select(ScheduledJob).where(ScheduledJob.job_type != JobType.SEND_PROMPT)).all():
            jtype = row.job_type.value if hasattr(row.job_type, "value") else str(row.job_type)
            job_lookup[row.id] = jtype

        filtered_job_ids: set[str] | None = None
        if normalized_job_type:
            filtered_job_ids = {jid for jid, jtype in job_lookup.items() if jtype == normalized_job_type}
            if not filtered_job_ids:
                return JobRunsResponse(runs=[], total_count=0, filters={
                    "job_id": normalized_job_id,
                    "job_type": normalized_job_type,
                    "bot_id": normalized_bot_id,
                    "status": normalized_status,
                    "include_result": include_result,
                    "limit": limit,
                    "offset": offset,
                })

        conditions: list = [JobRun.job_id.in_(
            select(ScheduledJob.id).where(ScheduledJob.job_type != JobType.SEND_PROMPT)
        )]
        if normalized_job_id:
            conditions.append(JobRun.job_id == normalized_job_id)
        if normalized_bot_id:
            conditions.append(JobRun.bot_id == normalized_bot_id)
        if normalized_status:
            conditions.append(JobRun.status == normalized_status)
        if filtered_job_ids is not None:
            conditions.append(JobRun.job_id.in_(filtered_job_ids))
        if limited is not None:
            conditions.append(_only_visible(JobRun.bot_id, engine))

        statement = select(JobRun)
        count_statement = select(func.count()).select_from(JobRun)
        if conditions:
            statement = statement.where(*conditions)
            count_statement = count_statement.where(*conditions)
        statement = statement.order_by(JobRun.started_at.desc())

        total_count = int(session.exec(count_statement).one() or 0)
        runs = session.exec(statement.offset(offset).limit(limit)).all()

        items = []
        for run in runs:
            parsed_result = None
            if include_result and run.result_json and limited is None:
                try:
                    parsed_result = json.loads(run.result_json)
                except Exception:
                    parsed_result = run.result_json

            status_value = run.status.value if hasattr(run.status, "value") else str(run.status)
            items.append(
                JobRunInfo(
                    id=run.id,
                    job_id=run.job_id,
                    job_type=job_lookup.get(run.job_id),
                    bot_id=run.bot_id,
                    status=status_value,
                    started_at=run.started_at,
                    finished_at=run.finished_at,
                    duration_ms=run.duration_ms,
                    error_message=run.error_message if limited is None else None,
                    result=parsed_result,
                )
            )

    return JobRunsResponse(
        runs=items,
        total_count=total_count,
        filters={
            "job_id": normalized_job_id,
            "job_type": normalized_job_type,
            "bot_id": normalized_bot_id,
            "status": normalized_status,
            "include_result": include_result,
            "limit": limit,
            "offset": offset,
        },
    )
