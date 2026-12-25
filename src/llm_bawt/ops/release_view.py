"""What a release job shows, read from the job itself (TASK-4055).

A ``release_orchestrate`` job carries one JSON summary: in ``progress_json``
while it runs and in ``output_tail`` once it ends. There is no other release
record.
"""
from __future__ import annotations

import json
from typing import Any

RELEASE_OUTPUT_SCHEMA = "llm-bawt.ops.release/v1"
#: ``host_unit_name`` of every release job, set at dispatch.
RELEASE_UNIT_PREFIX = "release:"

BUILD_FAILED_SAFE = "build_failed_safe"
BUILD_CANCELLED = "build_cancelled"
BUILD_COMPLETE = "build_complete"
DEPLOYING = "deploying"
DEPLOYED = "deployed"
DEPLOY_RESTORED = "deploy_failed_restored"
DEPLOY_DECLINED = "deploy_declined"
LOST = "lost_requires_inspection"
TERMINAL = frozenset({BUILD_FAILED_SAFE, BUILD_CANCELLED, DEPLOYED, DEPLOY_RESTORED, DEPLOY_DECLINED, LOST})

_FIELDS = ("version", "tag", "digest", "image_repository", "source_sha", "github_run_id", "github_run_attempt",
           "github_run_url", "deploy_job_id", "error_code", "error_text")


def is_release_job(job) -> bool:
    return (job.host_unit_name or "").startswith(RELEASE_UNIT_PREFIX)


def release_summary(job) -> dict[str, Any] | None:
    """The job's release summary; None for any other job."""
    if not is_release_job(job):
        return None
    try:
        value = json.loads(job.output_tail or job.progress_json or "")
    except ValueError:
        value = None
    if isinstance(value, dict) and value.get("schema") == RELEASE_OUTPUT_SCHEMA:
        return value
    # Just dispatched, or ended without a readable result.
    return {"state": LOST if job.finished_at else "dispatching_build", "error_text": job.error_text}


def release_status(job) -> dict[str, Any] | None:
    """The short form on every job row."""
    summary = release_summary(job)
    if summary is None:
        return None
    return {"id": job.id, "state": summary["state"], "terminal": summary["state"] in TERMINAL,
            "error_code": summary.get("error_code"), "error_text": summary.get("error_text")}


def release_run(job) -> dict[str, Any]:
    """One row of the Releases page."""
    from .release_spec import release_request_id

    row, summary = job.to_api(include_output=False), release_summary(job)
    snapshot = json.loads(job.invocation_snapshot_json or "{}")
    args, spec = snapshot.get("resolved_args") or {}, snapshot.get("spec") or {}
    events = summary.get("events") or []
    return {
        **row["release"], **{key: summary.get(key) for key in _FIELDS},
        "parent_job_id": job.id, "release_request_id": release_request_id(job.id),
        "release_task": args.get("release_task") or "", "bump": args.get("bump") or "",
        "github_repository": spec.get("github_repository") or "", "canonical_branch": spec.get("canonical_branch") or "",
        "release_plan": snapshot.get("release_source") or {},
        "rerun_count": int(summary.get("rerun_count") or 0), "deployable": bool(summary.get("digest")),
        "created_at": row["submitted_at"], "finished_at": row["finished_at"],
        "updated_at": row["finished_at"] or (events[-1]["at"] if events else row["dispatched_at"] or row["submitted_at"]),
    }


def release_events(job) -> list[dict[str, Any]]:
    """The recorded steps. Releases before TASK-4055 kept theirs in tables since dropped."""
    return [{"id": f"{job.id}:{number}", "sequence": number, "event_type": event.get("event") or "",
             "state": event.get("state") or "", "created_at": event.get("at"),
             "detail": {"message": event["message"]} if event.get("message") else {}}
            for number, event in enumerate(release_summary(job).get("events") or [], 1)]


def production_identity(job, deploy_job) -> dict[str, Any] | None:
    """What the deploy worker verified when this release finished; never a live read."""
    from .image_deploy import parse_deployment

    summary = release_summary(job)
    record = parse_deployment(deploy_job.output_tail) if deploy_job and deploy_job.state == "succeeded" else None
    if summary["state"] != DEPLOYED or not record:
        return None
    health = record.get("health") or {}
    baked = health.get("release") or {}
    if (health.get("status") != "healthy" or baked.get("version") != summary["version"]
            or baked.get("sourceSha") != summary["source_sha"]
            or str(baked.get("workflowRunId")) != str(summary["github_run_id"])
            or (record.get("deployed") or {}).get("image_ref")
            != f"{summary['image_repository']}@{summary['digest']}"):
        return None
    return {"version": summary["version"], "source_sha": summary["source_sha"], "digest": summary["digest"],
            "workflow_run_id": summary["github_run_id"],
            "verified_at": job.to_api(include_output=False)["finished_at"]}
