"""Which model does one bot's background jobs, and which it could use instead (TASK-4776)."""
from typing import Any

from fastapi import APIRouter, HTTPException

from ...runtime_settings import resolve_job_model
from ...setting_definitions import JOB_MODEL_OWN, JOB_MODEL_SHARED
from ..dependencies import get_service
from ..jobs.job_model import bot_model, own_choice, own_model_problem, shared_job_model

router = APIRouter()


def _name(config: Any, ref: str | None) -> str | None:
    if not ref:
        return None
    try:
        return config.ensure_model_catalog().resolve_endpoint(ref, harness="background").model.display_name
    except Exception:  # noqa: BLE001 - not in the catalog, or not usable for jobs: its ref still says which
        return ref


@router.get("/v1/bots/{slug}/job-model", tags=["System"])
def bot_job_model(slug: str) -> dict[str, Any]:
    """The bot's choice, and for each option its model and why it can't be used, if it can't."""
    config, slug = get_service().config, slug.strip().lower()
    found, own_ref = bot_model(config, slug)
    if not found:
        raise HTTPException(status_code=404, detail="Bot not found")
    setting = resolve_job_model(config, "maintenance_model")
    if setting:
        picked, problem = shared_job_model(config, setting, slug)
        shared_ref = picked.ref
    else:
        shared_ref, problem = None, "No shared job model is set"
    return {
        "choice": JOB_MODEL_OWN if own_choice(config, slug) else JOB_MODEL_SHARED,
        "shared": {"ref": shared_ref, "name": _name(config, shared_ref), "problem": problem},
        "own": {"ref": own_ref, "name": _name(config, own_ref), "problem": own_model_problem(config, slug)},
    }
