"""POST /v1/people/{user_id}/erase: this store's half of "Delete my account" (TASK-4766).

BawtHub is the only caller: it confirms the person first and removes their
sign-in afterwards. No bot can reach it (``bot_admin_access`` doesn't list it).
"""
from fastapi import APIRouter, Depends, HTTPException, Path

from ...person_erasure import ErasureIncomplete, ErasureRefused, erase_person
from ...utils.db import get_shared_engine
from ..dependencies import get_service
from .service_auth import require_service_token

router = APIRouter()


@router.post("/v1/people/{user_id}/erase", tags=["System"], dependencies=[Depends(require_service_token)])
def erase(user_id: str = Path(min_length=1, max_length=255)) -> dict[str, bool]:
    """409: nothing was deleted. 500 ``incomplete``: call again to finish."""
    engine = get_shared_engine(get_service().config)
    if engine is None or engine.dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail={"code": "unavailable", "message": "The database is unavailable."})
    try:
        erase_person(engine, user_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid", "message": str(exc)}) from exc
    except ErasureRefused as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from exc
    except ErasureIncomplete as exc:
        raise HTTPException(status_code=500, detail={"code": "incomplete", "message": str(exc)}) from exc
    return {"erased": True}
