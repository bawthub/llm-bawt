"""POST /v1/people/{user_id}/erase: this store's half of "Delete my account" (TASK-4766).

BawtHub is the only caller: it confirms the person first and removes their
sign-in afterwards. No bot can reach it (``bot_admin_access`` doesn't list it).
"""
from fastapi import APIRouter, Depends, HTTPException, Path, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ...person_erasure import ErasureIncomplete, ErasureRefused, erase_person
from ...redis_clients import app_redis
from ...utils.db import get_shared_engine
from ..dependencies import get_service
from .service_auth import read_body, require_service_token

router = APIRouter()


class EraseRequest(BaseModel):
    #: Stored files that BawtHub's tasks show, which stay.
    keep_assets: frozenset[str] = frozenset()


@router.post("/v1/people/{user_id}/erase", tags=["System"], dependencies=[Depends(require_service_token)])
async def erase(request: Request, user_id: str = Path(min_length=1, max_length=255)) -> dict[str, bool]:
    """409: nothing was deleted. 500 ``incomplete``: call again to finish."""
    keep = (await read_body(request, EraseRequest)).keep_assets
    return await run_in_threadpool(_erase, user_id, keep)


def _erase(user_id: str, keep: frozenset[str]) -> dict[str, bool]:
    config = get_service().config
    engine = get_shared_engine(config)
    if engine is None or engine.dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail={"code": "unavailable", "message": "The database is unavailable."})
    redis = app_redis(config)
    try:
        erase_person(engine, user_id, keep=keep, redis=redis)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid", "message": str(exc)}) from exc
    except ErasureRefused as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from exc
    except ErasureIncomplete as exc:
        raise HTTPException(status_code=500, detail={"code": "incomplete", "message": str(exc)}) from exc
    finally:
        if redis is not None:
            redis.close()
    return {"erased": True}
