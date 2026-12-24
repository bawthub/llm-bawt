"""TASK-3998: an oversized request is refused while it arrives, by every reader."""
from __future__ import annotations

import pytest
from fastapi import APIRouter, FastAPI, File, Request, UploadFile
from fastapi.testclient import TestClient
from pydantic import BaseModel

from llm_bawt.service.request_body import capped_route
from llm_bawt.service.routes import all_routers


class _Note(BaseModel):
    text: str


@pytest.fixture
def client():
    router = APIRouter(route_class=capped_route(lambda: 300, "too big", {"X-Cap": "1"}))

    @router.post("/raw")
    async def raw(request: Request):
        return {"size": len(await request.body())}

    @router.post("/json")
    def note(body: _Note):
        return {"size": len(body.text)}

    @router.post("/form")
    async def form(file: UploadFile = File()):
        return {"size": len(await file.read())}

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.mark.parametrize("path,send", [
    ("/raw", lambda n: {"content": b"x" * n}),
    ("/raw", lambda n: {"content": (b"x" for _ in range(n))}),  # no Content-Length
    ("/json", lambda n: {"json": {"text": "x" * n}}),
    ("/form", lambda n: {"files": {"file": ("a.txt", b"x" * n)}}),
])
def test_the_cap_covers_every_way_a_body_is_read(client, path, send):
    assert client.post(path, **send(20)).json() == {"size": 20}
    refused = client.post(path, **send(400))
    assert (refused.status_code, refused.json(), refused.headers["X-Cap"]) == (413, {"detail": "too big"}, "1")


def test_large_body_endpoints_are_capped():
    capped = {(route.path, method) for router in all_routers for route in router.routes
              for method in getattr(route, "methods", ()) or ()
              if any(c.__name__ == "CappedRoute" for c in type(route).__mro__)}
    assert {("/v1/uploads", "POST"), ("/v1/turn-logs/egress", "POST"), ("/v1/workspace/clone", "POST"),
            ("/v1/media/response-audio/reservations/{turn_id}/audio", "PUT")} <= capped
    assert ("/v1/bawthub/api/{path:path}", "POST") in capped
