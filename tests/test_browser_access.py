"""TASK-5218: the user's switch for bots' use of their own browser, as the computer reports it."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from llm_bawt.integrations import web_browse as browsing
from llm_bawt.service.routes import browser_access as routes
from llm_bawt.service.routes.computer_access import require_person

PATH = "/v1/admin/browser-access"


@pytest.fixture
def scene(monkeypatch):
    """ann has a browser whose computer keeps the switch; ``scene(steps)`` runs steps against the route."""
    computer = SimpleNamespace(on=True, asked=[], answers=True)
    told = []

    async def publish(user, event):
        told.append((user, event))

    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(
        _redis_subscriber=SimpleNamespace(publish_user_rows_event=publish)))

    async def answer(reader, writer):
        ask = json.loads(await reader.readline())
        computer.asked.append(ask)
        if computer.answers:
            computer.on = ask.get("on", computer.on)
            writer.write(json.dumps({"on": computer.on}).encode() + b"\n")
        writer.close()

    def run(steps, open_to_all=True):
        async def scenario():
            app = FastAPI()
            app.include_router(routes.router)
            if open_to_all:
                app.dependency_overrides[require_person] = lambda: None
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                async with await asyncio.start_unix_server(answer, os.path.join(folder, "ann.sock")):
                    await steps(client)
        asyncio.run(scenario())

    with tempfile.TemporaryDirectory() as folder:
        monkeypatch.setattr(browsing, "SOCKETS", Path(folder))
        yield SimpleNamespace(run=run, computer=computer, told=told)


def test_off_and_on_are_what_the_computer_says(scene):
    async def steps(client):
        assert (await client.get(PATH, params={"actor": "ann"})).json() == {"connected": True, "allowed": True}
        for allowed in (False, True):
            reply = await client.put(PATH, json={"actor": "ann", "allowed": allowed})
            assert reply.json() == {"connected": True, "allowed": allowed} and scene.computer.on is allowed
        scene.computer.on = False  # turned off at the computer itself
        assert (await client.get(PATH, params={"actor": "ann"})).json()["allowed"] is False

    scene.run(steps)
    assert [ask.get("on") for ask in scene.computer.asked] == [None, False, True, None]
    assert {ask["action"] for ask in scene.computer.asked} == {"switch"}
    assert scene.told == [("ann", {"_type": "browser_access_changed", "access": {"connected": True, "allowed": on}})
                          for on in (False, True)]


def test_someone_else_has_no_browser_here(scene):
    async def steps(client):
        for other in ("bob", "../ann"):
            assert (await client.get(PATH, params={"actor": other})).json() == {"connected": False, "allowed": None}
            assert (await client.put(PATH, json={"actor": other, "allowed": False})).status_code == 404

    scene.run(steps)
    assert not scene.computer.asked and not scene.told


def test_a_computer_that_does_not_answer_is_never_guessed(scene):
    scene.computer.answers = False

    async def steps(client):
        assert (await client.get(PATH, params={"actor": "ann"})).json() == {"connected": True, "allowed": None}
        assert (await client.put(PATH, json={"actor": "ann", "allowed": False})).status_code == 503

    scene.run(steps)
    assert not scene.told


def test_no_bot_gets_in(scene):
    async def steps(client):
        for headers in ({}, {"Authorization": "Bearer guess"}):
            assert (await client.get(PATH, params={"actor": "ann"}, headers=headers)).status_code in (401, 503)
            assert (await client.put(PATH, json={"actor": "ann", "allowed": True}, headers=headers)).status_code in (401, 503)

    scene.run(steps, open_to_all=False)
    assert not scene.computer.asked
