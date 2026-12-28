"""TASK-4648: a host that repeats tool-call ids can't confuse two calls."""
import asyncio
import copy
import json

import httpx
import pytest
from fastapi import FastAPI

from claude_code_bridge.proxy import routes
from claude_code_bridge.proxy.apply_patch import rewrite_history
from claude_code_bridge.proxy.tool_call_ids import with_upstream_ids
from tests.test_proxy_truncated_tools import adapter_source


@pytest.mark.parametrize("mode", ["native", "cc", "responses"])
@pytest.mark.parametrize("stream", [False, True])
def test_the_same_call_twice_keeps_each_result_with_its_own_call(monkeypatch, mode, stream):
    async def run():
        sent = []

        class Adapter:
            def account_hash(self):
                return "fixture"

            async def call(self, body, *_):
                sent.append(copy.deepcopy(body["messages"]))
                async for chunk in adapter_source(mode, "tool_use"):  # always "call-0"
                    yield chunk

        monkeypatch.setattr(routes, "lookup", lambda _provider: Adapter())
        app = FastAPI()
        app.include_router(routes.router)
        messages = [dict(role="user", content="work")]
        ids = []
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
            for output in ("refused", "it ran", "done"):
                reply = await client.post("/v1/messages", json=dict(
                    model="fixture/model", stream=stream, messages=messages))
                if stream:
                    events = [json.loads(line[5:]) for line in reply.text.splitlines() if line.startswith("data:")]
                    call = next(e["content_block"] for e in events
                                if e.get("content_block", {}).get("type") == "tool_use")
                else:
                    call = reply.json()["content"][0]
                ids.append(call["id"])
                messages += [dict(role="assistant", content=[call]),
                             dict(role="user", content=[dict(type="tool_result", tool_use_id=call["id"], content=output)])]
        assert len(set(ids)) == 3

        history = sent[-1]
        calls = [m["content"][0]["id"] for m in history if m["role"] == "assistant"]
        results = [m["content"][0] for m in history[1:] if m["role"] == "user"]
        assert calls[0] == "call-0"  # the host sees the id it issued
        assert len(set(calls)) == 2
        assert [(r["tool_use_id"], r["content"]) for r in results] == list(zip(calls, ("refused", "it ran")))
        assert history[:3] == sent[1]  # earlier messages never change: the prompt cache holds

    asyncio.run(run())


def test_a_conversation_from_before_the_change_is_sent_as_it_was():
    body = dict(messages=[
        dict(role="user", content="work"),
        dict(role="assistant", content=[dict(type="tool_use", id="toolu_1", name="work", input={})]),
        dict(role="user", content=[dict(type="tool_result", tool_use_id="toolu_1", content="ok")]),
    ])
    assert with_upstream_ids(body) is body


def test_an_old_id_is_not_given_to_a_later_call():
    tail = "__u" + "a" * 16
    body = dict(messages=[
        dict(role="assistant", content=[dict(type="tool_use", id="same", name="work", input={})]),
        dict(role="user", content=[dict(type="tool_result", tool_use_id="same", content="old")]),
        dict(role="assistant", content=[dict(type="tool_use", id="same" + tail, name="work", input={})]),
        dict(role="user", content=[dict(type="tool_result", tool_use_id="same" + tail, content="new")]),
    ])
    before = copy.deepcopy(body)
    messages = with_upstream_ids(body)["messages"]
    assert messages[:2] == before["messages"][:2]
    assert messages[2]["content"][0]["id"] == messages[3]["content"][0]["tool_use_id"] == "call_" + "a" * 16
    assert body == before


def _patch(call, files, nonce):
    """One patch as the transcript holds it: a block per file, each with its own tail."""
    ids = [f"{call}__ap{i}of{files}__u{nonce}{i:015x}" for i in range(files)]
    return [
        dict(role="assistant", content=[
            dict(type="tool_use", id=tool_id, name="Write", input=dict(file_path=f"/w/{nonce}{i}", content="x\n"))
            for i, tool_id in enumerate(ids)]),
        dict(role="user", content=[
            dict(type="tool_result", tool_use_id=tool_id, content=f"wrote {nonce}{i}")
            for i, tool_id in enumerate(ids)]),
    ]


@pytest.mark.parametrize("files", [(2, 2), (2, 3), (1, 1), (3, 1)])
def test_a_repeated_patch_id_stays_one_call_per_patch(files):
    history = [*_patch("same", files[0], "a"), *_patch("same", files[1], "b")]
    messages, patches = rewrite_history(with_upstream_ids(dict(messages=history))["messages"])
    assert [len(m["content"]) for m in messages] == [1, 1, 1, 1]
    first, first_result, second, second_result = [m["content"][0] for m in messages]
    assert first["id"] == first_result["tool_use_id"] == "same"
    assert second["id"] == second_result["tool_use_id"] == "call_b" + "0" * 15
    assert patches == {first["id"], second["id"]}
    for block, mine, other, count in ((first, "a", "b", files[0]), (second, "b", "a", files[1])):
        text = json.dumps(block["input"])
        assert all(f"/w/{mine}{i}" in text for i in range(count))
        assert f"/w/{other}" not in text


def test_a_patch_id_already_used_by_another_tool_or_a_failed_patch_is_not_reused():
    def call(tool_id):
        return dict(role="assistant", content=[dict(type="tool_use", id=tool_id, name="Bash", input={})])

    history = [call("same__u" + "a" * 16), call("same__aperr__u" + "b" * 16), *_patch("same", 2, "c")]
    messages = with_upstream_ids(dict(messages=history))["messages"]
    sent = [block["id"] for message in messages[:3] for block in message["content"]]
    group = "call_c" + "0" * 15
    assert sent == ["same", "call_" + "b" * 16 + "__aperr", f"{group}__ap0of2", f"{group}__ap1of2"]
