"""TASK-3620: images on a bot-to-bot message reach the recipient as attachments."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from llm_bawt import inter_bot_images as images
from llm_bawt import inter_bot_send as send
from llm_bawt import media
from llm_bawt.service.routes import inter_bot_deliveries as route
from llm_bawt.service.schemas import ChatCompletionRequest

ASSETS = {"ma_img1": "image", "ma_img2": "image", "ma_doc": "file"}


def _catalog(vendor, serving_config=None):
    endpoint = SimpleNamespace(model=SimpleNamespace(vendor=vendor),
                               serving_config=serving_config or {})
    return lambda: SimpleNamespace(resolve_endpoint=lambda *_a, **_k: endpoint)


@pytest.fixture
def env(monkeypatch):
    record = SimpleNamespace(id="fixture-delivery")
    store = Mock(engine=True)
    store.enqueue.return_value = (record, False)
    store.get.return_value = record
    store.payload.return_value = {}
    dispatcher = SimpleNamespace(store=store, _emit=AsyncMock(), wake=Mock())
    config = SimpleNamespace(DEFAULT_USER="fixture-user", ensure_model_catalog=_catalog("anthropic"))
    service = SimpleNamespace(config=config, _inter_bot_dispatcher=dispatcher)
    bot = SimpleNamespace(agent_backend=None, harness=None, endpoint_id=7)
    bots = {"fixture-target": bot, "fixture-sender": bot}
    monkeypatch.setattr(route, "get_service", lambda: service)
    monkeypatch.setattr(send, "BotManager", lambda config: SimpleNamespace(get_bot=bots.get))
    monkeypatch.setattr(send, "submission_result", lambda *a, **kw: (202, {"success": True}))
    media_store = SimpleNamespace(
        stat=lambda a: SimpleNamespace(kind=ASSETS[a]) if a in ASSETS else None)
    monkeypatch.setattr(media, "get_media_store", lambda: media_store)
    return SimpleNamespace(store=store, config=config)


def _send(**kwargs):
    body = route.DeliveryCreate(sender_bot_id="fixture-sender", target_bot_id="fixture-target",
                                message="look at this", prefer_steer=False,
                                session_policy="continue", **kwargs)
    return asyncio.run(route.create_delivery(body, SimpleNamespace(headers={})))


def test_images_ride_on_the_user_message_as_attachment_ids(env):
    result = _send(image_asset_ids=[" ma_img1", "ma_img2", "ma_img1"])
    message = env.store.enqueue.call_args.kwargs["payload"]["messages"][0]
    assert message["attachment_ids"] == ["ma_img1", "ma_img2"]
    # The recipient's turn parses it into the same field chat uploads use.
    request = ChatCompletionRequest.model_validate(
        {"messages": [message], "bot_id": "fixture-target"})
    assert request.messages[0].attachment_ids == ["ma_img1", "ma_img2"]
    assert "image_warning" not in result


def test_receipt_warns_when_the_recipient_may_not_read_images(env):
    env.config.ensure_model_catalog = _catalog("local")
    result = _send(image_asset_ids=["ma_img1"])
    assert "fixture-target" in result["image_warning"]


def test_no_images_leaves_the_message_unchanged(env):
    _send()
    assert "attachment_ids" not in env.store.enqueue.call_args.kwargs["payload"]["messages"][0]


@pytest.mark.parametrize("ids", [["ma_missing"], ["ma_doc"], [f"ma_{i}" for i in range(9)]])
def test_bad_image_ids_are_refused_before_anything_is_stored(env, ids):
    with pytest.raises(HTTPException) as exc:
        _send(image_asset_ids=ids)
    assert exc.value.status_code == 422
    env.store.enqueue.assert_not_called()


@pytest.mark.parametrize(("vendor", "serving", "expected"), [
    ("anthropic", {}, True),
    ("local", {}, None),
    ("local", {"image_input": True}, True),
    ("openai", {"image_input": False}, False),
])
def test_accepts_images_uses_override_then_vendor(vendor, serving, expected):
    config = SimpleNamespace(ensure_model_catalog=_catalog(vendor, serving))
    bot = SimpleNamespace(endpoint_id=1, harness=None)
    assert images.accepts_images(config, bot) is expected


def test_warning_only_when_not_known_to_read_images():
    assert images.image_warning("t", True) is None
    assert "can't read images" in images.image_warning("t", False)
    assert "Can't confirm" in images.image_warning("t", None)
    assert images.accepts_images(SimpleNamespace(), SimpleNamespace(endpoint_id=None)) is None
