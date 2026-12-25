"""Talk webhooks subscribe once; the dispatcher owns eventual answers."""
import json
from types import SimpleNamespace

import pytest

from llm_bawt.integrations.nextcloud import webhook
from llm_bawt.service import dependencies


class FakeRequest:
    headers = {"X-Nextcloud-Talk-Backend": "https://talk.example"}

    def __init__(self, message_id="42"):
        self.message_id = message_id

    async def body(self):
        return json.dumps({
            "target": {"id": "room"}, "type": "Create",
            "actor": {"name": "Operator", "id": "users/operator"},
            "object": {"id": self.message_id, "content": json.dumps({"message": "Help"})},
        }).encode()


@pytest.fixture
def talk(monkeypatch):
    from llm_bawt.utils.config import config as app_config
    monkeypatch.setattr(app_config, "NEXTCLOUD_URL", "https://talk.example")
    monkeypatch.setattr(app_config, "NEXTCLOUD_ALLOWED_ACTORS", None)
    monkeypatch.setattr(webhook, "verify_nextcloud_signature", lambda *args: True)
    monkeypatch.setattr(webhook.talk_signing, "note_health", lambda *a, **k: None)
    monkeypatch.setattr(webhook.talk_signing, "match_pending", lambda *a: None)
    monkeypatch.setattr(webhook, "bot_for_conversation",
                        lambda token: SimpleNamespace(llm_bawt_bot="nova", secret="secret"))
    calls = []

    async def send(**kwargs):
        calls.append(kwargs)
        return True

    async def send_outcome(**kwargs):
        calls.append(kwargs)
        return "sent"

    monkeypatch.setattr(webhook, "send_nextcloud_message", send)
    monkeypatch.setattr(webhook, "send_nextcloud_message_outcome", send_outcome)
    import llm_bawt.bots as bots
    monkeypatch.setattr(bots, "BotManager", lambda config: SimpleNamespace(
        get_bot=lambda bot: SimpleNamespace(agent_backend=None, harness=None)
    ))
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt_kind,source_type,reference", [
    ("chat.completion.queued", "delivery", "delivery-talk"),
    ("chat.completion.in_flight", "turn", "turn-original"),
])
async def test_accepted_talk_registers_exact_reply_before_ack_and_notifies_once(
    monkeypatch, talk, receipt_kind, source_type, reference,
):
    subscriptions = []
    wakes = []

    async def complete(request):
        assert request.user == "operator"
        return {"object": receipt_kind, "delivery_id" if source_type == "delivery" else "turn_id": reference,
                "user_message_id": request.user_message_id}

    def register(subscription):
        subscriptions.append(subscription)
        return "PENDING", len(subscriptions) == 1

    dispatcher = SimpleNamespace(talk_replies=SimpleNamespace(register=register), wake=wakes.append)
    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(
        chat_completion=complete, _inter_bot_dispatcher=dispatcher,
    ))
    first = await webhook.handle_nextcloud_webhook(FakeRequest())
    second = await webhook.handle_nextcloud_webhook(FakeRequest())
    assert first["reference"] == second["reference"] == reference
    assert first["reply_state"] == "PENDING"
    assert first["status"] == ("queued" if source_type == "delivery" else "in_flight")
    assert subscriptions[0] == subscriptions[1]
    assert subscriptions[0].source_type == source_type
    assert subscriptions[0].source_id == reference
    assert subscriptions[0].reply_to == 42
    assert subscriptions[0].user_id == "operator"
    assert len(talk) == 1
    assert talk[0]["reply_to"] == 42
    assert wakes == ["nova", "nova"]


@pytest.mark.asyncio
async def test_webhook_retry_reuses_original_message_identity(monkeypatch, talk):
    ids = []

    async def complete(request):
        ids.append(request.user_message_id)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(chat_completion=complete))
    await webhook.handle_nextcloud_webhook(FakeRequest("42"))
    await webhook.handle_nextcloud_webhook(FakeRequest("42"))
    await webhook.handle_nextcloud_webhook(FakeRequest("43"))
    assert ids[0] == ids[1]
    assert ids[2] != ids[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup_result", ["raises", "missing"])
async def test_inline_choices_bot_lookup_failure_keeps_uncertain_reference(monkeypatch, talk, lookup_result):
    import llm_bawt.bots as bots

    submitted = []

    async def complete(request):
        submitted.append(request.user_message_id)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

    def lookup(_bot):
        if lookup_result == "raises":
            raise RuntimeError("bot catalog unavailable")
        return None

    monkeypatch.setattr(bots, "BotManager", lambda config: SimpleNamespace(get_bot=lookup))
    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(
        config=object(), chat_completion=complete,
    ))
    result = await webhook.handle_nextcloud_webhook(FakeRequest())
    assert result["status"] == "accepted_unverified"
    assert result["reference"] == submitted[0]
    assert len(talk) == 1
    assert f"accepted (reference {submitted[0]})" in talk[0]["message"]
    assert "can't verify" in talk[0]["message"]
    assert talk[0]["message"] != "answer"
    assert "Sorry" not in talk[0]["message"]


@pytest.mark.asyncio
async def test_non_durable_inline_choices_post_answer_exactly_once(monkeypatch, talk):
    import llm_bawt.bots as bots

    monkeypatch.setattr(bots, "BotManager", lambda config: SimpleNamespace(
        get_bot=lambda bot: SimpleNamespace(agent_backend=None, harness=None)
    ))

    async def complete(request):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(
        config=object(), chat_completion=complete,
    ))
    result = await webhook.handle_nextcloud_webhook(FakeRequest())
    assert result["status"] == "received"
    assert [call["message"] for call in talk] == ["answer"]


@pytest.mark.asyncio
async def test_a_message_replaced_by_a_newer_one_posts_no_apology(monkeypatch, talk):
    """TASK-4140: the newer message's reply is the answer."""
    from llm_bawt.utils.provider_errors import ReplyReplaced

    async def complete(_request):
        raise ReplyReplaced()

    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(chat_completion=complete))
    assert (await webhook.handle_nextcloud_webhook(FakeRequest()))["status"] == "received"
    assert talk == []


@pytest.mark.asyncio
async def test_direct_inline_choices_stay_direct_without_computed_probe(monkeypatch, talk):
    async def complete(request):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

    # Direct/non-durable Talk replies still post inline; the computed turn-id
    # probe is no longer an outbound subscription source.
    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(
        config=object(), chat_completion=complete,
    ))
    first = await webhook.handle_nextcloud_webhook(FakeRequest())
    second = await webhook.handle_nextcloud_webhook(FakeRequest())
    assert first["status"] == second["status"] == "received"
    assert [call["message"] for call in talk] == ["answer", "answer"]


@pytest.mark.asyncio
async def test_agent_completion_without_exact_persisted_turn_never_posts_unguarded_answer(monkeypatch, talk):
    import llm_bawt.bots as bots

    monkeypatch.setattr(bots, "BotManager", lambda config: SimpleNamespace(
        get_bot=lambda bot: SimpleNamespace(agent_backend="claude-code", harness=None)
    ))

    async def complete(request):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(
        config=object(), chat_completion=complete,
        _turn_log_store=SimpleNamespace(get_turn=lambda turn_id: None),
    ))
    result = await webhook.handle_nextcloud_webhook(FakeRequest())
    assert result["status"] == "accepted_unverified"
    assert len(talk) == 1
    assert talk[0]["message"] != "answer"


@pytest.mark.asyncio
async def test_completed_answer_without_durable_reference_does_not_send_false_answer(monkeypatch, talk):
    import llm_bawt.bots as bots
    monkeypatch.setattr(bots, "BotManager", lambda config: SimpleNamespace(
        get_bot=lambda bot: SimpleNamespace(agent_backend="claude-code", harness=None)
    ))

    async def complete(request):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(
        config=object(), chat_completion=complete,
    ))
    result = await webhook.handle_nextcloud_webhook(FakeRequest())
    assert result["status"] == "accepted_unverified"
    assert len(talk) == 1
    assert talk[0]["message"] != "answer"


@pytest.mark.asyncio
async def test_failed_registration_after_accepted_ack_is_not_a_false_processing_error(monkeypatch, talk):
    async def complete(request):
        return {"object": "chat.completion.queued", "delivery_id": "delivery-talk",
                "user_message_id": request.user_message_id}

    def unavailable(_subscription):
        raise ConnectionError("reply database unavailable")

    dispatcher = SimpleNamespace(talk_replies=SimpleNamespace(register=unavailable))
    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(
        chat_completion=complete, _inter_bot_dispatcher=dispatcher,
    ))
    result = await webhook.handle_nextcloud_webhook(FakeRequest())
    assert result["status"] == "accepted_unverified"
    assert len(talk) == 1
    assert "accepted" in talk[0]["message"]
    assert "Sorry" not in talk[0]["message"]


@pytest.mark.asyncio
async def test_outbound_uncertainty_never_posts_second_message(monkeypatch, talk):
    async def send(**kwargs):
        talk.append(kwargs)
        raise ConnectionError("outbound result unknown")

    async def complete(request):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

    monkeypatch.setattr(webhook, "send_nextcloud_message_outcome", send)
    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(chat_completion=complete))
    result = await webhook.handle_nextcloud_webhook(FakeRequest())
    assert result["status"] == "outbound_uncertain"
    assert len(talk) == 1
    assert talk[0]["message"] == "answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("exc,expected", [
    (None, "outbound_failed"),
    ("connect", "outbound_failed"),
    ("read", "outbound_uncertain"),
])
async def test_inline_reply_uses_real_sender_outcome(monkeypatch, talk, exc, expected):
    """TASK-2260: the real sender's failure/uncertainty reaches the receipt; no replay."""
    import httpx

    monkeypatch.undo()  # drop the stubbed senders; keep the real one
    from llm_bawt.utils.config import config as app_config
    monkeypatch.setattr(app_config, "NEXTCLOUD_URL", "https://talk.example")
    monkeypatch.setattr(webhook, "verify_nextcloud_signature", lambda *args: True)
    monkeypatch.setattr(webhook, "bot_for_conversation",
                        lambda token: SimpleNamespace(llm_bawt_bot="nova", secret="secret"))
    import llm_bawt.bots as bots
    monkeypatch.setattr(bots, "BotManager", lambda config: SimpleNamespace(
        get_bot=lambda bot: SimpleNamespace(agent_backend=None, harness=None)
    ))
    posts = []

    def handler(request):
        posts.append(request)
        if exc == "connect":
            raise httpx.ConnectError("refused")
        if exc == "read":
            raise httpx.ReadTimeout("lost")
        return httpx.Response(500)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(webhook.httpx, "AsyncClient",
                        lambda *a, **k: real_client(transport=httpx.MockTransport(handler)))

    async def complete(request):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])

    monkeypatch.setattr(dependencies, "get_service", lambda: SimpleNamespace(chat_completion=complete))
    result = await webhook.handle_nextcloud_webhook(FakeRequest())
    assert result["status"] == expected
    assert len(posts) == 1


@pytest.mark.asyncio
async def test_foreign_backend_header_is_refused(monkeypatch, talk):
    from fastapi import HTTPException
    from llm_bawt.utils.config import config as app_config
    monkeypatch.setattr(app_config, "NEXTCLOUD_URL", "https://cloud.example")
    with pytest.raises(HTTPException) as err:
        await webhook.handle_nextcloud_webhook(FakeRequest())
    assert err.value.status_code == 403
    assert talk == []


@pytest.mark.asyncio
async def test_non_allowlisted_actor_is_ignored(monkeypatch, talk):
    from llm_bawt.utils.config import config as app_config
    monkeypatch.setattr(app_config, "NEXTCLOUD_ALLOWED_ACTORS", "allowed-user, other")
    assert await webhook.handle_nextcloud_webhook(FakeRequest()) == {"status": "actor_not_allowed"}
    assert talk == []
