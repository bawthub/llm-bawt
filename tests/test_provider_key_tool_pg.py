"""TASK-4695: a bot changes a provider's API key only on an admin's own words or tap.

The tool, its gate, the app route and the key store run together; only the
provider's answer is fake.
"""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from agent_bridge.mcp_call_context import MCP_CALL_CONTEXT_KEY, canonical_invocation_hash, mint_mcp_call_context
from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException, Request
from sqlalchemy import text

from llm_bawt import task_turn_context as turn_codec
from llm_bawt.api_auth.middleware import WEB_SERVER
from llm_bawt.bawthub_auth.secret_store import BawtHubAuthSecretStore
from llm_bawt.content_provenance import ContentProvenanceStore, ContentTurn
from llm_bawt.mcp_server import provider_key_tools, secret_tools, task_association
from llm_bawt.mcp_server.approval_interceptor import ApprovalAwareFastMCP
from llm_bawt.memory.postgresql import ensure_bot_partitions
from llm_bawt.providers import key_accounts, key_changes, key_consent
from llm_bawt.providers.api_key import ApiKeyAdapter
from llm_bawt.providers.registry import get_adapter
from llm_bawt.service import bot_admin_access
from llm_bawt.service.routes import chat, provider_keys
from llm_bawt.utils import config as config_module
from llm_bawt.utils import db
from tests.test_mcp_approval_interceptor import FakeStore
from tests.test_provider_keys_pg import FIRST, SECOND, _add, rig  # noqa: F401

pytestmark = pytest.mark.integration
ADMIN, BOT, BASE = "sample-admin", "fixture-helper", "anthropic-api"
ASK = "You have the key. Just put it in there."


@pytest.fixture
def desk(rig, monkeypatch):  # noqa: F811
    """A bot with a stored key, the real tool behind its gate, and the app it calls."""
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(turn_codec, "_get_fernet", lambda: fernet)
    monkeypatch.setattr(config_module, "config", rig.config)
    monkeypatch.setattr(db, "get_shared_engine", lambda _config: rig.engine)
    monkeypatch.setattr(secret_tools, "get_shared_engine", lambda _config: rig.engine)
    monkeypatch.setattr(bot_admin_access, "_store", lambda: SimpleNamespace(engine=rig.engine))
    # One app process serves the tool's request.
    real = httpx.AsyncClient
    monkeypatch.setattr(provider_key_tools.httpx, "AsyncClient",
                        lambda **_: real(transport=httpx.ASGITransport(app=rig.api.app)))
    monkeypatch.setattr(provider_key_tools, "app_url", lambda: "http://app.test")
    bot_admin_access.BotAdminCall.metadata.create_all(rig.engine, tables=[bot_admin_access.BotAdminCall.__table__])
    BawtHubAuthSecretStore(rig.engine).put("bot/spare-key", FIRST, None)
    with rig.engine.begin() as conn:
        ensure_bot_partitions(conn, BOT)
    order: list[str] = []
    store = FakeStore(None, order)

    async def publish(_payload):
        order.append("publish")

    mcp = ApprovalAwareFastMCP("test", approval_store_provider=lambda: store, approval_publisher=publish)
    mcp.tool(name="provider_key")(provider_key_tools.provider_key)
    mcp._tools_registered = True

    def say(words=ASK, *, author=ADMIN, kind="user", joins=None, noted=True):
        """A message in the bot's chat; ``noted`` when BawtHub vouched for the admin."""
        message = str(uuid4())
        with rig.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO messages (bot_id, id, role, content, timestamp, author_entity_type, author_entity_id,"
                " interrupt_source_message_id) VALUES (:bot, :id, 'user', :said, 1, :kind, :author, :joins)"),
                {"bot": key_consent.sanitize_table_name(BOT), "id": message, "said": words, "kind": kind,
                 "author": author, "joins": joins})
        if noted:
            key_consent.note_message(rig.engine, message_id=message, bot_id=BOT, user_id=ADMIN, said=words)
        return message

    def turn_of(message, turn_id=None):
        return ContentTurn(BOT, ADMIN, turn_id or "turn-" + uuid4().hex, message)

    def call(turn, *, only_key_steps=True, **asked):
        args = {"action": "add", "provider": "anthropic", "key_name": "Account 1", "secret": "spare-key", **asked}
        capability = turn_codec.mint_task_turn_context(
            session_id=str(uuid4()), turn_id=turn.turn_id, trigger_message_id=turn.trigger_message_id,
            bot_id=BOT, user_id=ADMIN)
        stamp = mint_mcp_call_context(
            capability=capability, tool_name="provider_key", tool_input=args, tool_use_id="toolu_" + uuid4().hex,
            agent_request_id="req", session_key=f"{BOT}:{ADMIN}", backend="claude-code",
            only_key_steps=only_key_steps)
        binding = task_association.set_current_task_turn_capability(capability)
        try:
            result = asyncio.run(mcp.call_tool("provider_key", {**args, MCP_CALL_CONTEXT_KEY: stamp}))
        finally:
            task_association.reset_current_task_turn_capability(binding)
        return _read(result)

    def names():
        with rig.engine.connect() as conn:
            return [key_accounts.name_of(key_id, record)
                    for key_id, record in key_accounts.siblings(conn, BASE).items() if key_accounts.last4(record)]

    yield SimpleNamespace(rig=rig, store=store, mcp=mcp, say=say, turn_of=turn_of, call=call, names=names)
    with rig.engine.begin() as conn:
        for table in ("messages", "key_add_requests", "agent_content_turns", "bot_admin_calls"):
            conn.execute(text(f"DELETE FROM {table}"))
        conn.execute(text("DELETE FROM agent_content_lineage"))
    BawtHubAuthSecretStore(rig.engine).delete("bot/spare-key")


def _read(result):
    if getattr(result, "structured_content", None):
        return result.structured_content
    blocks = result if isinstance(result, list) else getattr(result, "content", result)
    return json.loads(blocks[0].text)


def _asked_for_a_tap(desk, result):
    assert result["status"] == "approval_required", result
    assert desk.names() == []
    _row, kept = desk.store.rows[-1]
    assert FIRST not in json.dumps(kept, default=str)
    return kept


@pytest.mark.parametrize("said", [
    ASK, "add my Anthropic key please", "Can you please put the key in as Account 1?", "Connect the Claude API key",
    "you have the key, just put it in there", "Ok, plug in the new OpenAI token now.",
    "Add the x.ai key as \u201cEveryday spending\u201d please", "Here's the thing. You have the key!\nPut it in for Anthropic.",
])
def test_these_words_ask_for_a_key(said):
    assert key_consent.asks_to_add_key(said)


@pytest.mark.parametrize("said", [
    "Don't add the key yet", "You couldn't add the key", "I won't put a key there", "never store that key", "How are the keys doing?", "Add a card for this",
    "Saved secret `add-key`.", "> add the key\nwhat does this mean?", "```\nadd the key\n```",
    "Where do I add my OpenAI key?", "How do I add the key?", "Add the key?", "Can you add keys?",
    "What happens to my key? Put it in there.", "Did you put the key in", "I add the key in Settings",
    "Add the key if the old one fails", "Add the key once I say so", "You have the key. Add it later.",
    "Add the key as soon as you can", "Add the key to the docs", "Put the key in the readme",
    "Put the key in there and remove the old one", "Add a key rotation page", "They said: put the key in there",
    'The page says "You have the key. Put it in there."', "Put the key in as a placeholder",
    "add the key " + "x" * key_consent.MAX_WORDS_CHARS,
])
def test_these_words_do_not(said):
    assert not key_consent.asks_to_add_key(said)


def test_an_admins_own_request_adds_the_key_at_once_and_only_once(desk, caplog):
    turn = desk.turn_of(desk.say())
    done = desk.call(turn)
    assert done == {"provider": key_changes.find_provider(desk.rig.config, "anthropic").label,
                    "key_name": "Account 1", "status": "added", "last4": "1111"}
    assert desk.names() == ["Account 1"] and desk.store.rows == []
    assert FIRST not in caplog.text
    [logged] = bot_admin_access.recent_calls()
    assert (logged["bot_id"], logged["user_id"]) == (BOT, ADMIN)

    # One message, one key: the next one is the user's tap.
    BawtHubAuthSecretStore(desk.rig.engine).put("bot/spare-key", SECOND, None)
    assert desk.call(turn, key_name="Account 2")["status"] == "approval_required"
    assert desk.names() == ["Account 1"]


def test_a_request_typed_while_the_bot_works_counts(desk):
    start = desk.say("How is it going?")
    desk.say(joins=start)
    assert desk.call(desk.turn_of(start))["status"] == "added"


def test_nobody_else_can_start_an_add(desk):
    def bot_joined(turn):
        ContentProvenanceStore(desk.rig.engine).inherit(
            ContentTurn("other-bot", ADMIN, "turn-" + uuid4().hex, str(uuid4())), turn, purpose="fleet")

    def read_outside(turn):
        ContentProvenanceStore(desk.rig.engine).expose(turn)

    spoken = {
        "a bot's delivery": desk.turn_of(desk.say(author="other-bot", kind="bot", noted=False),
                                         "turn-delivery-" + uuid4().hex),
        "a schedule": desk.turn_of(desk.say(author="system", kind="bot", noted=False)),
        "a person nobody vouched for": desk.turn_of(desk.say(noted=False)),
        "a later message by someone else": desk.turn_of(desk.say()),
        "an automatic continuation": desk.turn_of(desk.say(), "turn-approval-cont-" + uuid4().hex),
        "a bot that joined the turn": desk.turn_of(desk.say()),
        "outside content": desk.turn_of(desk.say()),
        "another tool first": desk.turn_of(desk.say()),
        "another provider": desk.turn_of(desk.say("add the OpenAI key")),
        "a message that isn't there": desk.turn_of(str(uuid4())),
    }
    desk.say("add it to the other one", author="other-bot", kind="bot", noted=False,
             joins=spoken["a later message by someone else"].trigger_message_id)
    bot_joined(spoken["a bot that joined the turn"])
    read_outside(spoken["outside content"])
    for who, turn in spoken.items():
        result = desk.call(turn, only_key_steps=who != "another tool first")
        assert result["status"] == "approval_required", who
        kept = _asked_for_a_tap(desk, result)
        assert "Account 1" in kept["prompt"] and "1111" in kept["prompt"], who


def test_a_key_the_provider_refuses_gives_the_request_back(desk):
    store = BawtHubAuthSecretStore(desk.rig.engine)
    store.put("bot/spare-key", "sk-bad-key-000000000", None)
    turn = desk.turn_of(desk.say())
    assert desk.call(turn) == {"status": "failed", "error": "The provider refused this key."}
    assert desk.names() == []
    store.put("bot/spare-key", FIRST, None)
    assert desk.call(turn)["status"] == "added"


def _approve(desk, kept):
    from llm_bawt.mcp_server.approval_interceptor import ApprovedCallerContext

    args = kept["tool_arguments"]
    return _read(asyncio.run(desk.mcp.call_approved_tool(
        "provider_key", args, expected_invocation_hash=canonical_invocation_hash("provider_key", args),
        caller_context=ApprovedCallerContext(
            bot_id=kept["bot_id"], user_id=kept["user_id"], turn_id=kept["turn_id"]))))


@pytest.mark.parametrize("asked, card, after", [
    ({"action": "replace"}, ["Replace", "2222", "1111"], ["Account 1"]),
    ({"action": "rename", "new_name": "Work", "secret": ""}, ["Rename", "Work", "2222"], ["Work"]),
    ({"action": "remove", "secret": ""}, ["Remove", "2222"], []),
])
def test_changing_a_key_always_waits_for_the_tap(desk, asked, card, after):
    assert _add(desk.rig, BASE, "Account 1", SECOND).status_code == 200
    # Even on the admin's own words.
    result = desk.call(desk.turn_of(desk.say("Put the new key in Account 1")), **asked)
    assert result["status"] == "approval_required"
    assert desk.names() == ["Account 1"]
    _row, kept = desk.store.rows[-1]
    assert all(words in kept["prompt"] for words in card), kept["prompt"]
    done = _approve(desk, kept)
    assert "error" not in done, done
    assert desk.names() == after


def test_an_approval_is_only_for_the_key_that_was_shown(desk):
    kept = _asked_for_a_tap(desk, desk.call(desk.turn_of(desk.say(noted=False))))
    BawtHubAuthSecretStore(desk.rig.engine).put("bot/spare-key", SECOND, None)
    refused = _approve(desk, kept)
    assert refused["status"] == "failed" and "nothing was done" in refused["error"]
    assert desk.names() == []


def _single(rig):
    """A provider with one key, without a name."""
    return next(a for a in key_changes._offered(rig.config)
                if key_accounts.api_key_provider(a.id) is None and isinstance(a, ApiKeyAdapter))


@pytest.mark.parametrize("asked", [
    {"action": "replace"}, {"action": "rename", "new_name": "Work", "secret": ""}, {"action": "remove", "secret": ""},
])
@pytest.mark.parametrize("which", ["first", "second", "single"])
def test_a_key_changed_in_settings_after_the_last_check_is_left_alone(desk, monkeypatch, which, asked):
    rig = desk.rig  # noqa: F811
    base = _single(rig).id if which == "single" else BASE
    if which == "single" and asked["action"] == "rename":
        return
    if which == "second":
        assert _add(rig, BASE, "Other", "sk-fixture-other-key-4444").status_code == 200
    target = f"{BASE}-2" if which == "second" else base
    if which == "single":
        assert rig.api.post(f"/v1/providers/{base}/connect/api-key", json={"api_key": SECOND}).status_code == 200
    else:
        assert _add(rig, BASE, "Account 1", SECOND).status_code == 200
    desk.call(desk.turn_of(desk.say()), provider=base, **asked)
    _row, kept = desk.store.rows[-1]

    newest = "sk-fixture-newest-key-3333"

    def settings_saves_first(**_logged):
        saved = rig.api.post(f"/v1/providers/{target}/connect/api-key", json={"api_key": newest})
        assert saved.status_code == 200, saved.text

    monkeypatch.setattr(provider_keys, "record_call", settings_saves_first)
    refused = _approve(desk, kept)
    assert refused["status"] == "failed" and "nothing was done" in refused["error"], refused
    record = get_adapter(rig.config, target).store.load(target)
    assert record.secret == {"api_key": newest}
    if which != "single":
        assert key_accounts.name_of(target, record) == "Account 1"


def test_a_place_filled_in_settings_after_the_last_check_is_left_alone(desk, monkeypatch):
    base = _single(desk.rig).id
    desk.call(desk.turn_of(desk.say(noted=False)), provider=base)
    _row, kept = desk.store.rows[-1]
    monkeypatch.setattr(provider_keys, "record_call", lambda **_: desk.rig.api.post(
        f"/v1/providers/{base}/connect/api-key", json={"api_key": SECOND}))
    refused = _approve(desk, kept)
    assert "nothing was done" in refused["error"], refused
    assert get_adapter(desk.rig.config, base).store.load(base).secret == {"api_key": SECOND}


def test_a_settings_save_waits_for_a_change_that_holds_the_key(desk):
    """The other order: nobody writes between the check and the write."""
    assert _add(desk.rig, BASE, "Account 1", SECOND).status_code == 200
    store = get_adapter(desk.rig.config, BASE).store
    later = threading.Thread(target=store.delete, args=(BASE,))
    with key_accounts.only_if(BASE, lambda record: key_accounts.last4(record) == "2222"):
        with key_accounts.writing(store, BASE) as conn:
            later.start()
            later.join(0.5)
            assert later.is_alive()
            assert store.load_in(conn, BASE) is not None
    later.join(10)
    assert store.load(BASE) is None


@pytest.mark.parametrize("asked, said", [
    ({"provider": "nobody"}, "Unknown provider"),
    ({"secret": FIRST}, "never the key itself"),
    ({"secret": "missing"}, "Nothing is stored"),
    ({"action": "remove", "key_name": "Nope"}, "It has: none"),
])
def test_a_call_that_cannot_work_files_no_card(desk, asked, said):
    result = desk.call(desk.turn_of(desk.say()), **asked)
    assert result["status"] == "refused" and said in result["message"]
    assert FIRST not in result["message"] and desk.store.rows == []


def test_the_app_refuses_a_plan_nobody_was_shown(desk):
    planned = key_changes.plan(desk.rig.config, desk.rig.engine, action="add", provider=BASE,
                               key_name="Account 1", secret="spare-key")
    body = {"action": "add", "provider": BASE, "key_name": "Account 2", "secret": "spare-key", "planned": planned,
            "bot_id": BOT, "user_id": ADMIN, "turn_id": "turn-1"}
    assert desk.rig.api.post("/v1/internal/provider-keys", json=body).status_code == 409
    assert desk.names() == []


def _request(principal, user=ADMIN, admin=True):
    app = FastAPI()
    headers = [(b"x-bawthub-user", user.encode())] + ([(b"x-bawthub-admin", b"1")] if admin else [])
    return Request({"type": "http", "headers": headers, "app": app, "state": {"api_principal": principal}})


@pytest.mark.parametrize("request_, kept", [
    (_request(WEB_SERVER), 1),
    (_request(WEB_SERVER, admin=False), 0),
    (_request(WEB_SERVER, user="someone-else"), 0),
    (_request("a-bot"), 0),
    (_request(None), 0),
])
def test_only_a_message_bawthub_vouches_for_is_kept(desk, monkeypatch, request_, kept):
    async def owner(_config, user):
        return user

    monkeypatch.setattr(chat, "request_user_id", owner)
    service = SimpleNamespace(config=desk.rig.config, _turn_log_store=SimpleNamespace(engine=desk.rig.engine))
    asyncio.run(chat._note_key_request(request_, service, message_id=str(uuid4()), bot_id=BOT, user_id=ADMIN, said=ASK))
    with desk.rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM key_add_requests")).scalar() == kept


@pytest.mark.parametrize("tool", ["provider_key", "admin_change"])
def test_only_an_admin_may_approve(monkeypatch, tool):
    from llm_bawt.service.routes import approval_policies as routes

    row = SimpleNamespace(id="r", tool_name=tool, bot_id=BOT, user_id=ADMIN, status="pending")
    monkeypatch.setattr(routes, "_store", lambda: SimpleNamespace(
        requests=SimpleNamespace(get_request=lambda _id: row)))
    with pytest.raises(HTTPException) as refused:
        asyncio.run(routes.resolve_approval("r", routes.ResolveRequest(decision="approve", user_id=ADMIN),
                                            _request(WEB_SERVER, admin=False)))
    assert refused.value.status_code == 403 and "admin" in refused.value.detail["message"]


def _form(desk, **asked):
    turn = desk.turn_of(desk.say())
    binding = task_association.set_current_task_turn_capability(turn_codec.mint_task_turn_context(
        session_id=str(uuid4()), turn_id=turn.turn_id, trigger_message_id=turn.trigger_message_id,
        bot_id=BOT, user_id=ADMIN))
    try:
        return asyncio.run(secret_tools.secret_request(name="any", purpose="p", **asked))
    finally:
        task_association.reset_current_task_turn_capability(binding)


def test_the_form_knows_which_key_it_is_for(desk):
    form = _form(desk, provider="Anthropic", key_name="Account 1")
    assert (form.status, form.provider_id, form.key_name) == ("requested", BASE, "Account 1")
    assert form.replaces_since is None
    assert form.read_with is None  # it goes to the provider, not to the bot
    _add(desk.rig, BASE, "Account 1", SECOND)
    replacing = _form(desk, provider="anthropic", key_name="account 1")
    shown = next(p for p in desk.rig.api.get("/v1/providers").json()["providers"] if p["id"] == BASE)
    assert (replacing.key_name, replacing.replaces_last4) == ("Account 1", "2222")
    assert replacing.replaces_since == shown["connection"]["connected_at"]  # how the form knows it is still that key
    assert _form(desk, provider="nobody").status == "invalid_provider"


def test_a_form_save_is_logged_under_the_bot_that_asked(desk):
    saved = desk.rig.api.post(f"/v1/providers/{BASE}/keys?bot_id={BOT}", headers={"X-BawtHub-User": ADMIN},
                              json={"name": "Account 1", "api_key": FIRST})
    assert saved.status_code == 200, saved.text
    [logged] = bot_admin_access.recent_calls()
    assert (logged["bot_id"], logged["user_id"]) == (BOT, ADMIN)
