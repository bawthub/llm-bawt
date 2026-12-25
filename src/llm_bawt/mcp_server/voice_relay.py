"""The small tool set for outside voice assistants, at ``/voice/mcp`` (TASK-4247).

A phone or car assistant connects here to pass what the user says to one of
their bots and read the answer back. It is its own MCP server with only the
tools below, reached with its own OAuth resource and scope (``api_auth.mcp_oauth``),
so a client connected here can't list or call anything on the full server.

A question is an ordinary chat message: it takes the same route as one typed in
the app, and both it and the answer land in that bot's chat. Voice clients give
up on a slow tool call, so ``ask_bot`` waits a few seconds and otherwise hands
back a question id for ``get_answer``.
"""
from __future__ import annotations

import asyncio
import functools
import logging
import re
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass

import httpx
from agent_bridge.shared_tls import shared_tls
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from ..api_auth.mcp_oauth import VOICE_PREFIX, current_oauth_caller, is_voice_path
from ..bot_access.policy import BotAccessError, BotPolicyResolver
from ..bot_tags.vocabulary import BehaviorTag
from ..bots import BotManager
from ..service_urls import app_url
from ..statuses import DELIVERY_REPLY_PENDING
from ..utils.bot_identity import MissingBotIdentity, configured_default_bot_id
from ..utils.speech_text import scrub_for_tts
from .task_api import NOT_SENT, NotJsonResponse, WriteUnconfirmed, api_get, api_post

logger = logging.getLogger(__name__)

PATH = VOICE_PREFIX + "/mcp"
# How long one call may hold the assistant's turn before it says "working on it".
ANSWER_WAIT_SECONDS = 10.0
CHECK_SECONDS = 1.0
# The request is read to its end in the background; the turn outlives it anyway.
STREAM_SECONDS = 600.0
MAX_SPOKEN_CHARS = 900
MAX_QUESTION_CHARS = 8000
MAX_TITLE_CHARS = 200
MAX_LISTED = 5
RECENT_QUESTIONS = 20
RECENT_CALLERS = 100

INSTRUCTIONS = (
    "These tools reach the user's own AI bots. You are the voice in between: pass what the "
    "user says to a bot with ask_bot in their own words, without answering, planning or "
    "researching it yourself, then read the answer back briefly. If a bot is still working, "
    "say so and call get_answer when the user asks or after a short while. Never agree to "
    "something on the user's behalf: if a bot asks for a yes, ask the user and pass on their words."
)

_SENTENCE_END = re.compile(r"[.!?][\"')\]]?(?=\s)")


class Refusal(Exception):
    """A plain sentence for the assistant to say instead of a result."""


@dataclass
class Question:
    bot: str
    message_id: str
    request: asyncio.Task | None = None  # None when asked before a restart or elsewhere
    refused: bool = False  # the app said no, or was never reached: safe to ask again

    @property
    def id(self) -> str:
        return f"{self.bot}.{self.message_id}"

    @property
    def in_doubt(self) -> bool:
        """With no saved turn: nobody here can tell whether the message arrived."""
        return self.request is None or self.request.done()


def spoken(text: str) -> str:
    """A bot's reply as something to read aloud: no markup, cut at a sentence."""
    text = re.sub(r"\s+", " ", scrub_for_tts(text or "")).strip()
    if len(text) <= MAX_SPOKEN_CHARS:
        return text
    ends = [m.end() for m in _SENTENCE_END.finditer(text, 0, MAX_SPOKEN_CHARS)]
    cut = text[:ends[-1]] if ends else text[:MAX_SPOKEN_CHARS].rsplit(" ", 1)[0] + "..."
    return cut + " The rest is in the chat."


def _key(name: str) -> str:
    return re.sub(r"[\W_]+", "", name).casefold()


def _user_id() -> str:
    caller = current_oauth_caller()
    if caller is None:  # VoiceRelay refuses these before a tool can run
        raise Refusal("You need to sign in first.")
    return caller.entity_id


class Bots:
    """The bots a voice caller may talk to: never a private or inactive one."""

    def __init__(self, config, resolver):
        self._config, self._resolver = config, resolver

    async def available(self) -> dict[str, str]:
        """slug -> name."""
        try:
            access = await self._resolver.resolve()
        except BotAccessError:
            raise Refusal("I can't reach your bots right now. Try again in a minute.") from None
        listed = await asyncio.to_thread(lambda: BotManager(self._config).list_bots())
        return {bot.slug: bot.name or bot.slug for bot in listed
                if bot.slug in access.readable_bots
                and not access.has_tag(bot.slug, BehaviorTag.INACTIVE)}

    async def choose(self, wanted: str | None) -> tuple[str, str]:
        """The named bot, or the default one, as (slug, name)."""
        bots = await self.available()
        if not bots:
            raise Refusal("None of your bots can be reached from here.")
        if wanted and _key(wanted):
            for slug, name in bots.items():
                if _key(wanted) in (_key(slug), _key(name)):
                    return slug, name
            # A private bot reads exactly like one that doesn't exist.
            raise Refusal(f"There's no bot called {wanted.strip()[:60]} here. "
                          f"You can ask {', '.join(sorted(bots.values()))}.")
        try:
            slug = configured_default_bot_id(self._config)
        except MissingBotIdentity:
            slug = ""
        if slug not in bots:
            raise Refusal(f"Which bot should I ask? You can ask {', '.join(sorted(bots.values()))}.")
        return slug, bots[slug]


class Chat:
    """The app's chat API, and who asked what recently."""

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None):
        self._transport = transport
        self._recent: OrderedDict[tuple[str, str], deque[Question]] = OrderedDict()

    def _client(self, timeout: httpx.Timeout) -> httpx.AsyncClient:
        return httpx.AsyncClient(verify=shared_tls(), base_url=app_url(), timeout=timeout,
                                 transport=self._transport)

    def _mine(self) -> deque[Question]:
        caller = current_oauth_caller()
        key = (caller.entity_id, caller.client_id)
        mine = self._recent.setdefault(key, deque(maxlen=RECENT_QUESTIONS))
        self._recent.move_to_end(key)
        while len(self._recent) > RECENT_CALLERS:
            self._recent.popitem(last=False)
        return mine

    def ask(self, bot: str, message: str) -> Question:
        question = Question(bot, str(uuid.uuid4()))
        question.request = asyncio.create_task(self._send(question, message, _user_id()))
        self._mine().append(question)
        return question

    def find(self, question_id: str | None) -> Question | None:
        """An earlier question, or the latest one asked by this client."""
        mine = self._mine()
        if not question_id or not question_id.strip():
            return mine[-1] if mine else None
        question_id = question_id.strip()
        for question in mine:
            if question.id == question_id:
                return question
        bot, _, message_id = question_id.rpartition(".")
        try:  # asked before a restart, or from another client
            return Question(bot, str(uuid.UUID(message_id))) if bot else None
        except ValueError:
            return None

    async def _send(self, question: Question, message: str, user_id: str) -> None:
        """Post the message and read to the end. The answer comes from ``reply``."""
        body = {"bot_id": question.bot, "user": user_id, "user_message_id": question.message_id,
                "stream": True, "voice_input": True, "tts_mode": True,
                "messages": [{"role": "user", "content": message}]}
        try:
            async with asyncio.timeout(STREAM_SECONDS):
                async with self._client(httpx.Timeout(30.0, read=None)) as client, client.stream(
                    "POST", "/v1/chat/completions", json=body,
                    headers={"X-LLM-Bawt-Admission-Events": "comment"},
                ) as response:
                    if response.status_code >= 400:
                        # A server error can follow a message it already took.
                        question.refused = response.status_code < 500
                        logger.warning("voice question to %s refused: http %s",
                                       question.bot, response.status_code)
                        return
                    async for _ in response.aiter_bytes():
                        pass
        except (httpx.HTTPError, TimeoutError) as error:
            question.refused = isinstance(error, NOT_SENT)
            logger.warning("voice question to %s: stream ended early (%s)",
                           question.bot, type(error).__name__)

    async def reply(self, question: Question, user_id: str) -> dict | None:
        """The saved reply's state, or None while nothing is known of the message."""
        async with self._client(httpx.Timeout(5.0)) as client:
            response = await client.get(f"/v1/chat/replies/{question.message_id}",
                                        params={"bot_id": question.bot, "user_id": user_id})
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()

    async def wait(self, question: Question, user_id: str) -> dict | None:
        """The finished reply, or None if it isn't ready in time."""
        deadline = time.monotonic() + ANSWER_WAIT_SECONDS
        while True:
            unreachable = False
            try:
                state = await self.reply(question, user_id)
            except (httpx.HTTPError, ValueError) as error:
                logger.warning("voice reply lookup failed: %s", type(error).__name__)
                unreachable = True
            else:
                if state is not None and state.get("status") not in DELIVERY_REPLY_PENDING:
                    return state
                if state is None and question.refused:
                    raise Refusal("That question didn't go through. Ask it again.")
            left = deadline - time.monotonic()
            if left <= 0:
                if unreachable:  # It may well have arrived, so don't invite a repeat.
                    raise Refusal("I can't reach your bots right now. Ask me for the answer in a minute.")
                if state is None and question.in_doubt:
                    raise Refusal("I can't tell whether that question got through. "
                                  "Check the chat before asking it again.")
                return None
            await asyncio.sleep(min(CHECK_SECONDS, left))


def _answer(name: str, state: dict) -> str:
    text = spoken(state.get("response_text") or "")
    if state["status"] == "DELIVERED":
        return f"{name} says: {text}" if text else f"{name} finished without saying anything."
    if state.get("stopped"):
        return f"{name} was stopped before finishing." + (f" So far: {text}" if text else "")
    return f"{name} couldn't answer that. The details are in the chat."


def _working(name: str, question: Question) -> str:
    return (f"{name} is working on it. I can check again in a moment. "
            f"(For get_answer, not to read aloud: question_id {question.id})")


def _rows(board: dict, *statuses: str) -> list[dict]:
    return [row for lane in board.get("lanes") or [] for row in lane.get("rows") or []
            if not statuses or (row.get("status") in statuses and not row.get("archivedAt"))]


def _titles(rows: list[dict], total: int | None = None) -> str:
    names = "; ".join(str(row.get("title") or "untitled").rstrip(" .") for row in rows[:MAX_LISTED])
    more = (total or len(rows)) - min(len(rows), MAX_LISTED)
    return names + (f"; and {more} more" if more > 0 else "") + "."


def _count(n: int, one: str, many: str) -> str:
    return f"1 {one}" if n == 1 else f"{n} {many}"


async def _tasks(call) -> dict:
    try:
        result = await call
    except (httpx.HTTPError, NotJsonResponse) as error:
        logger.warning("voice task call failed: %s", type(error).__name__)
        if isinstance(error, WriteUnconfirmed) and "may still" in str(error):
            raise Refusal("The task board didn't answer. It may have been added, so check before repeating it.") from None
        raise Refusal("I couldn't reach the task board. Try again in a minute.") from None
    if not isinstance(result, dict) or result.get("error"):
        raise Refusal("The task board didn't accept that.")
    return result


def _plainly(fn):
    """A refusal is an ordinary sentence to read out, not a tool error."""
    @functools.wraps(fn)
    async def run(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except Refusal as refusal:
            return str(refusal)
    return run


def build_server(bots: Bots, chat: Chat) -> MCPServer:
    """The whole tool set. Anything added here is open to every connected voice app."""
    server = MCPServer("bawthub-voice", instructions=INSTRUCTIONS)

    def tool(description: str, **hints):
        def register(fn):
            server.add_tool(_plainly(fn), description=description, structured_output=False,
                            annotations=ToolAnnotations(**hints))
            return fn
        return register

    @tool("Pass what the user said to one of their bots, in their own words, and get its reply to "
          "read back. Use this for any question or request. Leave bot empty unless the user names "
          "one. A slow bot returns a question id for get_answer; don't ask again.",
          readOnlyHint=False, destructiveHint=False)
    async def ask_bot(message: str, bot: str | None = None) -> str:
        user_id = _user_id()
        message = message.strip()
        if not message:
            raise Refusal("What should I ask?")
        if len(message) > MAX_QUESTION_CHARS:
            raise Refusal("That's too long to pass on. Try a shorter version.")
        slug, name = await bots.choose(bot)
        question = chat.ask(slug, message)
        state = await chat.wait(question, user_id)
        return _answer(name, state) if state else _working(name, question)

    @tool("Get a bot's answer to an earlier question. Without question_id it is the latest question "
          "asked here.", readOnlyHint=True)
    async def get_answer(question_id: str | None = None) -> str:
        user_id = _user_id()
        question = chat.find(question_id)
        name = (await bots.available()).get(question.bot) if question else None
        if question is None or name is None:
            raise Refusal("I can't find that question. Ask it again.")
        state = await chat.wait(question, user_id)
        return _answer(name, state) if state else _working(name, question)

    @tool("What's new: tasks waiting on the user, and tasks finished in the last day.", readOnlyHint=True)
    async def whats_new() -> str:
        _user_id()
        board, done = await asyncio.gather(
            _tasks(api_get("/board", {"view": "status", "updated": "all", "limit": "50", "rows": "active"})),
            _tasks(api_get("/board", {"rows": "finished", "updated": "24h", "limit": "50"})))
        waiting, finished = _rows(board, "BLOCKED", "REVIEW"), _rows(done)
        need = (f"{_count(len(waiting), 'task needs', 'tasks need')} you: {_titles(waiting)}"
                if waiting else "Nothing needs you.")
        total = done.get("total") or len(finished)
        return need + (f" {_count(total, 'task', 'tasks')} finished in the last day: {_titles(finished, total)}"
                       if finished else " Nothing finished in the last day.")

    @tool("Add a task to the user's board. Only when they ask for a task, reminder card or to-do; "
          "everything else goes to ask_bot.", readOnlyHint=False, destructiveHint=False)
    async def add_task(title: str, details: str | None = None) -> str:
        _user_id()
        title, details = " ".join(title.split()), (details or "").strip()
        if not title:
            raise Refusal("What should the task say?")
        if len(title) > MAX_TITLE_CHARS:  # keep every word, in the place that has room
            title, details = title[:MAX_TITLE_CHARS - 3].rsplit(" ", 1)[0] + "...", f"{title}\n\n{details}".strip()
        task = await _tasks(api_post("/tasks", {
            "title": title, "description": details[:MAX_QUESTION_CHARS] or None,
            "status": "QUEUED", "priority": "MEDIUM"}))
        return f"Added: {task.get('title') or title}."

    return server


class VoiceRelay:
    """Serve ``/voice/...`` from the voice tool set and everything else from ``inner``.

    Sits inside the :8001 OAuth layer, which has already matched the token to
    this resource. Only that sign-in is accepted here: a bot's turn, a service
    key and an open gate all have the full server instead.
    """

    def __init__(self, inner, server: MCPServer, *, host: str = "127.0.0.1", **options):
        self.inner, self.server = inner, server
        self.app = server.streamable_http_app(streamable_http_path=PATH, host=host, **options)

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") == "lifespan":
            async with self.server.session_manager.run():
                await self.inner(scope, receive, send)
            return
        if scope.get("type") != "http" or not is_voice_path(scope.get("path") or ""):
            await self.inner(scope, receive, send)
            return
        if current_oauth_caller() is None:
            await send({"type": "http.response.start", "status": 401, "headers": [
                (b"content-type", b"application/json"), (b"cache-control", b"no-store")]})
            await send({"type": "http.response.body", "body": b'{"detail":"sign_in_required"}'})
            return
        await self.app(scope, receive, send)


def with_voice_relay(inner, *, host: str, **options):
    """The :8001 app with the voice tool set beside it."""
    from ..utils.config import Config
    from ..utils.db import get_shared_engine

    config = Config()
    bots = Bots(config, BotPolicyResolver(get_shared_engine(config)))
    return VoiceRelay(inner, build_server(bots, Chat()), host=host, **options)
