"""The first run: what setup chose, and how the coordinator spends its first week (TASK-4073).

The transaction that creates an install's first bot also locks the computer.
Setup then records its choice once and starts the first job. For a week the
coordinator's prompt carries ``setup.first_week``, with what the installer's
own checks found, so it never has to look at the computer to talk about it.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from agent_bridge.context_limits import short_on_room

from ..delivery.reply_ending import METADATA_KEY as REPLY_ENDING, WHOLE_KEY as WHOLE_REPLY
from ..integrations.home_audio import voice_on
from ..models.message import Message
from ..prompts.text import prompt_text
from ..topic_reports import store as reports
from ..user_time_zone import save_user_time_zone
from .dependencies import get_profile_manager, get_runtime_settings_store

SETTING_KEY = "setup.first_run"
FACTS_KEY = "tenant.install_facts"
WEEK_PROMPT_KEY = "setup.first_week"
HELLO_PROMPT_KEY = "setup.first_hello"
HELLO_SMALL_KEY = "setup.first_hello_small"
TOUR_KEY = "setup.tour"
TOUR_SMALL_KEY = "setup.tour_small"
COMPANION_HELLO_KEY = "setup.companion_hello"
PHONE_PROMPT_KEY = "setup.phone_note"
PHONE_FOLLOWUP_KEY = "setup.phone_followup"
_PHONE = re.compile(r"\b(?:(?:smart|cell)?phones?|iphones?|android|mobile)\b", re.IGNORECASE)
#: A reply that sent them to the page. A small model often names it and drops the link.
_PHONE_PAGE = re.compile(r"/settings/phone-app|\bphone app page\b", re.IGNORECASE)
#: The Phone app page's own first step, passed on by someone who hasn't run it yet: its exact command, and nothing
#: about how it went.
_PAGE_COMMAND = r"[`'\"]?(?-i:bash ~/bawthub/deploy/install\.sh configure --managed-https)[`'\"]?"
_ON_COMPUTER = r"\s+on\s+(?:the\s+bawthub\s+computer|(?:the|my)\s+computer\s+(?:that\s+runs|running)\s+bawthub)"
_PAGE_STEP = (
    r"(?:the\s+)?phone\s+app\s+page\s+(?:says|said|tells\s+me|told\s+me|wants\s+me|asks\s+me)\s+(?:that\s+)?"
    r"(?:(?:my|the|this)\s+phone\s+(?:can['’]?t|cannot|can\s+not)\s+open\s+(?:this\s+)?bawthub(?:\s+yet)?[\s,.;]+(?:and\s+)?)?"
    r"(?:i\s+(?:have|need)\s+)?(?:to\s+)?(?:first\s+)?run\s+"
    rf"(?:this(?:\s+command)?(?:{_ON_COMPUTER})?(?:\s+first)?(?:\s*:)?\s*{_PAGE_COMMAND}"
    rf"|{_PAGE_COMMAND}(?:{_ON_COMPUTER})?(?:\s+first)?)[\s.!]*")
#: A whole message that only asks to have BawtHub, or the bot's reports, on a phone, with or without that step.
#: Anything else added to it, such as what went wrong, needs the bot, so this must match all of it.
_BAWTHUB_ON_PHONE = re.compile(
    r"\s*(?:(?:hi|hey|hello|ok|okay)\b[\s,.!]*)?(?:please\s+)?"
    r"(?:(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?(?:help\s+(?:me|us)|show\s+(?:me|us)\s+how)\s+(?:to\s+)?"
    r"|(?:how\s+(?:do|can|would|should)|can|could)\s+(?:i|we)\s+|how\s+to\s+"
    r"|(?:can|could|would|will)\s+you\s+(?:please\s+)?"
    r"|(?:i|we)(?:\s+want|\s+need|(?:\s+would|['’]d)\s+like)\s+(?:to\s+)?)?"
    r"(?:(?:get|open|use|run|install|set\s*up|set|put|send|see|read|sign\s+in\s+to|log\s+in\s+to)\s+)?"
    r"(?:(?:the\s+)?bawthub(?:\s+app)?|your\s+reports?)\s+(?:(?:up|working|running)\s+)?"
    r"(?:on|onto|to|from|with)\s+(?:my|our|the|a|an)\s+(?:\w+\s+)?(?:(?:smart|cell)?phone|iphone|android)"
    r"(?:\s+too|\s+as\s+well)?(?:[\s,]+(?:please|thanks|thank\s+you))?[\s.!?]*"
    rf"(?P<step>{_PAGE_STEP}(?P<denied>\s*(?:it|the command) (?:failed with|says|said|returned) "
    r"[`'\"]?permission denied[`'\"]?[.!\s]*)?)?", re.IGNORECASE)
PHONE_REPLY = (
    "The steps for your phone and the address to use are on [the Phone app page](/settings/phone-app)."
    " If you get stuck on one, tell me which step and what you see.")
#: For someone who already has that page open and passed on its first step.
PHONE_STEP_REPLY = (
    "Yes, that command comes first. [The Phone app page](/settings/phone-app) says where to run it and what it makes"
    " public. When it finishes, press \"Check for my address\" on that page, then open the address it shows in your"
    " phone's browser. If it stops with an error, tell me what it says.")
PHONE_PERMISSION_REPLY = (
    "‘Permission denied’ means the command was blocked from accessing something. Run the command shown on"
    " [the Phone app page](/settings/phone-app) on the computer running BawtHub, from the account that installed it."
    " If that’s what you did, share the full error line (leave out passwords or keys) so we can see what was denied."
    " Don’t add `sudo` or change permissions just to get past the error.")
#: What people add after asking for the tour: where, when, how fast, and manners. Phrases, not any words, so
#: "the tour dates" and "the tour of Rome" stay ordinary messages.
_TOUR_EXTRAS = (
    r"(?:of )?(?:bawthub|(?:the|this) (?:app|place)|everything)|here|again|now|today|first|then|and|but|so|just|please|thanks|thank you"
    r"|for me|from the (?:start|beginning|top)|(?:from )?where we left off|in order"
    r"|(?:(?:just|only) )?(?:one|a) (?:single )?(?:stop|step|thing|part|bit|piece|page) at a time"
    r"|(?:stop by stop|step by step|bit by bit|one by one)|(?:nice and )?(?:slowly|quickly)"
    r"|(?:take|go|do) (?:it|them) (?:slow|easy)|(?:keep|make) it (?:short|quick|brief|simple)"
    r"|(?:when(?:ever)?|if) you(?:['’]re| are) ready|if you (?:can|could|don['’]t mind)|i(?:['’]m| am) (?:ready|new(?: here)?)")
#: The whole message asks for the tour, give or take a few words before it ("okay, can you ...") and those after it.
_TOUR = re.compile(
    r"/tour|(?!(?:please )?(?:don['’]?t|do not|never|stop)\b)(?:[\w'’]+[,.!]?\s+){0,4}"
    r"(?:show me around|(?:give me|start|take|do|continue|resume|(?:carry|go) on with) (?:a|the) tour)"
    rf"(?:[\s,.;:!()–—-]+(?:{_TOUR_EXTRAS}))*[\s.!?…)]*", re.IGNORECASE)
#: What each local model's server said, so its week of chats doesn't ask on every message.
_SMALL: dict[tuple[str, str], bool] = {}
WEEK = timedelta(days=7)
log = logging.getLogger(__name__)


class FirstJob(BaseModel):
    """The last setup step. ``topic`` is null for "Nothing yet"."""
    model_config = ConfigDict(extra="forbid")
    topic: str | None = Field(default=None, max_length=200)
    local_time: str = Field(default="07:00", max_length=5)
    #: The browser's own; a report needs one, and it is kept as the user's zone.
    timezone: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def valid(self) -> FirstJob:
        if self.topic is not None:
            self.topic = reports.check_choice(self.topic, self.local_time, self.timezone or "")
        return self


Line = Field(default=None, max_length=120, pattern=r"^[^\x00-\x1f\x7f<>`{}]+$")


class InstallFacts(BaseModel):
    """What the installer's requirement check already read. Nothing here is looked up later."""
    model_config = ConfigDict(extra="forbid")
    system: str | None = Line
    processor: str | None = Line
    memory_gb: int | None = Field(default=None, ge=0, le=1_000_000)
    disk_free_gb: int | None = Field(default=None, ge=0, le=100_000_000)
    graphics: str | None = Line
    graphics_memory_gb: int | None = Field(default=None, ge=0, le=100_000)
    #: Whether BawtHub's containers can use that card.
    graphics_usable: bool = False
    #: The account bots would use when allowed on the computer.
    account: str | None = Field(default=None, max_length=64, pattern=r"^[\w.@-]+$")


def record(conn, bot_id: str, *, user_id: str, job: FirstJob, now: datetime, companion: bool = False) -> bool:
    """Keep setup's choice once. False when this install already made it."""
    saved = conn.execute(text("""
        INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)
        VALUES ('global', '*', :key, :value, CURRENT_TIMESTAMP)
        ON CONFLICT (scope_type, scope_id, key) DO NOTHING
    """), {"key": SETTING_KEY, "value": json.dumps({
        "bot_id": bot_id, "user_id": user_id, "topic": job.topic, "at": now.isoformat(),
        **({"companion": True} if companion else {})})})
    if not saved.rowcount:
        return False
    if job.topic is not None:
        reports.start(conn, bot_id=bot_id, user_id=user_id, topic=job.topic, local_time=job.local_time,
                      timezone=job.timezone, now=now)
    return True


def start(service, bot_id: str, *, user_id: str, job: FirstJob, companion: bool = False) -> None:
    """Begin the first job for the bot setup opens. Safe to repeat: only the first call acts.

    A ``companion`` only says hello: the first week's guidance and tour are a coordinator's.
    """
    from ..utils.db import get_shared_engine
    from .jobs.topic_reports import run_soon

    with get_shared_engine(service.config).begin() as conn:
        if not record(conn, bot_id, user_id=user_id, job=job, now=datetime.now(UTC), companion=companion):
            return
    save_user_time_zone(service.config, user_id, job.timezone)
    if job.topic is not None:
        run_soon(service, bot_id, user_id)
    else:
        say_hello(service, bot_id, user_id, companion=companion)


_COST = "Looking uses a little of your plan or credit, and I won't install anything without asking."
OFFERS = {
    "graphics": f"Want me to look for a free AI model that runs on your graphics card? {_COST}",
    "faster": "Want me to look for a faster free model for this computer? I won't install anything without asking.",
}
#: Ends the hello of a bot whose model can't be relied on to do a job, or to repeat this. BawtHub adds it.
TOO_SMALL = (
    "An online model may reply faster than my small local model, but your messages go to the provider and you may have"
    " to pay. To switch, open [Settings › Models](/settings/models) and press “Add model” next to “Chat models”. Choose a"
    " provider, press “Connect or fix a connection” to connect it, then add one of its models. Last, select my name under"
    " “Who runs what” and choose the new model.")
#: The rest of that hello when no report comes with it. Asked for one, such a model made up a task, left out the
#: hello, or called itself by the person's name, whatever the wording (TASK-5158).
SMALL_HELLO = (
    "Hi{user}, I'm {bot}.\n\n"
    "I can do more than chat: plan a trip, compare something you want to buy, or take on a job you keep putting off."
    " Tell me about anything like that and I'll write it down.\n\n" + TOO_SMALL)


def _own_model(config, bot_id: str) -> tuple[bool, bool, bool]:
    """Whether the bot's model runs on this computer, is a very small one, and has little room for a chat."""
    from ..utils.db import get_shared_engine

    with get_shared_engine(config).connect() as conn:
        local = local_model(conn, bot_id)
    if local is None:
        return False, False, False
    access_key, model, window = local
    return True, runs_small(config, access_key, model), short_on_room(window)


def tour(config, bot_id: str, user_id: str) -> str:
    """How this bot shows someone around. A very small model can't do a job on the way, and a local one
    with a small window has no room for it, so those only tell.

    The first week's tour closes by offering to look for a free AI model, on a computer with a graphics
    card known to run a useful one. Nothing starts until the person says yes.
    """
    from .ollama.bot_fit import card_runs_a_model

    settings = get_runtime_settings_store(config)
    voice = {"voice": "Voice is on here." if voice_on(config) else "Voice is off here."}
    local, small, short = _own_model(config, bot_id)
    if small or short:
        return prompt_text(TOUR_SMALL_KEY, bot_id, voice, config=config)
    offered = in_first_week(settings, bot_id, user_id) and card_runs_a_model(install_facts(config))
    return prompt_text(TOUR_KEY, bot_id, {**voice, "offer": (
        "When they're finished with the tour, send this by itself, with no other question, word for word: "
        + OFFERS["faster" if local else "graphics"]) if offered else ""}, config=config).rstrip()


def tour_note(config, bot_id: str, user_id: str, messages: list) -> str | None:
    """The tour, for a bot outside its first week, right after a message that asks for it.

    ``messages`` are the ones the bot can't look back on with this note in them: only the newest for a bot
    that keeps its own transcript, the whole chat for one whose chat is sent again each turn. A day later
    the tour is over; "carry on with the tour" asks for it again.
    """
    since = datetime.now(UTC).timestamp() - timedelta(days=1).total_seconds()
    if not any(message.role == "user" and message.timestamp >= since and _TOUR.fullmatch(str(message.content or "").strip())
               for message in messages):
        return None
    try:
        return tour(config, bot_id, user_id)
    except (SQLAlchemyError, LookupError, ValueError, TypeError, RuntimeError) as exc:
        log.warning("Could not read the tour (%s)", type(exc).__name__)
        return None


def in_first_week(settings, bot_id: str, user_id: str) -> bool:
    """Whether setup introduced this bot and person to each other in the last week."""
    chosen = settings.get_value("global", "*", SETTING_KEY)
    return (isinstance(chosen, dict) and not chosen.get("companion") and (chosen.get("bot_id"), chosen.get("user_id")) == (bot_id, user_id)
            and datetime.now(UTC) - datetime.fromisoformat(chosen["at"]) <= WEEK)


def local_model(conn, bot_id: str) -> tuple[str, str, int | None] | None:
    """The connection, name and context window of the bot's own model, when it runs on this computer."""
    row = conn.execute(text(
        "SELECT a.key, COALESCE(e.upstream_model_id, m.key),"
        " COALESCE(e.context_window_override, m.default_context_window) FROM bot_profiles b"
        " JOIN model_endpoints e ON e.id = b.endpoint_id JOIN models m ON m.id = e.model_id"
        " JOIN access_paths a ON a.id = e.access_path_id WHERE b.slug = :bot AND a.vendor = 'local'"),
        {"bot": bot_id}).first()
    return tuple(row) if row else None


def runs_small(config, access_key: str, model: str) -> bool:
    """Whether setup would call this local model very small. A size its server can't say is not a small one."""
    from .model_discovery import discover_models
    from .ollama.bot_fit import is_small

    if (access_key, model) in _SMALL:
        return _SMALL[access_key, model]
    listing = "llama-server" if access_key == "llama-server" else "ollama"
    try:
        rows = discover_models(listing, config, access_key)
    except Exception as error:  # noqa: BLE001 - the message matters more
        log.warning("Could not read the model's size: %s", type(error).__name__)
        return False
    small = any(is_small(row) for row in rows if row["id"] == model)
    _SMALL[access_key, model] = small
    return small


def hello(config, bot_id: str, user_id: str, *, report: bool) -> tuple[str, dict[str, str]]:
    """What to ask of the coordinator for its first message, and the metadata to ask it with.

    ``report`` when the message comes with one. Without one, BawtHub writes a very small model's hello itself.
    """
    from ..bots import BotManager

    then = {"then": "Then give the report. " if report else ""}
    if not _own_model(config, bot_id)[1]:
        return prompt_text(HELLO_PROMPT_KEY, bot_id, then, config=config), {}
    if report:
        return prompt_text(HELLO_SMALL_KEY, bot_id, then, config=config), {REPLY_ENDING: TOO_SMALL}
    user = get_profile_manager(config).get_user_display_name(user_id)
    return "BawtHub writes this hello itself, because the model is very small.", {WHOLE_REPLY: SMALL_HELLO.format(
        user=f" {user}" if user else "", bot=BotManager(config).get_bot(bot_id).name)}


def owes_hello(config, bot_id: str, user_id: str) -> bool:
    """Whether the first report, which comes with the hello, hasn't been written yet."""
    from ..utils.db import get_shared_engine

    if not in_first_week(get_runtime_settings_store(config), bot_id, user_id):
        return False
    with get_shared_engine(config).connect() as conn:
        return conn.execute(text(
            "SELECT 1 FROM topic_reports r JOIN topic_watches w ON w.id = r.watch_id"
            " WHERE w.bot_id = :bot AND w.user_id = :user AND r.message_id IS NOT NULL LIMIT 1"),
            {"bot": bot_id, "user": user_id}).first() is None


def say_hello(service, bot_id: str, user_id: str, *, companion: bool = False) -> None:
    """Ask a companion, or the coordinator when no report was picked, to say hello."""
    from ..bot_types import NATIVE_TURN, durable_agent_backend
    from ..bots import BotManager
    from ..delivery.notice import announcer, send_system_notice

    bot = BotManager(service.config).get_bot(bot_id)
    if bot is None:
        return
    more = {}
    if companion:
        # A chat bot's notices carry no profile, so the name goes with the request.
        name = get_profile_manager(service.config).get_user_name_summary(user_id)
        ask = "\n\n".join(filter(None, (prompt_text(COMPANION_HELLO_KEY, bot_id, config=service.config), name)))
    else:
        ask, more = hello(service.config, bot_id, user_id, report=False)
    send_system_notice(
        service.dispatcher.store, bot_id, f"[First hello]\n{ask}",
        key=f"first-hello:{user_id}", kind="FIRST_HELLO", user=user_id,
        metadata={"first_hello": True, **more, **({} if durable_agent_backend(bot) else {NATIVE_TURN: True})},
        announce=announcer(service.dispatcher))


def view(config) -> dict[str, Any]:
    """What the start page needs besides the report, which has its own route.

    ``started`` is None after setup with a companion: that page's examples are a coordinator's.
    """
    chosen = get_runtime_settings_store(config).get_value("global", "*", SETTING_KEY)
    started = ({key: chosen.get(key) for key in ("bot_id", "user_id", "topic", "at")}
               if isinstance(chosen, dict) and not chosen.get("companion") else None)
    return {"started": started, "facts": install_facts(config)}


def install_facts(config) -> dict[str, Any]:
    try:
        value = get_runtime_settings_store(config).get_value("global", "*", FACTS_KEY)
    except (SQLAlchemyError, RuntimeError):
        return {}
    return value if isinstance(value, dict) else {}


def _facts_lines(facts: dict[str, Any]) -> str:
    from .ollama.bot_fit import USEFUL_BYTES, card_runs_a_model, processor_room
    from .setup_models import GB

    names = {"system": "System", "processor": "Processor", "memory_gb": "Memory (GB)",
             "disk_free_gb": "Free disk (GB)", "graphics": "Graphics card",
             "graphics_memory_gb": "Graphics memory (GB)"}
    lines = [f"- {label}: {facts[key]}" for key, label in names.items() if facts.get(key) is not None]
    if facts and not facts.get("graphics_usable"):
        lines.append("- No graphics card BawtHub can use")
    if facts and not card_runs_a_model(facts):
        room = processor_room(facts["memory_gb"]) if facts.get("memory_gb") else None
        if room is not None and room < USEFUL_BYTES:
            lines.append("- Room for a free AI model: none. One big enough to be useful needs more memory than this computer has")
        else:
            if room is not None:
                lines.append(f"- Room for a free AI model (GB, loaded with 32K of context): {room / GB:.1f} at most")
            # The installer doesn't read a Mac's graphics, which Ollama can use.
            if not str(facts.get("system")).startswith("macOS"):
                lines.append("- Speed of a free AI model: slow. A bot like you would likely need several minutes"
                             " to start each answer")
    return "\n".join(lines) or "- Nothing was recorded"


def week_prompt(config, *, bot_id: str, user_id: str) -> str | None:
    """The first week's guidance, for the bot and person setup introduced to each other."""
    try:
        settings = get_runtime_settings_store(config)
        if settings.engine is None or not in_first_week(settings, bot_id, user_id):
            return None
        return prompt_text(WEEK_PROMPT_KEY, bot_id, {
            "facts": _facts_lines(install_facts(config)), "tour": tour(config, bot_id, user_id)}, config=config)
    except (SQLAlchemyError, KeyError, ValueError, TypeError) as exc:
        # Guidance is optional; a missing or unreadable store must not block chat.
        log.warning("Could not read the first week's guidance (%s)", type(exc).__name__)
        return None


def message_note(config, bot_id: str, user_id: str, message: str, *, session_id: str | None = None,
                 first_week: bool | None = None, earlier=()) -> str | None:
    """What a bot is told right after a person's message, whether it starts a turn or joins one already running.

    ``first_week`` is looked up when the caller doesn't know it; that week's prompt holds the tour already.
    ``earlier`` is the chat so far, for a bot whose chat is sent again each turn.
    """
    if first_week is None:
        first_week = _first_week_now(config, bot_id, user_id)
    if first_week is None:
        return None
    if first_week:
        return phone_note(config, bot_id, user_id, message, session_id=session_id)
    return tour_note(config, bot_id, user_id, [*earlier, Message(role="user", content=message)])


def _first_week_now(config, bot_id: str, user_id: str) -> bool | None:
    """``in_first_week``, or None when it can't be read."""
    try:
        settings = get_runtime_settings_store(config)
        return settings.engine is not None and in_first_week(settings, bot_id, user_id)
    except (SQLAlchemyError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        log.warning("Could not read the first week (%s)", type(exc).__name__)
        return None


def ready_reply(config, bot_id: str, user_id: str, message: str, *, session_id: str | None = None) -> str | None:
    """The whole reply BawtHub sends itself, in place of a first-week bot on a local model.

    Only for a message that asks for BawtHub on a phone, optionally quoting the page's own first step and
    reporting a recognized error. Other problems stay the bot's to answer, with ``phone_note``.
    """
    asks = _BAWTHUB_ON_PHONE.fullmatch(message)
    if not asks or not _first_week_now(config, bot_id, user_id):
        return None
    if _phone_case(config, bot_id, user_id, message, session_id) != PHONE_PROMPT_KEY:
        return None
    if asks["denied"]:
        return PHONE_PERMISSION_REPLY
    return PHONE_STEP_REPLY if asks["step"] else PHONE_REPLY


def phone_note(config, bot_id: str, user_id: str, message: str, *, session_id: str | None = None) -> str | None:
    """What a first-week bot on a local model is told right after a message about getting BawtHub on a phone.

    That is one that mentions a phone, or any reply to the bot sending them to the Phone app page: "What do I
    do next?" needs no phone in it. A small model skips the same guidance in the long week prompt and makes the
    steps up (TASK-4727).
    """
    try:
        key = _phone_case(config, bot_id, user_id, message, session_id)
        return prompt_text(key, bot_id, {"reply": PHONE_REPLY}, config=config) if key else None
    except (SQLAlchemyError, LookupError) as exc:
        log.warning("Could not read the phone note (%s)", type(exc).__name__)
        return None


def _phone_case(config, bot_id: str, user_id: str, message: str, session_id: str | None) -> str | None:
    """Which phone note fits this message to a bot on a local model, if any."""
    from ..utils.db import get_shared_engine

    try:
        with get_shared_engine(config).connect() as conn:
            if local_model(conn, bot_id) is None:
                return None
            if _PHONE_PAGE.search(_last_reply(conn, bot_id, user_id, session_id)):
                return PHONE_FOLLOWUP_KEY
            return PHONE_PROMPT_KEY if _PHONE.search(message or "") else None
    except SQLAlchemyError as exc:
        log.warning("Could not read the phone case (%s)", type(exc).__name__)
        return None


def _last_reply(conn, bot_id: str, user_id: str, session_id: str | None) -> str:
    """The bot's newest message to this person, in this chat when it is known."""
    from ..memory.read_scope import history_owner_clause
    from ..utils.bot_partition import sanitize_table_name

    params = {"bot": sanitize_table_name(bot_id)}
    where = history_owner_clause(params, bot_id=bot_id, user_id=user_id)
    if session_id:
        where += " AND session_id = :session"
        params["session"] = session_id
    return conn.execute(text(
        f"SELECT content FROM messages WHERE bot_id = :bot AND role = 'assistant' AND content <> '' AND {where}"
        " ORDER BY timestamp DESC, id DESC LIMIT 1"), params).scalar() or ""
