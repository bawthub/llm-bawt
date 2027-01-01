"""Which admin and signed-in-only routes a bot may call (TASK-3840).

Those routes take BawtHub's service bearer, which no bot holds. With the
``bot_admin_access`` setting on, a bot may also call the ones in ``RULES``,
identified by its signed turn capability. ``RULES`` is the whole list: a route
that isn't in it stays closed. Deliberately absent, and to be kept so:

* approvals: requests, policies, catalog and guidance proposals, dispatch;
* sign-in: login providers, home network, accounts, personal tokens, apps;
* writing or deleting saved credentials: providers, integration credentials,
  tool-server sign-in, bot secrets (their names are readable;
  the reveal route is for a person's browser only), GitHub app. A bot changes a
  provider's API key only through the ``provider_key`` tool (TASK-4695), which
  needs an admin's own request or tap;
* access paths: they decide which host a provider's saved key is sent to;
* the setting itself.

``/v1`` rules are applied by ``service/routes/service_auth.py``; ``/api`` rules by the
BawtHub relay (``service/routes/bawthub_relay.py``), which then vouches for the turn's
user. The setting is off by default, and skips the approval only for a turn whose user
is an admin, or on that user's own records (``runs_unasked``, TASK-5139). Otherwise a
listed route tells the bot to ask for this one change with the ``admin_change`` tool
(TASK-4792), which puts it to the person as an approval card an admin approves, and
applies the same checks; any other route answers as it always has.

A bot acts only for its turn's user, never names another actor, and can't
touch a private bot's history or memory other than its own. Every write is
recorded before it runs; the record holds no query string or body.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx
from agent_bridge.shared_tls import shared_tls
from fastapi import HTTPException
from sqlalchemy import Column, DateTime, text
from sqlmodel import Field, Session, SQLModel, select

from ..bawthub_auth import service_auth
from ..service_urls import internal_url
from ..task_turn_context import TaskTurnContext

logger = logging.getLogger(__name__)

SETTING_KEY = "bot_admin_access"
NO_STORE = {"Cache-Control": "no-store"}
SAFE_METHODS = frozenset({"GET", "HEAD"})
USER_FIELDS = frozenset({"user", "user_id", "userId"})
ACTOR_FIELDS = frozenset({"actor", "updated_by"})
#: Catalog fields that decide whether, how or by whom a job is approved.
APPROVAL_FIELDS = frozenset({
    "approval_required", "approval_prompt_prefix", "execution_tag", "risk_level"})

SEG = "[^/]+"


@dataclass(frozen=True)
class Loss:
    """What a call destroys or gives away for good, in the approval card's words.

    For things people wrote, made or said that BawtHub keeps no copy of, replaced
    text included, and names others can take. A setting that can be entered again
    is an ordinary change.
    """
    #: The approve button: what happens, not "Approve".
    action: str
    #: Exactly what it happens to. Slots are filled as in ``Rule.titles``.
    target: str
    consequence: str


@dataclass(frozen=True)
class Rule:
    methods: tuple[str, ...]
    pattern: re.Pattern[str]
    #: What each method does, in the words the approval card uses. ``{name}`` is
    #: a named group of the path, else a body or query field.
    titles: tuple[str, ...]
    #: Body fields a bot may not set on this route.
    closed_fields: frozenset[str] = frozenset()
    #: The only body fields a bot may set on this route, when given.
    only_fields: frozenset[str] | None = None
    #: "bot": names one bot (``bot_id``).
    #: "turn": the path names a turn log. "job": the path names a catalog job.
    scope: str | None = None
    #: Where this route reads ``user_id``. Without it the route would act on every
    #: user's records, so a bot must send it.
    user_in: str | None = None
    #: The body is a file upload, so its fields aren't checked.
    upload: bool = False
    #: Set when the call can't be undone. Read the handler before deciding:
    #: some DELETEs keep a copy and some POSTs don't.
    loss: Loss | None = None
    #: When given, the loss is only in replacing one of these body fields.
    loss_fields: frozenset[str] = frozenset()
    #: Reaches only the turn's user's own records, which anyone may change for
    #: themselves in the web app, so that user needn't be an admin.
    own: bool = False


def _rule(methods: str, path: str, titles: str, **options) -> Rule:
    """``titles`` has one title per method, split by ``|``."""
    named, worded = tuple(methods.split()), tuple(titles.split("|"))
    if len(named) != len(worded):
        raise ValueError(f"{path} needs one title per method")
    return Rule(named, re.compile(path), worded, **options)


def _seg(name: str) -> str:
    return f"(?P<{name}>{SEG})"


RULES: tuple[Rule, ...] = (
    # Models, endpoints and Ollama.
    _rule("PUT DELETE", f"/v1/models/catalog/models/{_seg('model')}",
          'Save the model "{model}"|Remove the model "{model}"'),
    _rule("PUT PATCH", f"/v1/models/catalog/endpoints/{_seg('model')}/{_seg('access')}",
          'Save how "{model}" connects through "{access}"|Change how "{model}" connects through "{access}"'),
    _rule("DELETE", f"/v1/models/catalog/endpoints/{_seg('endpoint')}", "Remove model connection {endpoint}"),
    _rule("GET", "/v1/media/models/available", "List the picture and video models it could add"),
    _rule("POST", "/v1/media/models", "Add a picture or video model"),
    _rule("POST", "/v1/media/models/test", "Test a picture or video model"),
    _rule("PATCH DELETE", f"/v1/media/models/{_seg('model')}",
          'Change the picture or video model "{model}"|Remove the picture or video model "{model}"'),
    _rule("POST", "/v1/models/ollama/pulls", 'Download the model "{model}" to Ollama'),
    _rule("DELETE", f"/v1/models/ollama/pulls/{SEG}", "Stop a model download"),
    _rule("POST", "/v1/models/ollama/context", 'Set how much "{model}" can read at once to {context_length} tokens'),
    _rule("POST", "/v1/models/ollama/context/try", 'Try "{model}" with {context_length} tokens at once'),
    # Integration and tool-server settings that hold no credential.
    _rule("PUT", "/v1/integrations/home-assistant/speakers", "Change the Home Assistant speakers"),
    _rule("PUT", "/v1/search/settings", "Change the web search settings"),
    _rule("POST", f"/v1/search/providers/{_seg('provider')}/test", 'Test the search service "{provider}"'),
    _rule("POST", "/v1/integrations/email/test", "Test the email connection"),
    _rule("POST", "/v1/integrations/mcp-servers", 'Add the MCP server "{name}" at {url}',
          closed_fields=frozenset({"bearer_token"})),
    _rule("PATCH", f"/v1/integrations/mcp-servers/{_seg('server')}", 'Change the MCP server "{server}"'),
    _rule("PUT", f"/v1/integrations/mcp-servers/{_seg('server')}/grants",
          'Choose which bots may use the MCP server "{server}"'),
    _rule("POST", f"/v1/integrations/mcp-servers/{_seg('server')}/tools", 'Load the tools of the MCP server "{server}"'),
    # Skill sources.
    _rule("POST", "/v1/skills/sources", 'Add the skill source "{label}" from {url}'),
    _rule("POST", f"/v1/skills/sources/{_seg('source')}/check", 'Check the skill source "{source}" for updates'),
    _rule("POST", f"/v1/skills/sources/{_seg('source')}/update", 'Update the skill source "{source}"'),
    _rule("POST", f"/v1/skills/sources/{_seg('source')}/rollback", 'Roll back the skill source "{source}"'),
    _rule("DELETE", f"/v1/skills/sources/{_seg('source')}", 'Remove the skill source "{source}"'),
    # Job list, job cancel and server access.
    _rule("POST", "/v1/ops/operations", 'Add the job "{slug}"', closed_fields=APPROVAL_FIELDS),
    _rule("PATCH", f"/v1/ops/operations/{_seg('job')}", 'Change the job "{job}"',
          closed_fields=APPROVAL_FIELDS | {"slug"}, scope="job"),
    _rule("POST", f"/v1/ops/operations/{_seg('job')}/soft-delete", 'Remove the job "{job}"', scope="job"),
    _rule("POST", f"/v1/ops/operations/{_seg('job')}/enable", 'Turn on the job "{job}"', scope="job"),
    _rule("POST", f"/v1/ops/jobs/{_seg('run')}/cancel", "Cancel job run {run}"),
    _rule("POST", "/v1/ops/host-access", 'Add the computer "{label}" ({login_user} at {host})'),
    _rule("PATCH DELETE", f"/v1/ops/host-access/{_seg('computer')}",
          "Change access to computer {computer}|Remove access to computer {computer}"),
    _rule("POST", f"/v1/ops/host-access/{_seg('computer')}/confirm-host-key", "Trust the key of computer {computer}"),
    # Messages, memory, summaries and turn wipe.
    _rule("DELETE", "/v1/history", "Delete all chat messages with {bot_id}", scope="bot", user_in="query",
          loss=Loss("Delete messages", "Your whole chat with {bot_id}",
                    "Every message and summary in it is deleted for good. If {bot_id} is private, "
                    "the pictures it made for you also leave Media."), own=True),
    _rule("DELETE", f"/v1/history/{SEG}", "Delete one chat message with {bot_id}",
          scope="bot", user_in="query", own=True),
    _rule("POST", "/v1/memory/forget", "Make {bot_id} forget messages", scope="bot", user_in="body", own=True),
    _rule("POST", "/v1/memory/restore", "Bring back messages {bot_id} forgot", scope="bot", user_in="query", own=True),
    _rule("PATCH DELETE", f"/v1/memory/companion/moments/{SEG}",
          "Change one of {bot_id}'s memories|Remove one of {bot_id}'s memories", scope="bot", user_in="query", own=True),
    _rule("POST", "/v1/memory/companion/update", "Update {bot_id}'s memories", scope="bot", user_in="query", own=True),
    _rule("POST", f"/v1/memory/companion/update/{SEG}/apply", "Keep the update to {bot_id}'s memories",
          scope="bot", user_in="query", own=True),
    _rule("POST", f"/v1/memory/companion/update/{_seg('update')}/discard", "Throw away the update to {bot_id}'s memories",
          scope="bot", user_in="query",
          loss=Loss("Discard update", "Memory update {update} of {bot_id}",
                    "The memory changes waiting in it are dropped, and those messages aren't read for memories again."), own=True),
    _rule("POST", f"/v1/memory/companion/moments/{SEG}/(?:restore|revert)", "Bring back one of {bot_id}'s memories",
          scope="bot", user_in="query", own=True),
    # Deleting a memory for good stays with the person.
    _rule("PUT", "/v1/memory/companion/switch", "Turn {bot_id}'s memory on or off", scope="bot", user_in="query"),
    _rule("POST", "/v1/history/summarize", "Summarize the chat with {bot_id}", scope="bot"),
    _rule("POST", "/v1/history/summarize/rebuild", "Rebuild the chat summaries of {bot_id}", scope="bot"),
    _rule("DELETE", f"/v1/history/summary/{SEG}", "Delete one chat summary of {bot_id}", scope="bot"),
    _rule("POST", f"/v1/turn-logs/{_seg('turn')}/wipe", "Wipe one turn from a chat", scope="turn",
          loss=Loss("Wipe turn", "Turn {turn}",
                    "Its messages, reply and tool calls are deleted for good, with the summaries and memories "
                    "made from them.")),
    # Names of bot secrets, never their values.
    _rule("GET", "/v1/internal/bot-secrets", "See the names of saved secrets, not the secrets"),
    # The user's own preferences, per-chat voice picks included. Tool colors, the tool
    # outline, the menus and slash commands are shared by everyone here, so not ``own``.
    _rule("GET PUT DELETE", "/api/preferences",
          "See your preferences|Change your preferences|Delete your preferences", own=True),
    _rule("PATCH", "/api/preferences/entry", 'Change your preference "{key}"', own=True),
    _rule("GET PUT", "/api/preferences/tool-chip-colors", "See your tool colors|Change your tool colors"),
    _rule("GET PUT", "/api/preferences/tool-header-outline",
          "See your tool outline setting|Change your tool outline setting"),
    _rule("GET", "/api/preferences/navigation", "See your menu setup", own=True),
    _rule("GET", "/api/preferences/navigation/revisions", "See earlier versions of your menu"),
    _rule("PUT", f"/api/preferences/navigation/menus/{SEG}", "Change your menu"),
    _rule("PUT", "/api/preferences/navigation/favorites", "Change your favorites", own=True),
    _rule("PUT", "/api/preferences/navigation/shortcuts", "Change your shortcuts", own=True),
    _rule("POST", "/api/preferences/navigation/reset", "Reset your menu"),
    _rule("POST", f"/api/preferences/navigation/revisions/{SEG}/restore", "Bring back an earlier menu"),
    _rule("GET", "/api/preferences/look-at", "See your Look at list", own=True),
    _rule("POST", f"/api/preferences/look-at/{SEG}/dismiss", "Change one item on your Look at list", own=True),
    _rule("GET POST", "/api/preferences/slash-commands", "See your slash commands|Add a slash command"),
    _rule("PUT", f"/api/preferences/slash-commands/{_seg('command')}", "Change a slash command",
          loss=Loss("Replace text", "Slash command {command}",
                    "The text it has now is replaced and BawtHub keeps no copy."),
          loss_fields=frozenset({"template", "title", "description", "promptShort", "args"})),
    _rule("DELETE", f"/api/preferences/slash-commands/{_seg('command')}", "Remove a slash command",
          loss=Loss("Delete command", "Slash command {command}", "Its text is deleted and BawtHub keeps no copy.")),
    # What a saved avatar outfit is described as. Bots choose outfits by it
    # (TASK-3891); how the outfit looks stays with a person.
    _rule("GET", "/api/avatar/presets", "See your saved avatar outfits"),
    _rule("PUT", f"/api/avatar/presets/{_seg('outfit')}", "Describe a saved avatar outfit",
          only_fields=frozenset({"description"}),
          loss=Loss("Replace description", "Avatar outfit {outfit}",
                    "Any description it has now is replaced and BawtHub keeps no copy."),
          loss_fields=frozenset({"description"})),
    # Voice server settings and the voice list.
    _rule("GET", "/api/v1/tts/admin/(?:capabilities|config)", "See the voice settings"),
    _rule("PATCH", f"/api/v1/tts/admin/settings/{_seg('engine')}", 'Change the settings of the voice engine "{engine}"'),
    # A Pocket voice is a copied recording; other engines' voices can be added again.
    _rule("DELETE", f"/api/v1/tts/admin/voices/(?P<engine>pocket)/{_seg('voice')}",
          'Remove the {engine} voice "{voice}"',
          loss=Loss("Delete voice", 'The copied voice "{voice}"',
                    "Its recording is deleted for good, unless another saved voice uses the same one.")),
    _rule("PUT DELETE", f"/api/v1/tts/admin/voices/{_seg('engine')}/{_seg('voice')}",
          'Save the {engine} voice "{voice}"|Remove the {engine} voice "{voice}"'),
    _rule("GET", "/api/v1/tts/admin/pocket/voices", "See the copied voices"),
    _rule("POST", "/api/v1/tts/admin/pocket/voices", "Copy a voice from a recording", upload=True),
    _rule("POST", "/api/v1/tts/admin/pocket/standins", "Make stand-in voices"),
    # Updates and channel, this install's address, the address service.
    _rule("GET", "/api/system/updates", "See whether BawtHub has an update"),
    _rule("POST", "/api/system/updates/check", "Check for a BawtHub update"),
    _rule("POST", "/api/system/updates/upgrade", "Update BawtHub"),
    _rule("PUT", "/api/system/updates/channel", 'Switch BawtHub updates to "{channel}"'),
    _rule("GET", "/api/system/address/name", "See this BawtHub's address"),
    _rule("POST", "/api/system/address/rename", 'Change this BawtHub\'s address to "{label}"'),
    _rule("GET", "/api/system/name-service", "See the address service"),
    _rule("PUT", "/api/system/name-service/policy", "Change the rules of the address service"),
    # One id stands for an install: each of these acts on every address it has, earlier ones included.
    _rule("POST", f"/api/system/name-service/names/{_seg('install')}/suspend",
          "Suspend every address of install {install}"),
    _rule("POST", f"/api/system/name-service/names/{_seg('install')}/restore",
          "Bring back the addresses of install {install}"),
    _rule("POST", f"/api/system/name-service/names/{_seg('install')}/release",
          "Free every address of install {install} for anyone to take",
          loss=Loss("Release addresses", "Every address of install {install}, earlier ones included",
                    "They all stop working now, and someone else can claim them.")),
    _rule("DELETE", f"/api/system/name-service/names/{_seg('install')}", "Delete every address of install {install}",
          loss=Loss("Delete addresses", "Every address of install {install}, earlier ones included",
                    "They all stop working now and can't be brought back.")),
    # Browser logs, house previews and the freeze.
    _rule("GET", "/api/clog", "Read the browser logs"),
    _rule("DELETE", "/api/clog", "Clear the browser logs",
          loss=Loss("Clear logs", "All browser logs", "The logs collected so far are deleted for good.")),
    _rule("GET", f"/api/campus/houses/{_seg('house')}/preview", 'Open the preview of "{house}"'),
    _rule("GET POST", "/api/system/freeze", "See whether bots are paused|Pause the bots"),
    _rule("POST", f"/api/system/freeze/{SEG}/thaw", "Let paused bots work again"),
)


class BotAdminCall(SQLModel, table=True):
    """One write made by a bot, or by a person in a form a bot asked for, recorded before it ran."""
    __tablename__ = "bot_admin_calls"
    id: str = Field(default_factory=lambda: uuid.uuid4().hex, primary_key=True)
    bot_id: str = Field(index=True)
    user_id: str
    turn_id: str
    method: str
    path: str
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True))


def _store():
    from ..runtime_settings import RuntimeSettingsStore
    from ..utils.config import Config

    return RuntimeSettingsStore(Config())


def is_enabled() -> bool:
    return _store().get_value("global", "*", SETTING_KEY) is True


def user_is_admin(user_id: str) -> bool:
    """Whether BawtHub says this user is an admin; no usable answer counts as no."""
    try:
        with httpx.Client(verify=shared_tls(), base_url=internal_url(), timeout=5.0, auth=service_auth()) as client:
            return client.get("/internal/auth/admin-user", params={"user": user_id}).raise_for_status().json()["admin"] is True
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        logger.warning("couldn't tell whether a bot's user is an admin, so it has to ask: %s", type(error).__name__)
        return False


def runs_unasked(user_id: str, method: str, path: str) -> bool:
    """Whether the setting lets a bot make this call for this user without an approval."""
    if not is_enabled():
        return False
    found = find_rule(method, path)
    # ``check`` refuses an unlisted route, whoever the user is.
    return found is None or found[0].own or user_is_admin(user_id)


def set_enabled(enabled: bool) -> None:
    _store().set_value("global", "*", SETTING_KEY, enabled)


def recent_calls(limit: int = 50) -> list[dict[str, str]]:
    engine = _store().engine
    if engine is None:
        return []
    with Session(engine) as session:
        rows = session.exec(
            select(BotAdminCall).order_by(BotAdminCall.created_at.desc()).limit(limit)).all()
        return [{"bot_id": r.bot_id, "user_id": r.user_id, "turn_id": r.turn_id, "method": r.method,
                 "path": r.path, "created_at": r.created_at.isoformat()} for r in rows]


def record_call(*, bot_id: str, user_id: str, turn_id: str, method: str, path: str) -> None:
    engine = _store().engine
    if engine is None:
        raise _refuse("storage unavailable", 503)
    with Session(engine) as session:
        session.add(BotAdminCall(bot_id=bot_id, user_id=user_id, turn_id=turn_id,
                                 method=method.upper(), path=path[:500]))
        session.commit()


def find_rule(method: str, path: str) -> tuple[Rule, re.Match[str]] | None:
    for rule in RULES:
        match = rule.pattern.fullmatch(path)
        if match and method.upper() in rule.methods:
            return rule, match
    return None


def title_for(method: str, path: str, fields: Mapping[str, object]) -> str:
    """What this call does, in one plain line; "" when bots can't make it.

    ``path`` is decoded. ``fields`` are the call's query and body fields.
    """
    found = find_rule(method, path)
    if found is None:
        return ""
    rule, match = found
    return _filled(rule.titles[rule.methods.index(method.upper())], {**fields, **match.groupdict()}, 60)


def effect_for(method: str, path: str, fields: Mapping[str, object]) -> dict[str, str] | None:
    """What the call does to the install, for the approval card; None when bots can't make it.

    ``kind`` is "read", "change" or "irreversible"; the last also says what the
    button does (``action``), to exactly what (``target``) and the ``consequence``.
    """
    found = find_rule(method, path)
    if found is None:
        return None
    rule, match = found
    if rule.loss is None or (rule.loss_fields and not rule.loss_fields & fields.keys()):
        return {"kind": "read" if method.upper() in SAFE_METHODS else "change"}
    known = {**fields, **match.groupdict()}
    return {"kind": "irreversible", "action": rule.loss.action, "target": _filled(rule.loss.target, known),
            "consequence": _filled(rule.loss.consequence, known)}


def _filled(words: str, known: Mapping[str, object], longest: int | None = None) -> str:
    def fill(slot: re.Match[str]) -> str:
        value = known.get(slot[1])
        shown = str(value) if isinstance(value, (str, int, float)) else "?"
        # Quotes and invisible characters could make the line read differently.
        shown = "".join(c for c in shown if c.isprintable()).replace('"', "'")
        return shown if longest is None or len(shown) <= longest else shown[:longest - 1] + "…"

    return re.sub(r"\{(\w+)\}", fill, words)


def ask_first(method: str, path: str) -> HTTPException | None:
    """Without ``runs_unasked``: how the bot gets this one call approved, or None for a closed route."""
    found = find_rule(method, path)
    if found is None:
        return _repos_list_themselves(path)
    if found[0].upload:
        return _refuse("needs_approval: a bot can send a file here only for an admin, with \"Let bots change admin "
                       "settings\" on; ask the person to add it in BawtHub")
    return _refuse("needs_approval: call the admin_change tool with this same method, path and body. "
                   "The person gets an Approve card for this one change, and you're woken with the result")


def _refuse(message: str, status: int = 403) -> HTTPException:
    return HTTPException(status, message, headers=NO_STORE)


def _repos_list_themselves(path: str) -> HTTPException | None:
    """A bot that finds these closed otherwise asks the person to add the project (TASK-4927)."""
    if not re.match(r"/api/repos(/|$)", path):
        return None
    return _refuse("bots don't add projects to Repos, and nobody has to: a project you clone or create in the "
                   "workspace folder (~/dev/<name>) lists itself there within seconds, with its branches and "
                   "changes. Don't ask the person to add it")


def _body_fields(rule: Rule, body: bytes) -> dict:
    if rule.upload or not body.strip():
        return {}
    try:
        parsed = json.loads(body)
    except ValueError:
        raise _refuse("the request body must be JSON", 422) from None
    if not isinstance(parsed, dict):
        raise _refuse("the request body must be a JSON object", 422)
    return parsed


def _refuse_private(bot_id: str, caller: str, engine) -> None:
    from ..working_memory.policy import is_protected

    # An unknown bot counts as private, so a misspelled id is refused too.
    if bot_id != caller and is_protected(bot_id, engine):
        raise _refuse("that bot is private or doesn't exist")


def _check_scope(rule: Rule, match: re.Match[str], turn: TaskTurnContext,
                 query: Sequence[tuple[str, str]], engine) -> None:
    if rule.scope == "bot":
        named = [value for key, value in query if key == "bot_id"]
        if len(named) != 1 or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}", named[0]):
            raise _refuse("name exactly one bot with ?bot_id=<slug>", 422)
        _refuse_private(named[0], turn.bot_id, engine)
    elif rule.scope == "turn":
        with engine.connect() as conn:
            row = conn.execute(text("SELECT bot_id, user_id FROM turn_logs WHERE id = :id"),
                               {"id": match["turn"]}).first()
        if row is None:
            raise _refuse("turn not found", 404)
        _refuse_private(row.bot_id or "", turn.bot_id, engine)
        if row.user_id != turn.user_id:
            raise _refuse("that turn belongs to another user")
    elif rule.scope == "job":
        with engine.connect() as conn:
            row = conn.execute(text("SELECT approval_required FROM ops_operations "
                                    "WHERE slug = :job OR id = :job ORDER BY approval_required"),
                               {"job": match["job"]}).first()
        # Editing a job that needs no approval would run a new script unapproved.
        if row is not None and not row.approval_required:
            raise _refuse("this job runs without approval, so a person must change it; "
                          "propose the edit with ops_catalog_edit")


def check(turn: TaskTurnContext, method: str, path: str,
          query: Sequence[tuple[str, str]], body: bytes) -> None:
    """Raise unless a bot may make this call for its turn's user. Records nothing."""
    found = find_rule(method, path)
    if found is None:
        raise _repos_list_themselves(path) or _refuse("bots can't use this route; a person must do this in BawtHub")
    rule, match = found
    writes = method.upper() not in SAFE_METHODS
    fields = _body_fields(rule, body) if writes else {}

    closed = sorted(rule.closed_fields & fields.keys() if rule.only_fields is None
                    else fields.keys() - rule.only_fields)
    if closed:
        raise _refuse(f"bots can't set {', '.join(closed)}; a person must do this in BawtHub")
    named = [*query, *fields.items()]
    if any(value != turn.user_id for key, value in named if key in USER_FIELDS):
        raise _refuse("a bot acts only for the user of its turn")
    if rule.user_in and "user_id" not in (fields if rule.user_in == "body" else dict(query)):
        raise _refuse(f"name the user you act for: user_id={turn.user_id} in the {rule.user_in}", 422)
    if any(value != turn.bot_id for key, value in named if key in ACTOR_FIELDS and value is not None):
        raise _refuse(f"actor must be your own bot id ({turn.bot_id})")

    engine = _store().engine
    if engine is None:
        raise _refuse("storage unavailable", 503)
    _check_scope(rule, match, turn, query, engine)


def authorize(turn: TaskTurnContext, method: str, path: str,
              query: Sequence[tuple[str, str]], body: bytes) -> None:
    """Allow and record this call, or raise. The caller has checked
    ``runs_unasked``, or that an admin approved exactly this call."""
    check(turn, method, path, query, body)
    if method.upper() not in SAFE_METHODS:
        record_call(bot_id=turn.bot_id, user_id=turn.user_id, turn_id=turn.turn_id, method=method, path=path)


__all__ = ["RULES", "SETTING_KEY", "ask_first", "authorize", "check", "effect_for", "find_rule", "is_enabled", "recent_calls",
           "record_call", "runs_unasked", "set_enabled", "title_for", "user_is_admin"]
