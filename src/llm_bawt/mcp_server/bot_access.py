"""Common registered-callable authority for ordinary AND approved MCP calls."""
from __future__ import annotations

import inspect
from functools import wraps

from sqlalchemy import text

from llm_bawt.bot_access import BotAccessError, BotPolicyResolver
from llm_bawt.bot_access.context import bind_bot_access
from llm_bawt.utils.bounded_worker import BRIEF_WAIT_SECONDS, BoundedWorker
from llm_bawt.utils.config import Config
from llm_bawt.utils.db import get_shared_engine
from .bot_access_identity import identity_only_turn, trusted_caller, trusted_session_owner
from .tool_access import Access

_METADATA_WORKER = BoundedWorker(4, "bot-ownership", wait_seconds=BRIEF_WAIT_SECONDS)


class ToolBotAccess:
    def __init__(self, resolver=None):
        self._resolver = resolver
        self.kinds: dict[str, Access] = {}  # every registered tool
        self._signatures: dict[str, inspect.Signature] = {}  # the guarded ones

    @property
    def resolver(self):
        if self._resolver is None:
            self._resolver = BotPolicyResolver(get_shared_engine(Config()))
        return self._resolver

    def register(self, name, fn, access: Access):
        signature = inspect.signature(fn, eval_str=True)
        self.kinds[name] = access
        if access.guarded:
            self._signatures[name] = signature

        @wraps(fn)
        async def guarded(*args, **kwargs):
            if not access.guarded:
                await self.refuse_denied_caller()
                result = fn(*args, **kwargs)
                return await result if inspect.isawaitable(result) else result
            bound = signature.bind(*args, **kwargs)
            with bind_bot_access(await self.authorize(access, bound)):
                result = fn(*bound.args, **bound.kwargs)
                return await result if inspect.isawaitable(result) else result

        guarded.__signature__ = signature
        guarded.__annotations__ = inspect.get_annotations(fn, eval_str=True)
        return guarded

    async def preflight(self, name, arguments):
        if name in self._signatures:
            await self.authorize(self.kinds[name], self._signatures[name].bind(**arguments))
        else:
            await self.refuse_denied_caller()

    async def refuse_denied_caller(self):
        """A denied bot may use no tool at all (TASK-4040).

        For tools outside the guard. A caller or policy that can't be read is
        left to the tool's own rules, as those never depended on the policy.
        """
        try:
            caller = trusted_caller()
            access = await self.resolver.resolve() if caller is not None else None
        except BotAccessError:
            return
        if access is not None and caller.bot_id in access.tags.denied:
            raise BotAccessError("caller_unavailable")

    async def authorize(self, kind: Access, bound):
        """Check one call and narrow its bound arguments in place."""
        bound.apply_defaults()
        values = bound.arguments
        access = await self.resolver.resolve(trusted_caller())
        target = None
        if kind is Access.BOT:
            # Omitted means the caller's own.
            bot_id = values["bot_id"] or (access.caller.bot_id if access.caller else None)
            if not bot_id:
                raise ValueError("bot_id is required: this call carries no signed bot identity")
            target = access.require_target(bot_id)
            values["bot_id"] = target
        elif kind is Access.PROFILE and values.get("entity_type") != "user":
            target = access.require_target(values["entity_id"])
            values["entity_id"] = target
        elif kind is Access.PROFILE and identity_only_turn():
            # A regular chat turn speaks for one signed user: its user profile
            # target is that user, never another one or the default user.
            user_id = access.caller.user_id if access.caller is not None else None
            supplied = values.get("entity_id")
            if user_id is None or (supplied and supplied != user_id):
                raise BotAccessError("access_denied")
            values["entity_id"] = user_id
        elif kind is Access.DELIVERIES:
            for key in ("bot_id", "sender_bot_id", "target_bot_id"):
                if values.get(key):
                    values[key] = access.require_target(values[key])
        elif kind is Access.EVERY_BOT:
            access.aggregate_scope(values.get("bot_id") or None)
        if target is not None and access.caller is not None:
            if target in access.private_bots:
                if "user_id" in values:
                    supplied = values["user_id"]
                    if supplied is not None and supplied != access.caller.user_id:
                        raise BotAccessError("access_denied")
                    values["user_id"] = access.caller.user_id
                if values.get("accept_pointer") and target != access.caller.bot_id:
                    raise BotAccessError("access_denied")
        # Session IDs cannot override the explicit bot namespace. This early
        # check reads ownership only; scoped storage binds get/close SQL too.
        if target is not None and values.get("session_id"):
            owner = trusted_session_owner(values["session_id"], access.caller)
            if owner is None:
                # Other explicit sessions still need their authoritative owner;
                # this unchanged fallback is not a zero-read-all-writes claim.
                try:
                    owner = await _METADATA_WORKER.run(self._session_owner, values["session_id"])
                except Exception:
                    raise BotAccessError("source_unavailable") from None
            if owner is not None and (owner[0] != target or (
                target in access.private_bots and owner[1] != access.caller.user_id
            )):
                raise BotAccessError("access_denied")
        # Ownership work can yield; do not admit an expired/invalidated view
        # captured before that await. Approved execution uses this same check.
        access.assert_current()
        return access

    def _session_owner(self, session_id):
        with self.resolver.engine.connect() as conn, conn.begin():
            conn.execute(text("SET TRANSACTION READ ONLY"))
            conn.execute(text("SET LOCAL statement_timeout = '2000ms'"))
            conn.execute(text("SET LOCAL lock_timeout = '500ms'"))
            return conn.execute(text("SELECT bot_id, user_id FROM sessions WHERE id=:id"),
                                {"id": session_id}).first()
