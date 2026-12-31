"""Redis chat.send command serialization and idempotent publication."""

from __future__ import annotations

import inspect
import logging

from .chat_command import ChatSendCommand
from .publisher import COMMANDS_STREAM
from .houses import EPOCH_FIELD, TURN_TTL_S, route_new_command, turn_request_key, turn_session_key

logger = logging.getLogger(__name__)

# How long a request id stays published-once (the dedupe key's TTL). A bridge's
# request tombstone lives exactly as long, since that is the window in which the
# same request id can't be published again (TASK-1232 P2).
COMMAND_DEDUPE_TTL_S = 86400
DELIVERY_REQUEST_PREFIX = "req_delivery_"
DELIVERY_COMMAND_DEDUPE_TTL_S = 604800


def command_dedupe_ttl_s(request_id: str) -> int:
    """The dedupe TTL that :meth:`CommandPublisherMixin.send_command` applies."""
    if request_id.startswith(DELIVERY_REQUEST_PREFIX):
        return DELIVERY_COMMAND_DEDUPE_TTL_S
    return COMMAND_DEDUPE_TTL_S


class CommandPublisherMixin:
    """Publish normalized bridge commands through a subscriber's write client."""

    async def send_command(
        self,
        session_key: str,
        message: str,
        request_id: str,
        *,
        house: str | None = None,
        on_house_fallback=None,
        **values,
    ) -> None:
        """Publish one idempotent ``chat.send`` command to the bridge stream.

        ``values`` are the other :class:`ChatSendCommand` attributes.
        """
        command = ChatSendCommand(session_key, message, request_id, **values)
        fields = command.to_fields()

        # TASK-2077: decided once, here. No house -> the mansion, unchanged.
        # The bots' workspace is joined to the mansion, so its turns go there (TASK-4939).
        stream = COMMANDS_STREAM
        if house and not command.workspace_key:
            stream, epoch = await route_new_command(
                self._pub_redis, house=house, backend=command.backend, bot_id=command.bot_id,
                notify=on_house_fallback,
            )
            if epoch is not None:
                fields[EPOCH_FIELD] = epoch

        # TASK-3368: a private bot's attachment (no_store) is sealed and
        # deleted once read, as a private session's whole command is.
        if command.private_session or any(
                isinstance(a, dict) and a.get("no_store") for a in command.attachments or []):
            # TASK-3002: private content never reaches the persisted stream in clear.
            from .private_seal import app_key, seal

            fields = seal(fields, app_key(command.backend))
        dedupe_key = f"agent:command:request:{request_id}"
        flat_fields: list[str] = []
        for key, value in fields.items():
            flat_fields.extend((str(key), str(value)))
        script = f"""
            local prior = redis.call('GET', KEYS[1])
            if prior then return {{0, prior}} end
            local args = {{}}
            for i = 3, #ARGV do table.insert(args, ARGV[i]) end
            local stream_id = redis.call(
                'XADD', KEYS[2], 'MAXLEN', '~', ARGV[1], '*', unpack(args)
            )
            local ttl = {COMMAND_DEDUPE_TTL_S}
            if string.sub(ARGV[2], 1, {len(DELIVERY_REQUEST_PREFIX)}) == '{DELIVERY_REQUEST_PREFIX}' then ttl = {DELIVERY_COMMAND_DEDUPE_TTL_S} end
            redis.call('SET', KEYS[1], stream_id, 'EX', ttl)
            for i = 3, #KEYS do redis.call('SET', KEYS[i], KEYS[2], 'EX', {TURN_TTL_S}) end
            return {{1, stream_id}}
        """
        # TASK-2077: a housed bot's turn location (house OR mansion fallback)
        # is written in the same atomic step as the first publication, before
        # any follow-up can be sent; a deduplicated retry writes nothing.
        # TASK-2120: every turn records its request's stream, so Campus and
        # request-targeted follow-ups can find it. The bridge renews live turns.
        location_keys: list[str] = [turn_request_key(request_id)]
        if house:
            if command.backend and session_key:
                location_keys.append(turn_session_key(command.backend, session_key))
        eval_fn = getattr(self._pub_redis, "eval", None)
        if callable(eval_fn):
            eval_result = eval_fn(
                script,
                2 + len(location_keys),
                dedupe_key,
                stream,
                *location_keys,
                "1000",
                request_id,
                *flat_fields,
            )
            if inspect.isawaitable(eval_result):
                published, stream_id = await eval_result
            else:
                published, stream_id = eval_result
        else:
            stream_id = await self._pub_redis.xadd(
                stream, fields, maxlen=1000, approximate=True
            )
            published = 1
        logger.debug(
            "%s command: request_id=%s stream_id=%s session=%s attachments=%d",
            "Sent" if int(published) else "Reused",
            request_id,
            stream_id,
            session_key,
            len(command.attachments or []),
        )
