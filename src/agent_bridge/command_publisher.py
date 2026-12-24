"""Redis chat.send command serialization and idempotent publication."""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Mapping, Sequence

from .continuity import RESET_SKILLS_FIELD, SEED_FRAMING_FIELD, SeedFraming, reset_skills_field
from .publisher import COMMANDS_STREAM
from .room_freeze import ROOM_FREEZE_FIELD, ROOM_FREEZE_STATES
from .houses import EPOCH_FIELD, TURN_TTL_S, route_new_command, turn_request_key, turn_session_key

logger = logging.getLogger(__name__)

# How long a request id stays published-once (the dedupe key's TTL). A bridge's
# request tombstone lives exactly as long, since that is the window in which the
# same request id can't be published again (TASK-1232 P2).
COMMAND_DEDUPE_TTL_S = 86400
DELIVERY_REQUEST_PREFIX = "req_delivery_"
DELIVERY_COMMAND_DEDUPE_TTL_S = 604800

# TASK-1318: ``system_prompt_delivery`` for a session-pinned prompt on a bridge
# that stores the prompt in thread history (codex). "now": the pin moved this
# turn, deliver it even on a resumed thread. "cold_start": deliver it only when
# the bridge opens a fresh thread. Absent: the historical every-turn delivery.
SYSTEM_PROMPT_DELIVERY_NOW = "now"
SYSTEM_PROMPT_DELIVERY_COLD_START = "cold_start"
SYSTEM_PROMPT_DELIVERY_MODES = frozenset({SYSTEM_PROMPT_DELIVERY_NOW, SYSTEM_PROMPT_DELIVERY_COLD_START})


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
        attachments: list | None = None,
        history: list | None = None,
        system_prompt: str | None = None,
        system_prompt_delivery: str | None = None,
        model: str | None = None,
        backend: str | None = None,
        bot_id: str | None = None,
        user_id: str | None = None,
        trigger_message_id: str | None = None,
        effort: str | None = None,
        max_turns: int | None = None,
        subagent_model: str | None = None,
        disallowed_tools: list[str] | None = None,
        inject_messages: list | None = None,
        inject_seed_framing: SeedFraming | None = None,
        bridge_reset_action: str | None = None,
        reset_skills: Mapping | None = None,
        context_window: int | None = None,
        compact_threshold: int | None = None,
        responses_transport: str | None = None,
        openrouter_provider: Mapping | None = None,
        local_base_url: str | None = None,
        responses_strict_tools: bool = False,
        responses_apply_patch: str | None = None,
        codex_transport: str | None = None,
        mcp_tool_timeout_ms: int | None = None,
        question_answer_wait_seconds: int | None = None,
        prompt_cache_ttl: str | None = None,
        thread_session_id: str | None = None,
        thread_resume_id: str | None = None,
        explicit_thread: bool = False,
        fork_session: bool = False,
        inbox_next: bool = False,
        task_turn_capability: str | None = None,
        remote_mcp: Sequence[str] | None = None,
        access_path: str | None = None,
        access_path_provider: str | None = None,
        secondary_route: Mapping | None = None,
        private_session: str | None = None,
        skill_selection: Mapping | None = None,
        injected_skills: Sequence[str] | None = None,
        room_freeze: str | None = None,
        house: str | None = None,
        on_house_fallback=None,
    ) -> None:
        """Publish one idempotent ``chat.send`` command to the bridge stream.

        ``access_path`` is the resolved catalog endpoint's access-path key
        (TASK-1295). It is published whenever it is not None, so a blank or
        unknown value reaches the bridge and is rejected there rather than
        being dropped into legacy credential selection.
        ``access_path_provider`` is the proxy provider the catalog derives
        from that path; the bridge refuses a proxy turn whose model prefix
        differs from it.
        """
        fields: dict = {
            "action": "chat.send",
            "session_key": session_key,
            "message": message,
            "request_id": request_id,
        }
        if inbox_next:
            fields["inbox_next"] = "1"
        if skill_selection is not None:  # TASK-1309: validated before it is published
            from .skill_selection import SELECTION_FIELD, ManagedSelection

            fields[SELECTION_FIELD] = ManagedSelection.from_manifest(skill_selection).to_field()
        if injected_skills:  # TASK-1691: skills whose bodies the system prompt carries
            from .skill_selection import INJECTED_FIELD, injected_field

            fields[INJECTED_FIELD] = injected_field(injected_skills)
        if room_freeze is not None:  # TASK-1692: the bridge's git hook blocks commits
            if room_freeze not in ROOM_FREEZE_STATES:
                raise ValueError(f"unknown room_freeze state {room_freeze!r}")
            fields[ROOM_FREEZE_FIELD] = room_freeze
        if attachments:
            fields["attachments"] = json.dumps(attachments, ensure_ascii=False)
        if history:  # only for a backend that keeps no conversation of its own
            fields["history"] = json.dumps(history, ensure_ascii=False)
        if system_prompt:
            fields["system_prompt"] = system_prompt
        if system_prompt_delivery is not None:
            if system_prompt_delivery not in SYSTEM_PROMPT_DELIVERY_MODES:
                raise ValueError("Unsupported system prompt delivery mode")
            fields["system_prompt_delivery"] = system_prompt_delivery
        if model:
            fields["model"] = model
        if backend:
            fields["backend"] = backend
        if bot_id:
            fields["bot_id"] = bot_id
        if user_id:
            fields["user_id"] = user_id
        if trigger_message_id:
            fields["trigger_message_id"] = trigger_message_id
        if effort:
            fields["effort"] = effort
        if max_turns is not None:
            fields["max_turns"] = str(max_turns)
        if subagent_model:
            fields["subagent_model"] = subagent_model
        if context_window is not None and context_window > 0:
            fields["context_window"] = str(context_window)
        if compact_threshold is not None and compact_threshold > 0:
            fields["compact_threshold"] = str(compact_threshold)
        if responses_transport:
            fields["responses_transport"] = responses_transport
        if openrouter_provider:  # TASK-1915: app-normalized; bridge re-validates
            fields["openrouter_provider"] = json.dumps(
                dict(openrouter_provider), separators=(",", ":"), sort_keys=True
            )
        if local_base_url:  # TASK-3052: bridge re-validates
            fields["local_base_url"] = local_base_url
        if responses_strict_tools:  # TASK-1966: per-tool strict schemas
            fields["responses_strict_tools"] = "1"
        if responses_apply_patch:  # TASK-1976: freeform | function
            fields["responses_apply_patch"] = responses_apply_patch
        if codex_transport:  # TASK-1243: codex exec or app-server
            fields["codex_transport"] = codex_transport
        if mcp_tool_timeout_ms is not None and mcp_tool_timeout_ms > 0:
            fields["mcp_tool_timeout_ms"] = str(mcp_tool_timeout_ms)
        if question_answer_wait_seconds is not None:
            fields["question_answer_wait_seconds"] = str(question_answer_wait_seconds)
        if prompt_cache_ttl:
            fields["prompt_cache_ttl"] = str(prompt_cache_ttl)
        if disallowed_tools is not None:
            fields["disallowed_tools"] = json.dumps(
                disallowed_tools, ensure_ascii=False
            )
        if inject_messages is not None:
            fields["inject_messages"] = json.dumps(
                inject_messages, ensure_ascii=False
            )
            # TASK-1579: registry framing rides only with a non-empty seed.
            if inject_messages and inject_seed_framing is not None:
                fields[SEED_FRAMING_FIELD] = inject_seed_framing.to_field()
        if bridge_reset_action:
            supported = (
                backend in {"claude-code", "codex"}
                and bridge_reset_action in {"reset_only", "reset_follow_up"}
            )
            if not supported:
                raise ValueError("Unsupported agent bridge reset action")
            fields["bridge_reset_action"] = bridge_reset_action
            # TASK-1750: the skill facts the app receipt names, for the bridge ack.
            skills_value = reset_skills_field(reset_skills)
            if skills_value is not None:
                fields[RESET_SKILLS_FIELD] = skills_value
        if thread_session_id:
            fields["thread_session_id"] = thread_session_id
            if thread_resume_id:
                fields["thread_resume_id"] = thread_resume_id
                if fork_session:
                    fields["fork_session"] = "1"
            if explicit_thread:
                fields["explicit_thread"] = "1"
        if private_session:
            # TASK-3002: the harness runs in a per-session temporary home.
            from .private_home import FIELD as PRIVATE_FIELD

            fields[PRIVATE_FIELD] = private_session
        if task_turn_capability:
            fields["task_turn_capability"] = task_turn_capability
            if remote_mcp:  # TASK-2610: granted server slugs only
                from .remote_mcp import FIELD, remote_mcp_field

                value = remote_mcp_field(remote_mcp)
                if value:
                    fields[FIELD] = value
        if access_path is not None:
            fields["access_path"] = access_path
        if access_path_provider:
            fields["access_path_provider"] = access_path_provider
        if secondary_route:
            # TASK-2836: the catalog-resolved Claude fallback route bundle.
            fields["secondary_route"] = json.dumps(dict(secondary_route), sort_keys=True)

        # TASK-2077: decided once, here. No house -> the mansion, unchanged.
        stream = COMMANDS_STREAM
        if house:
            stream, epoch = await route_new_command(
                self._pub_redis, house=house, backend=backend, bot_id=bot_id,
                notify=on_house_fallback,
            )
            if epoch is not None:
                fields[EPOCH_FIELD] = epoch

        # TASK-3368: a private bot's attachment (no_store) is sealed and
        # deleted once read, as a private session's whole command is.
        if private_session or any(
                isinstance(a, dict) and a.get("no_store") for a in attachments or []):
            # TASK-3002: private content never reaches the persisted stream in clear.
            from .private_seal import app_key, seal

            fields = seal(fields, app_key(backend))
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
            if backend and session_key:
                location_keys.append(turn_session_key(backend, session_key))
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
            len(attachments or []),
        )
